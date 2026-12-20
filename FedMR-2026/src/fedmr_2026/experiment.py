import sys
import time
import numpy as np
import json
from pathlib import Path
import math
import random
import torch
import requests
from copy import deepcopy, copy
from .config import MODES, settings
from .llm_client import LLMClient, prompt_start
from .builder import MemoryBankBuilder, load_splits, normalize_dialogue
from .state import report
from .models import LocalHiddenEncoder
from .federated import serve
from .training import continual, make_clients, train_loop
from .system import run_fed


def main():
    if len(sys.argv)>1:
        raise SystemExit("请直接运行脚本，实验选项在src/fedmr_2026/config.py 的 CONFIG 中修改")
    args = settings()
    if args.max_memory_units < args.subset_size or not math.isfinite(args.recent_seconds) or args.recent_seconds<=0:
        raise ValueError("完整库上限须不小于活跃容量，衰减时间须为有限正数")

    if args.continual:
        if not args.online_file or args.exchange:
            raise ValueError("持续交互需要额外的对话文件，仅适用于单机逻辑客户端")
        args.fed_only = True
    if args.answer_limit < 0:
        raise ValueError("answer_limit 不能为负")
    if args.feedback_delay < 0 or not 0 <= args.fusion <= 1:
        raise ValueError("反馈延迟须非负，融合权重应在 [0,1]")
    if min(args.round_timeout, args.join_timeout)<=0:
        raise ValueError("超时时间须为正")
    if (args.server or args.edge_id is not None) and not args.exchange:
        raise ValueError("多机运行须指定 exchange")
    if args.exchange and not args.server:
        if args.edge_id is None or not 0<=args.edge_id<args.fed_devices:
            raise ValueError("设备编号需在 [0, fed_devices) 内")
        args.fed_only = True
    if min(args.fed_devices, args.fed_budget, args.fed_watts, args.policy_epochs) <= 0:
        raise ValueError("FedMR 设备数、预算、功率和训练轮数须为正")
    if args.metrics:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        for src in (args.dataset, args.train_file, args.eval_file, args.online_file, args.state_trace,
                    args.validation_file, args.memory_checkpoint, args.power_mw, args.fed_terms):
            if src and Path(src).resolve()==args.metrics.resolve():
                raise ValueError("指标文件不能覆盖输入或检查点")
    if args.server:
        return serve(args)
    if args.check_api:
        try:
            llm = LLMClient(load_embedding=False, max_retries=0)
            llm.preflight(check_embedding=False)
        except (RuntimeError, requests.RequestException) as exc:
            raise SystemExit(f"[API ERROR] {exc}\n")
        print(f"[API PASS] {llm.base_url} | model={llm.model}", flush=True)
        return
    if args.mlpm_layer is not None and not args.mlpm_backbone:
        raise ValueError("mlpm_layer 需要 mlpm_backbone")
    if args.subset_size < 1 or not math.isfinite(args.sample_ms) or args.sample_ms <= 0:
        raise ValueError("子集大小及采样间隔必须为正")
    train_rows, validation_lines, lines = load_splits(args)
    L_SUBSET = args.subset_size
    try:

        if args.fed_backbone:
            llm = LLMClient(load_embedding=False)
            llm.preflight(check_embedding=False)
            llm.embedding_source = "causal-hidden-v1:" + str(Path(args.fed_backbone).resolve())
        else:
            llm = LLMClient()
            llm.preflight()
    except (RuntimeError, requests.RequestException) as exc:
        raise SystemExit(f"[API ERROR] {exc}\n")

    print(f"[统一网关] {llm.base_url} | 模型={llm.model} | 后端分配由网关管理", flush=True)
    llm.answer_limit = args.answer_limit
    builder_full = MemoryBankBuilder(llm)
    builder_full.shards = 1 if args.exchange else min(args.fed_devices, len(train_rows), len(validation_lines))
    builder_full.keep_sequence = False

    fed_encoder = None
    if args.fed_backbone:
        fed_encoder = LocalHiddenEncoder(args.fed_backbone, None, llm,
                                         torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    else:
        print("[FedMR] 使用原 MPNet 适配编码；同源 LLM 隐藏状态请指定 fed_backbone")
    builder_full.encoder = fed_encoder
    if args.fed_terms:
        builder_full.sensitive_terms = tuple(sorted({w.strip().lower() for w in
            args.fed_terms.read_text(encoding="utf-8-sig").splitlines() if w.strip()}))

    print("\n===== 开始构建外部数据库（记忆库） =====")
    db_start = time.monotonic()
    builder_full.build_memory_bank_from_file(
        args.train_file, records=train_rows, checkpoint_path=args.memory_checkpoint
    )
    db_elapsed = time.monotonic() - db_start
    build_seconds = builder_full.build_seconds
    print(f"外部数据库构建完成，本次耗时: {db_elapsed:.2f} 秒 | 累计对话处理: {build_seconds:.2f} 秒")
    total_units = sum(map(len, builder_full.groups))
    if build_seconds > 0:
        print(f"共构建 {total_units} 个记忆单元")
        print(f"构建速率: {builder_full.processed / build_seconds:.2f} 对话/秒 | "
              f"{total_units / build_seconds:.2f} 记忆单元/秒")

    if not total_units:
        raise RuntimeError("记忆库为空：请检查有效 token 数量和难度阈值")
    args.valid_groups = [builder_full._build_dialogue_units(s) for s in validation_lines]

    if not all(args.valid_groups):
        raise ValueError("验证集中存在无可用 token 对的对话")

    if not args.mlpm_backbone or args.fed_only:
        del train_rows
    groups = builder_full.groups

    if args.continual:
        clients = make_clients(groups, args, L_SUBSET, args.fusion)
        train_loop(clients, args, llm, iter(()))
        return continual(clients, args, builder_full)


    def experiment(mode):
        with torch.random.fork_rng(devices=[]):
            py_state, np_state = random.getstate(), np.random.get_state()
            try:
                experiment_groups = groups

                if mode == "mlpm" and args.mlpm_backbone:
                    builder_full.keep_sequence = True
                    experiment_groups = []
                    for line, group in zip(train_rows, builder_full.groups):
                        if not group:
                            experiment_groups.append([])
                            continue
                        turns = normalize_dialogue(json.loads(line))["conversation"]
                        text = "".join(t[r]+" " for t in turns for r in ("human","assistant") if r in t)
                        pieces = llm.tokenize_text(text)
                        seq = (*prompt_start(llm), *(p.token_id for p in pieces[:-1]))
                        if len(group) > len(pieces)-1:
                            raise ValueError("MLPM token 序列与缓存不一致")
                        cloned = [copy(u) for u in group]
                        for u in cloned:
                            u.mlpm_position = u.mlpm_position._replace(sequence=seq)
                        experiment_groups.append(cloned)
                score = run_fed(experiment_groups, args, L_SUBSET, llm, fed_encoder, lines, mode,
                               builder_full, validation_lines)
                report(args, dict(stage='result', mode=mode or 'FedMR', ppl=score, dialogues=len(lines), answer_limit=args.answer_limit))
                return score
            finally:
                builder_full.keep_sequence = False
                random.setstate(py_state)
                np.random.set_state(np_state)


    if args.fed_only:
        print(f"场景8 联邦协同: {experiment(None):.4f}")
        return

    scores = []
    for i,mode in enumerate(("pure","full",*MODES,"random","merge",None,"mlpm"),1):
        print(f"【场景{i}】{mode or 'FedMR'}", flush=True)
        scores.append(experiment(mode))
        print(f"困惑度: {scores[-1]:.4f}", flush=True)
    ppl1,ppl2,ppl3,ppl4,ppl5,ppl6,ppl7,ppl8,ppl9 = scores

    print("\n" + "=" * 70)
    print("PPL 汇总")
    print("=" * 70)

    results = (
        ("无外部知识库增强", ppl1),
        ("整个外部数据库", ppl2),
        ("离线选择最优子集", ppl3),
        ("在线即时选择", ppl4),
        ("在线批量选择", ppl5),
        ("随机选取", ppl6),
        ("启发式合并压缩", ppl7),
        ("联邦协同", ppl8),
        ("MLPM", ppl9),
    )
    for scene, (method, ppl) in enumerate(results, start=1):
        print(f"场景{scene} {method}: {ppl:.4f}", flush=True)
