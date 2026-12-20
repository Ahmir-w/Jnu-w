from contextlib import closing
import gzip
from itertools import islice
import sqlite3
import sys
import time
import numpy as np
import json
from pathlib import Path
import hashlib
from datetime import datetime
from tqdm import tqdm
from .config import CONFIG, ROOT
from .llm_client import prompt_start
from .memory import DynamicMemoryBank, EnhancedMemoryUnit, MLPMPosition
from .state import report


def normalize_dialogue(data):
    if not isinstance(data, dict):
        raise ValueError("JSON record must be an object")
    raw = next((data[k] for k in ("conversation", "conversations", "messages", "dialogue", "dialog") if data.get(k)), None)
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        raise ValueError(f"Unsupported dialogue format; keys={list(data)}")
    turns = []
    for turn in raw:
        if not isinstance(turn, dict):
            continue
        pair = {}
        for src, dst in (("human", "human"), ("user", "human"), ("assistant", "assistant"), ("gpt", "assistant")):
            if isinstance(turn.get(src), str) and turn[src].strip():
                pair[dst] = turn[src]
        if not pair:
            role = str(turn.get("role", turn.get("from", ""))).lower()
            content = turn.get("content", turn.get("value", turn.get("text")))
            if isinstance(content, str) and content.strip():
                if role in ("user", "human"):
                    pair["human"] = content
                elif role in ("assistant", "gpt", "bot"):
                    pair["assistant"] = content
        if pair:
            turns.append(pair)
    if not turns or not any("assistant" in t for t in turns):
        raise ValueError("No usable assistant turns")
    return {**data, "conversation": turns}


class MemoryBankBuilder:

    def __init__(self, llm_client, max_pairs_per_conv=sys.maxsize, difficulty_threshold=0.):
        self.keep_sequence = False
        self.llm_client = llm_client
        self.memory_bank = DynamicMemoryBank(max_size=CONFIG["max_memory_units"])
        self.encoder = None
        self.beta = 0.001
        self.max_pairs_per_conv = max_pairs_per_conv
        self.difficulty_threshold = difficulty_threshold
        self.groups = []
        self.sensitive_terms = ("password", "credit card")


    def _build_dialogue_units(self, line):
        data = normalize_dialogue(json.loads(line.strip()))
        conv_text = "".join(
            turn[role] + " " for turn in data["conversation"]
            for role in ("human", "assistant") if role in turn
        )
        scene = data.get("category", "train")
        if isinstance(scene, list):
            scene = scene[0] if scene else "train"

        tokens = self.llm_client.tokenize_text(conv_text)
        max_pairs = min(len(tokens) - 1, self.max_pairs_per_conv)
        now = datetime.now()
        prefix_ids = prompt_start(self.llm_client)
        start_len = len(prefix_ids)
        prefix_bytes = bytearray()
        sequence = (*prefix_ids, *(piece.token_id for piece in tokens[:max_pairs]))
        units = []

        hidden = None
        if self.encoder is not None and max_pairs>0:
            hidden = self.encoder.encode(sequence, range(start_len, len(sequence)))
        for piece, target in zip(tokens[:max_pairs], tokens[1:max_pairs + 1]):
            prefix_ids.append(piece.token_id)
            prefix_bytes.extend(piece.raw)

            context = prefix_bytes.decode("utf-8", errors="ignore")
            k = (self.llm_client.get_embedding(context) if hidden is None
                 else hidden[len(prefix_ids)-1-start_len].copy())
            e = self.beta * (len(prefix_ids) - start_len)
            content = (prefix_bytes + target.raw).decode("utf-8", errors="ignore").lower()
            p = min(sum(0.15 for w in self.sensitive_terms if w in content), 1.0)
            native = self.llm_client.get_token_probability(prefix_ids, target.token_id)
            d = 1.0 - native
            if d >= self.difficulty_threshold:
                units.append(EnhancedMemoryUnit(
                    k, target.retrieval_value(), now, scene,
                    weight=1.0, energy_cost=e, privacy_score=p, difficulty=d,
                    mlpm_position=MLPMPosition(target.token_id, sequence if self.keep_sequence else (), len(prefix_ids)-1),
                ))
                units[-1].native = native
        return units


    @staticmethod
    def _encode_dialogue_units(units):
        if not units:
            return gzip.compress(b"null", compresslevel=1)

        first = units[0]
        data = {
            "timestamp": first.timestamp.isoformat(),
            "scene": first.scene_tag,
            "sequence": first.mlpm_position.sequence,
            "units": [
                {
                    "key": unit.key.tobytes().hex(),
                    "dtype": unit.key.dtype.str,
                    "target": {"bytes": unit.target.hex()} if isinstance(unit.target, bytes) else unit.target,
                    "native": unit.native,
                    "energy": unit.energy_cost,
                    "privacy": unit.privacy_score,
                    "difficulty": unit.difficulty,
                    "target_id": unit.mlpm_position.target_id,
                    "index": unit.mlpm_position.index,
                }
                for unit in units
            ],
        }
        return gzip.compress(json.dumps(data, ensure_ascii=True).encode("utf-8"), compresslevel=1)


    @staticmethod
    def _decode_dialogue_units(payload):
        data = json.loads(gzip.decompress(payload))
        if data is None:
            return

        timestamp = datetime.fromisoformat(data["timestamp"])
        sequence = tuple(data["sequence"])
        for row in data["units"]:
            key = np.frombuffer(bytes.fromhex(row["key"]), dtype=row["dtype"]).copy()
            target = row["target"]
            if isinstance(target, dict):
                target = bytes.fromhex(target["bytes"])
            unit = EnhancedMemoryUnit(
                key, target, timestamp, data["scene"],
                energy_cost=row["energy"], privacy_score=row["privacy"], difficulty=row["difficulty"],
                mlpm_position=MLPMPosition(row["target_id"], sequence, row["index"]),
            )

            unit.native = row["native"]
            yield unit


    def _record_group(self, units):

        from collections import deque
        if not self.groups:
            self.banks = {}
        idx = len(self.groups)
        self.groups.append(units)
        device = idx % getattr(self, "shards", 1)
        queue, total = self.banks.get(device, (deque(), 0))
        queue.append(idx)
        total += len(units)
        while total > CONFIG["max_memory_units"]:
            old = self.groups[queue[0]]
            remove = min(len(old), total-CONFIG["max_memory_units"])
            del old[:remove]
            total -= remove
            if not old:
                queue.popleft()
        self.banks[device] = queue, total


    def build_memory_bank_from_file(self, filepath, max_conversations=None, checkpoint_path=None, records=None):
        if records is None:
            with open(filepath, encoding="utf-8-sig") as f:
                lines = list(islice(f, max_conversations))
        else:
            lines = records

        llm = self.llm_client
        run_config = {
            "version": 3, "keep_sequence": self.keep_sequence,
            "sensitive_terms": self.sensitive_terms,
            "training_data": hashlib.sha256("".join(lines).encode("utf-8")).hexdigest(),
            "endpoint": llm.base_url,
            "model": llm.model,
            "vocab_size": llm.vocab_size,
            "bos": llm.get_bos_token(),
            "top_k": llm.top_k,
            "embedding": llm.embedding_source,
            "max_pairs": self.max_pairs_per_conv,
            "difficulty_threshold": self.difficulty_threshold,
            "beta": self.beta,
            "max_size": CONFIG["max_memory_units"],
        }
        fingerprint = hashlib.sha256(json.dumps(run_config, sort_keys=True).encode("utf-8")).hexdigest()
        path = Path(checkpoint_path or ROOT / f".vldb-r3-15-memory-{fingerprint[:16]}.sqlite3").resolve()
        print(f"[CHECKPOINT] {path}", flush=True)

        self.processed = 0
        self.build_seconds = 0.0
        with closing(sqlite3.connect(str(path))) as checkpoint:
            with checkpoint:
                checkpoint.execute(
                    "CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY, fingerprint TEXT NOT NULL)"
                )
                checkpoint.execute(
                    "CREATE TABLE IF NOT EXISTS dialogues ("
                    "number INTEGER PRIMARY KEY, elapsed REAL NOT NULL, units BLOB NOT NULL)"
                )
                checkpoint.execute("INSERT OR IGNORE INTO run VALUES (1, ?)", (fingerprint,))
                saved = checkpoint.execute("SELECT fingerprint FROM run WHERE id = 1").fetchone()
                if saved != (fingerprint,):
                    raise RuntimeError(f"检查点 {path} 与本次训练数据或配置不匹配，请使用新的检查点文件。")

            self.memory_bank.units.clear()
            self.groups.clear()
            for number, elapsed, payload in checkpoint.execute("SELECT * FROM dialogues ORDER BY number"):
                if number != self.processed + 1 or number > len(lines):
                    raise RuntimeError(f"检查点 {path} 中的训练对话序号不连续或超出范围。")
                units = list(self._decode_dialogue_units(payload))
                self._record_group(units)
                self.processed = number
                self.build_seconds += elapsed
            if self.processed:
                print(f"[RESUME] 已恢复 {self.processed}/{len(lines)} 条训练对话", flush=True)

            remaining = islice(lines, self.processed, None)
            with tqdm(remaining, total=len(lines), initial=self.processed, desc="处理训练对话") as progress:
                for number, line in enumerate(progress, start=self.processed + 1):
                    try:
                        started = time.monotonic()
                        units = self._build_dialogue_units(line)
                        elapsed = time.monotonic() - started
                        payload = self._encode_dialogue_units(units)
                        with checkpoint:
                            checkpoint.execute("INSERT INTO dialogues VALUES (?, ?, ?)", (number, elapsed, payload))
                    except Exception as exc:
                        raise RuntimeError(
                            f"Memory build failed at dialogue {number}: {exc}\n"
                            f"已完成对话的检查点：{path}。恢复服务后可用相同命令续跑。"
                        ) from exc
                    self._record_group(units)
                    self.processed = number
                    self.build_seconds += elapsed

        print(f"\n记忆库构建完成: 处理对话 {self.processed}，总记忆单元 M = {sum(map(len, self.groups))}")


def stream_groups(source, builder, forbidden):
    if not source:
        return
    with open(source, encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip():
                continue
            if dialogue_id(line) in forbidden:
                raise ValueError("在线训练流与静态数据重叠")
            group = builder._build_dialogue_units(line)
            if group:
                yield group


def dialogue_id(line):
    data = normalize_dialogue(json.loads(line))["conversation"]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).digest()


def load_splits(args):

    def read(path):
        with open(path, encoding="utf-8-sig") as f:
            return [s for s in f if s.strip()]
    if args.dataset:
        if args.validation_file or args.train_file or args.eval_file:
            raise ValueError("dataset 与三个预划分文件互斥")
        rows = read(args.dataset)

        a, b = round(.70*len(rows)), round(.79*len(rows))
        parts = [rows[:a], rows[a:b], rows[b:]]
    else:
        if not all((args.train_file, args.validation_file, args.eval_file)):
            raise ValueError("请提供 dataset 或训练、验证、测试三个文件")
        parts = [read(p) for p in (args.train_file, args.validation_file, args.eval_file)]
    seen = set()
    for name, rows in zip(("训练","验证","测试"), parts):
        if not rows:
            raise ValueError(name+"集为空")
        ids = {dialogue_id(s) for s in rows}
        if seen & ids:
            raise ValueError(name+"集与其他集合存在重复对话")
        seen.update(ids)
    args.forbidden = seen
    report(args, dict(stage="split", counts=list(map(len, parts)), protocol="chronological" if args.dataset else "provided"))
    return parts


def iter_answer_turns(llm_client, conversation):
    full_ctx = ""
    for turn in conversation:
        if "human" in turn:
            full_ctx += turn["human"] + " "
        if "assistant" not in turn or not turn["assistant"]:
            continue
        target_text = turn["assistant"]

        pieces = llm_client.tokenize_text(full_ctx + target_text)
        boundary = len(full_ctx.encode("utf-8"))
        offset = 0
        answer_start = 0
        for piece in pieces:
            offset += len(piece.raw)
            if offset > boundary:
                break
            answer_start += 1
        limit = getattr(llm_client, 'answer_limit', 0)
        target_tokens = pieces[answer_start:answer_start+limit if limit else None]
        prefix = pieces[:answer_start]
        if target_tokens and not prefix and llm_client.get_bos_token() is None:

            prefix, target_tokens = target_tokens[:1], target_tokens[1:]
        if target_tokens:
            yield prefix, target_tokens
        full_ctx += target_text + ' '
