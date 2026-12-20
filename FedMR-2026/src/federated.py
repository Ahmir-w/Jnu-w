import time
import numpy as np
import os
import torch
import torch.nn as nn
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy, copy
from .state import report
from .models import fit_mse, mlp
from .feedback import features


def local_update(global_model, snapshot, clip=1., sigma=.001):

    x, y = snapshot
    trained = fit_mse(deepcopy(global_model), x, y, 3)
    with torch.no_grad():
        vector = nn.utils.parameters_to_vector
        delta = vector(trained.parameters()) - vector(global_model.parameters())
        delta *= min(1., clip / max(float(delta.norm()), 1e-12))
        return len(x), delta + sigma * torch.randn_like(delta)


class FederatedCoordinator:

    def __init__(self, width):
        self.model = mlp(width).eval()
        self.cache = {}
        self.round = 0


    @torch.no_grad()
    def aggregate(self, updates):
        self.cache.update({i: v for i, v in updates.items() if v is not None})
        if not self.cache:
            return self.model
        total = sum(n for n, _ in self.cache.values())
        step = sum((n / total) * d for n, d in self.cache.values())
        model = deepcopy(self.model)
        nn.utils.vector_to_parameters(nn.utils.parameters_to_vector(model.parameters()) + step,
                                      model.parameters())
        self.model = model
        self.round += 1
        return model


def federate(server, snapshots, missing=()):
    frozen = server.model
    updates = {i: local_update(frozen, data) for i, data in snapshots.items()
               if i not in missing}
    return server.aggregate(updates), set(updates)


def atomic_array(path, **values):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez(f, **values)
    os.replace(tmp, path)


def wait_file(path, timeout):
    deadline = time.monotonic()+timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"等待同步文件超时 {path}")
        time.sleep(.05)


def serve(args):
    root = args.exchange
    root.mkdir(parents=True, exist_ok=True)
    (root/"server.lock").touch(exist_ok=False)
    participants = set(range(args.fed_devices))
    hellos = [root/f"device-{i}.npz" for i in sorted(participants)]
    for f in hellos:
        wait_file(f, args.join_timeout)
    specs = []
    for f in hellos:
        with np.load(f, allow_pickle=False) as d:
            specs.append((int(d["width"]), str(d["model"]), int(d["rounds"])))
    if len(set(specs)) != 1 or specs[0][2] != args.policy_epochs+1:
        raise ValueError("端侧特征维度、模型或训练轮数不一致")
    server = FederatedCoordinator(specs[0][0])

    def publish(r, senders):
        vector = nn.utils.parameters_to_vector(server.model.parameters()).detach().numpy()
        atomic_array(root/f"global-{r}.npz", vector=vector, senders=sorted(senders))
        return vector.shape
    shape = publish(0, set())
    for r in range(1, args.policy_epochs+2):
        started = time.monotonic()
        read_bytes = 0
        deadline = time.monotonic()+args.round_timeout
        pending, updates = participants.copy(), {}
        while pending and time.monotonic()<deadline:
            for i in list(pending):
                f = root/f"delta-{r}-{i}.npz"
                if not f.exists():
                    continue
                read_bytes += f.stat().st_size
                with np.load(f, allow_pickle=False) as data:
                    n, d = int(data["count"]), data["delta"]
                if n:
                    if n<0 or d.shape != shape or not np.isfinite(d).all():
                        raise ValueError("无效参数更新")
                    updates[i] = n, torch.from_numpy(d).float()
                pending.remove(i)
            if pending:
                time.sleep(.05)
        server.aggregate(updates)
        publish(r, updates)
        print(f"[server] round={r} received={sorted(updates)} cached={sorted(set(server.cache)-set(updates))}", flush=True)
        report(args, dict(stage="server", round=r, seconds=time.monotonic()-started,
                          received=sorted(updates), cached=sorted(set(server.cache)-set(updates)),
                          missing=sorted(pending), files_read_bytes=read_bytes,
                          published_file_bytes=(root/f"global-{r}.npz").stat().st_size))


def receive(root, r, model, timeout):
    path = root/f"global-{r}.npz"
    wait_file(path, timeout)
    with np.load(path, allow_pickle=False) as d:
        model = deepcopy(model)
        vector = torch.from_numpy(d["vector"]).float()
        if vector.numel() != sum(p.numel() for p in model.parameters()):
            raise ValueError("全局评分器尺寸不匹配")
        nn.utils.vector_to_parameters(vector, model.parameters())
        return model, set(d["senders"].tolist())


class Rounds:

    def __init__(self, clients, args, model_name):
        self.clients, self.args = clients, args
        self.server = FederatedCoordinator(clients[0].keys.shape[1]+5)
        self.r = 0
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.root = args.exchange
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)
            hello = self.root/f"device-{args.edge_id}.npz"
            if hello.exists() or (self.root/"global-0.npz").exists():
                raise ValueError("请使用新的共享实验目录，避免读取旧轮次")
            atomic_array(hello, width=clients[0].keys.shape[1]+5, model=model_name,
                         rounds=args.policy_epochs+1)
            self.server.model, _ = receive(self.root, 0, self.server.model, args.join_timeout)
        for c in clients:
            c.scorer = None


    def submit(self):
        assert self.future is None
        self.started = time.monotonic()
        self.r += 1

        snap = {i: features(c.units) for i,c in enumerate(self.clients)
                if c.monitor.state[3].item() == 1}
        self.online = set(snap)
        if self.root:
            self.future = self.pool.submit(self.exchange, self.r, snap)
        else:
            self.future = self.pool.submit(federate, self.server, snap)


    def exchange(self, r, snap):
        args = self.args
        n, delta = (local_update(self.server.model, snap[0]) if 0 in snap
                    else (0, torch.empty(0)))
        atomic_array(self.root/f"delta-{r}-{args.edge_id}.npz", count=n, delta=delta.numpy())
        model, senders = receive(self.root, r, self.server.model, args.round_timeout+args.join_timeout)
        self.server.model = model
        return model, ({0} if args.edge_id in senders else set())


    def commit(self):
        model, sent = self.future.result()
        self.future = None
        size = sum(p.numel()*p.element_size() for p in model.parameters())
        report(self.args, dict(stage="round", round=self.r, device=self.args.edge_id,
               submit_to_commit_s=time.monotonic()-self.started, fresh=len(sent),
               upload_file_bytes=(self.root/f"delta-{self.r}-{self.args.edge_id}.npz").stat().st_size if self.root else None,
               download_file_bytes=(self.root/f"global-{self.r}.npz").stat().st_size if self.root else None))
        for i, c in enumerate(self.clients):
            if i in self.online:
                c.scorer = deepcopy(model)
                c.traffic += (1 + int(i in sent))*size
        print(f"[FedMR] round={self.r} fresh={len(sent)}/{len(self.clients)} "
              f"local_units={[len(c.units) for c in self.clients]} "
              f"retrievals={[sum(u.retrieval_freq for u in c.units) for c in self.clients]}", flush=True)


    def close(self):
        self.pool.shutdown(wait=True)
