import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy, copy
from .builder import dialogue_id
from .state import Monitor, report
from .feedback import features
from .reward import Episode
from .federated import FederatedCoordinator, Rounds, federate
from .selection import Edge


def train_loop(clients, args, llm, incoming):

    rounds = Rounds(clients, args, llm.model)
    try:
        rounds.submit()
        rounds.commit()
        for c in clients:
            c.refresh()
            c.train_predictor()
        for epoch in range(args.policy_epochs):
            episodes = [Episode(c, args.feedback_delay) for c in clients]
            for c in clients:
                c.policy.train()
                c.active.clear()
                c.pending.clear()

            for t in range(6):
                for i,(c,ep) in enumerate(zip(clients, episodes)):
                    first = 0 if t==0 else len(c.units)
                    added = 0
                    if epoch==0:
                        if c.chunks:
                            chunk = c.chunks.pop(0)
                            added += len(chunk)
                            c.observe(chunk)
                        group = next(incoming, None)
                        if group:
                            added += len(group)
                            c.observe(group)
                    if epoch:
                        first = t*len(c.units)//6
                        end = (t+1)*len(c.units)//6
                        ep.step(t, range(first, end), range(end))
                    else:
                        first = 0 if t==0 else max(0, len(c.units)-added)
                        ep.step(t, range(first, len(c.units)))

                if rounds.future is not None and rounds.future.done():
                    rounds.commit()
            for i,ep in enumerate(episodes):
                reward = ep.finish()
                print(f"[train] device={i} epoch={epoch+1} reward={reward:.6f} "
                      f"mean_cost={np.mean(list(ep.costs.values())):.5f}")
            if epoch==args.policy_epochs-1:

                for k,group in enumerate(incoming):
                    c = clients[k%len(clients)]
                    first = c.observe(group)
                    ep = Episode(c, args.feedback_delay)
                    ep.step(0, range(first, len(c.units)))
                    ep.finish()

            if rounds.future is not None:
                rounds.commit()
            rounds.submit()
        rounds.commit()
        for c in clients:
            c.policy.eval()
            c.refresh()
            c.deploy(available=range(len(c.units)), start=len(c.units))
    finally:
        rounds.close()


def continual(clients, args, builder):

    server = FederatedCoordinator(clients[0].keys.shape[1]+5)
    if clients[0].scorer is not None:
        server.model = deepcopy(clients[0].scorer)
    pending = None
    k = 0
    with ThreadPoolExecutor(max_workers=1) as pool, open(args.online_file, encoding="utf-8-sig") as f:
        while True:

            if pending is not None and pending.done():
                model, sent = pending.result()
                size = sum(p.numel()*p.element_size() for p in model.parameters())
                for i in sent:
                    clients[i].scorer = deepcopy(model)
                    clients[i].traffic += 2*size
                pending = None
            pos = f.tell()
            line = f.readline()
            if not line or (args.follow and not line.endswith("\n")):
                if not args.follow:
                    break
                f.seek(pos)
                time.sleep(.5)
                continue
            if not line.strip():
                continue
            if dialogue_id(line) in args.forbidden:
                raise ValueError("持续交互与静态数据重复")
            c = clients[k%len(clients)]
            group = builder._build_dialogue_units(line)
            if not group:
                continue
            start = c.observe(group)
            c.deploy(start=start)
            k += 1
            if pending is None:
                snap = {i: features(x.units) for i,x in enumerate(clients) if x.monitor.state[3].item()}
                pending = pool.submit(federate, server, snap)
            report(args, dict(stage="online", interactions=k, bank=len(c.units), active=len(c.active)))
        if pending is not None:
            pending.result()


def make_clients(groups, args, cap, alpha):
    count = 1 if args.exchange else min(args.fed_devices, len(groups), len(args.valid_groups))
    if not count:
        raise ValueError("训练或验证记忆为空")
    print(f"[本进程] 联邦客户端数量={count}，各自独立维护记忆和策略", flush=True)
    clients = []
    for i in range(count):
        shard = groups[i::count]
        history = [g for g in shard if g]
        if not history:
            raise ValueError("客户端没有可用的训练对话")
        valid = [copy(u) for g in args.valid_groups[i::count] for u in g]
        initial = max(1, len(history)//2)
        train = [copy(u) for g in history[:initial] for u in g]
        c = Edge(train, valid, cap, args.fed_budget, alpha)
        c.chunks = [[copy(u) for j in chunk for u in history[j]]
                    for chunk in np.array_split(np.arange(initial, len(history)), 6) if len(chunk)]
        c.monitor = Monitor(args, args.edge_id if args.exchange else i)
        clients.append(c)
    return clients
