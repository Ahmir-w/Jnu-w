import random
from copy import deepcopy, copy
from .config import MODES
from .builder import stream_groups
from .state import TestMeter
from .feedback import features
from .federated import FederatedCoordinator, federate
from .inference import evaluate_fed
from .training import make_clients, train_loop
from .baselines import merge_local, mlpm_by_device


def run_fed(groups, args, cap, llm, encoder, lines, mode, builder, validation):
    clients = make_clients(groups, args, cap, args.fusion)
    incoming = stream_groups(args.online_file, builder, args.forbidden)
    if mode is None:
        train_loop(clients, args, llm, incoming)
        with TestMeter(args, mode) as meter:
            return evaluate_fed(llm, clients, lines, encoder, True, meter)

    for k,group in enumerate(incoming):
        clients[k%len(clients)].chunks.append(group)

    if mode in MODES:
        for c in clients:
            if mode == "online-immediate":
                c.train_predictor()
            if mode == "offline":
                c.append([u for chunk in c.chunks for u in chunk])
        server = FederatedCoordinator(clients[0].keys.shape[1]+5)
        for step in range(1 if mode=="offline" else 1+max(len(c.chunks) for c in clients)):
            starts = []
            for c in clients:
                starts.append(0 if step==0 else len(c.units))
                if step and step<=len(c.chunks):
                    starts[-1] = c.append(c.chunks[step-1])
            online = {i: features(c.units) for i,c in enumerate(clients) if c.monitor.read()[3]}
            model, sent = federate(server, online)
            for i,c in enumerate(clients):
                if i in sent:
                    c.scorer = deepcopy(model)
                    c.traffic += 2*sum(p.numel()*p.element_size() for p in model.parameters())
                c.deploy(mode, start=starts[i])
    else:
        for c in clients:
            c.append([u for chunk in c.chunks for u in chunk])
        if mode=="mlpm":
            return mlpm_by_device(clients, args, llm, encoder, lines, validation)
        if mode=="merge":
            clients = [merge_local(c) for c in clients]
        else:
            for c in clients:
                ids = list(range(len(c.units)))
                if mode=="random":
                    ids = random.sample(ids, min(len(ids), cap))
                if mode=="pure":
                    ids = []
                c.build_index(ids)
    with TestMeter(args, mode) as meter:
        return evaluate_fed(llm, clients, lines, encoder, meter=meter)
