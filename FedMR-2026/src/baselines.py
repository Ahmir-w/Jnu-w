import numpy as np
import json
import math
from tqdm import tqdm
import torch
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from copy import deepcopy, copy
from .llm_client import prompt_start
from .builder import iter_answer_turns, normalize_dialogue
from .state import TestMeter
from .models import LocalHiddenEncoder, MLPMemory
from .feedback import features
from .selection import Edge


def merge_local(c, window=100):
    merged = []
    for start in range(0, len(c.units), window):
        groups = {}
        for u in c.units[start:start+window]:
            groups.setdefault(u.target_id, []).append(u)
        for similar in groups.values():
            unit = copy(similar[0])
            unit.key = np.mean([s.key for s in similar], axis=0)
            unit.weight = sum(s.weight for s in similar)
            merged.append(unit)
    merged.sort(key=lambda u: u.weight, reverse=True)
    result = Edge(merged[:c.cap], c.valid, c.cap, c.budget, c.alpha)
    result.build_index(range(len(result.units)))
    return result


def mlpm_by_device(clients, args, llm, encoder, lines, validation):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mlpm_backbone:
        encoder = LocalHiddenEncoder(args.mlpm_backbone, args.mlpm_layer, llm, device)
    results = []
    for i,c in enumerate(clients):
        test = lines[i::len(clients)]
        if not test:
            continue
        model, vocab = train_mlpm(c.units, encoder, device)
        weight = .40
        if validation:
            candidates = (.10, .25, .35, .40, .45, .55, .60)
            scores = evaluate_mlpm(llm, model, vocab, encoder, validation[i::len(clients)], candidates, "MLPM 验证")
            weight = candidates[int(np.argmin(scores))]
        for line in test:
            with TestMeter(args, "mlpm"):
                results.append(float(evaluate_mlpm(llm, model, vocab, encoder, [line],
                                                   (weight,), "MLPM 测试")[0]))
        del model
    return float(np.mean(results))


def mlpm_training_features(units, encoder):
    targets = np.asarray([u.target_id for u in units], dtype=np.int64)
    if encoder is None:
        return np.stack([u.key for u in units]), targets
    if all(not u.mlpm_position.sequence for u in units):
        return np.stack([u.key for u in units]), targets
    groups = {}
    for row, unit in enumerate(units):
        position = unit.mlpm_position
        groups.setdefault(position.sequence, []).append((row, position.index))
    batches, rows = [], []
    for sequence, entries in tqdm(groups.items(), desc="提取 MLPM 训练隐藏状态"):
        indices, positions = zip(*entries)
        batches.append(encoder.encode(sequence[:max(positions) + 1], positions))
        rows.extend(indices)
    return np.concatenate(batches)[np.argsort(rows)], targets


def mlpm_teacher(features, labels, temperature):

    index = NearestNeighbors(n_neighbors=min(20, len(features) - 1), algorithm="brute")
    index.fit(features)
    distances, neighbors = index.kneighbors()
    squared = np.square(distances)
    weights = np.exp(-(squared - squared.min(axis=1, keepdims=True)) / temperature)
    weights /= weights.sum(axis=1, keepdims=True)
    return labels[neighbors], weights.astype(np.float32)


def mlpm_loss(logits, labels, neighbors, weights):
    log_probs = F.log_softmax(logits, dim=1)

    same_token = neighbors.unsqueeze(2) == neighbors.unsqueeze(1)
    mass = (same_token * weights.unsqueeze(1)).sum(dim=2)
    log_mass = mass.clamp_min(torch.finfo(weights.dtype).tiny).log()
    kl = (weights * (log_mass - log_probs.gather(1, neighbors))).sum(dim=1).mean()
    return 0.4 * kl + 0.6 * F.nll_loss(log_probs, labels)


def train_mlpm(units, encoder, device):
    if len(units) < 2:
        raise RuntimeError("MLPM 的留一 kNN 教师至少需要 2 个训练记忆单元")
    features, token_ids = mlpm_training_features(units, encoder)
    if encoder is None:
        vocabulary, labels = np.unique(token_ids, return_inverse=True)
        vocab_size = len(vocabulary)
    else:
        vocabulary = None
        labels, vocab_size = token_ids, encoder.vocab_size
        if token_ids.min() < 0 or token_ids.max() >= vocab_size:
            raise RuntimeError("训练 token ID 超出 MLPM 本地模型词表")

    print(f"[MLPM] 生成留一 kNN 教师，训练样本={len(labels)}，输出词表={vocab_size}", flush=True)
    neighbors, weights = mlpm_teacher(features, labels, 0.05 if encoder is None else 10.0)
    model = MLPMemory(features.shape[1], vocab_size).to(device)
    data = torch.utils.data.TensorDataset(
        torch.from_numpy(features).float(), torch.from_numpy(labels).long(),
        torch.from_numpy(neighbors).long(), torch.from_numpy(weights),
    )
    batches = torch.utils.data.DataLoader(data, batch_size=32, shuffle=True)
    epochs = 5
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.0)
    total_steps = epochs * len(batches)
    warmup_steps = max(1, round(0.03 * total_steps))


    def lr_multiplier(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return (total_steps - step) / (total_steps - warmup_steps)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    for epoch in range(epochs):
        epoch_loss = torch.zeros((), device=device)
        for x, y, nn_labels, nn_weights in batches:
            x, y = x.to(device), y.to(device)
            nn_labels, nn_weights = nn_labels.to(device), nn_weights.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = mlpm_loss(model(x), y, nn_labels, nn_weights)
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.detach() * len(x)
        mean_loss = float(epoch_loss.cpu()) / len(data)
        if not math.isfinite(mean_loss):
            raise RuntimeError("MLPM 训练损失出现非有限值")
        print(f"[MLPM] epoch={epoch + 1}/{epochs} KL+CE={mean_loss:.6f}", flush=True)
    return model.eval(), vocabulary


@torch.inference_mode()
def mlpm_target_probabilities(model, vocabulary, features, token_ids):
    targets = np.asarray(token_ids, dtype=np.int64)
    result = np.zeros(len(targets), dtype=np.float64)
    if vocabulary is None:
        if targets.min() < 0 or targets.max() >= model.layers[-1].out_features:
            raise RuntimeError("评估 token ID 超出 MLPM 本地模型词表")
        indices = targets
        rows = np.arange(len(targets))
    else:
        indices = np.searchsorted(vocabulary, targets).clip(max=len(vocabulary) - 1)
        rows = np.flatnonzero(vocabulary[indices] == targets)
    if rows.size:
        device = next(model.parameters()).device
        batch = torch.as_tensor(features[rows], dtype=torch.float32, device=device)
        target = torch.as_tensor(indices[rows], dtype=torch.long, device=device)
        logits = F.log_softmax(model(batch), dim=1)
        result[rows] = logits.gather(1, target[:, None]).squeeze(1).double().exp().cpu().numpy()
    return result


def evaluate_mlpm(llm, model, vocabulary, encoder, lines, weights, description):
    weights = np.asarray(weights, dtype=np.float64)[None, :]
    turn_ppl = []
    for line in tqdm(lines, desc=description):
        conversation = normalize_dialogue(json.loads(line.strip())).get("conversation", [])
        for prefix, targets in iter_answer_turns(llm, conversation):
            prefix_ids = prompt_start(llm) + [piece.token_id for piece in prefix]
            token_ids = [token.token_id for token in targets]
            if encoder is not None:
                start = len(prefix_ids) - 1
                features = encoder.encode(
                    prefix_ids + token_ids[:-1], range(start, start + len(targets))
                )
            else:
                prefix_bytes = bytearray(b"".join(piece.raw for piece in prefix))
                features = []
                for token in targets:
                    features.append(llm.get_embedding(prefix_bytes.decode("utf-8", errors="ignore")))
                    prefix_bytes.extend(token.raw)
                features = np.stack(features)
            p_memory = mlpm_target_probabilities(model, vocabulary, features, token_ids)
            p_lm = []
            for token_id in token_ids:
                p_lm.append(llm.get_token_probability(prefix_ids, token_id, top_k=150))
                prefix_ids.append(token_id)
            mixed = (1.0 - weights) * np.asarray(p_lm)[:, None] + weights * p_memory[:, None]
            turn_ppl.append(np.exp(-np.log(mixed.clip(1e-300, 1.0)).mean(axis=0)))
    if not turn_ppl:
        raise RuntimeError(f"{description}没有可计分的回答")
    return np.mean(turn_ppl, axis=0)
