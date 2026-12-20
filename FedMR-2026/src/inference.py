import time
import numpy as np
import json
import math
from tqdm import tqdm
from sklearn.metrics.pairwise import euclidean_distances
from .config import K, TEMP
from .llm_client import prompt_start
from .builder import iter_answer_turns, normalize_dialogue


def knn(keys, targets, queries, labels, k=K, temperature=TEMP):

    count = min(k, len(keys))
    if not count:
        return np.zeros(len(labels)), np.empty((len(labels), 0), dtype=int)
    neighbors, probs = [], []
    for start in range(0, len(labels), 128):
        distances = euclidean_distances(queries[start:start+128], keys)
        ids = np.argpartition(distances, count-1, axis=1)[:, :count]
        d = np.take_along_axis(distances, ids, axis=1)
        w = np.exp((d.min(axis=1, keepdims=True)-d) / temperature)
        hits = targets[ids] == labels[start:start+128, None]
        probs.append((w*hits).sum(1)/w.sum(1))
        neighbors.append(ids)
    return np.concatenate(probs), np.vstack(neighbors)


def evaluate_fed(llm, clients, lines, encoder, dynamic=False, meter=None):
    retrieval_time = filter_time = 0.
    tokens = 0

    values = []

    for row, line in enumerate(tqdm(lines, desc="PPL")):
        c = clients[row % len(clients)]

        if dynamic and row >= len(clients):
            started = time.perf_counter()
            c.deploy(start=len(c.units))
            filter_time += time.perf_counter()-started
        turns = []
        conv = normalize_dialogue(json.loads(line))["conversation"]
        for prefix, answer in iter_answer_turns(llm, conv):
            ids = prompt_start(llm)+[p.token_id for p in prefix]
            buf = bytearray(b"".join(p.raw for p in prefix))
            nll = []
            for tok in answer:
                native = llm.get_token_probability(ids, tok.token_id, top_k=150)
                if c.search is None:
                    final = native
                else:
                    q = (encoder.encode(ids, [len(ids)-1])[0] if encoder is not None
                         else llm.get_embedding(buf.decode("utf-8", errors="ignore")))
                    started = time.perf_counter()
                    final = c.infer(q, tok.token_id, native, update=False)
                    retrieval_time += time.perf_counter()-started
                tokens += 1
                nll.append(-math.log(max(1e-300, final)))
                ids.append(tok.token_id)
                buf.extend(tok.raw)
            turns.append(math.exp(float(np.mean(nll))))
        if turns:
            values.append(float(np.mean(turns)))
    if not values:
        raise RuntimeError("无有效评估样本")
    if meter is not None:
        meter.details.update(scored_tokens=tokens, scored_dialogues=len(values),
                             retrieval_fusion_s=retrieval_time, test_filter_s=filter_time)
    return float(np.mean(values))
