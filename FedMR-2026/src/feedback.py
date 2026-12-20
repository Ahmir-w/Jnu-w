import time
import numpy as np
import math
import torch
from .config import CONFIG


def recent_count(u, now):
    return u.recent * math.exp(-max(0., now-u.last_hit)/CONFIG["recent_seconds"])


def features(units):
    now = time.time()
    aux = np.asarray([[u.weight, u.difficulty, u.privacy_score,
                       min(1., max(0., (now-u.timestamp.timestamp()) / 86400)),
                       min(1., recent_count(u, now) / 100)] for u in units], dtype=np.float32)
    x = torch.from_numpy(np.column_stack(([u.key for u in units], aux))).float()
    y = torch.sigmoid(x[:, -5:] @ torch.tensor([1., .5, -.3, -.1, .5]))
    return x, y


def feedback(units, indices, gain, rho=1.):
    for idx in indices:
        u = units[idx]
        now = time.time()
        u.recent = recent_count(u, now)+1.
        u.last_hit = now
        u.retrieval_freq += 1
        u.weight = min(5., max(1., u.weight + rho * float(gain)))
