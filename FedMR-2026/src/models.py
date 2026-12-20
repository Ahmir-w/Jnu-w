import numpy as np
from typing import NamedTuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import MODES


def mlp(width, bounded=True):
    return nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 1),
                         nn.Sigmoid() if bounded else nn.Identity(), nn.Flatten(0))


def fit_mse(model, x, y, epochs):
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    for _ in range(epochs):
        for idx in torch.randperm(len(x)).split(256):
            loss = F.mse_loss(model(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


class Action(NamedTuple):
    mode: str
    le: float
    lp: float
    limit: int
    work: int


class Controller(nn.Module):

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.mode = nn.Linear(32, 3)
        self.params_head = nn.Linear(32, 4)
        self.value = nn.Linear(32, 1)
        self.opt = torch.optim.Adam(self.parameters(), lr=.003)
        self.history = {}


    def decide(self, state, cap, work, event=None):
        h = self.encoder(state)
        dist = torch.distributions.Categorical(logits=self.mode(h))
        normal = torch.distributions.Normal(self.params_head(h), .45)
        if event is None:
            mode, raw = dist.probs.argmax(), normal.mean
        else:
            mode, raw = dist.sample(), normal.sample()
            self.history[event] = (dist.log_prob(mode)+normal.log_prob(raw).sum(),
                                   self.value(h).squeeze(), dist.entropy())
        le, lp, size, budget = raw.sigmoid().tolist()
        return Action(MODES[int(mode)], le, lp, max(1, round(size*cap)),
                      max(1, round(budget*work)))


    def learn(self, rewards, costs, budget, discount=.95):

        if any(v > budget for v in costs.values()):
            raise RuntimeError("策略动作超出预算")
        future, losses = 0., []
        for event in reversed(list(self.history)):
            logp, v, entropy = self.history[event]
            future = rewards[event] + discount*future
            advantage = future-v
            losses.append(-logp*advantage.detach()+.5*advantage.square()-.01*entropy)
        self.opt.zero_grad()
        torch.stack(losses).mean().backward()
        nn.utils.clip_grad_norm_(self.parameters(), 1.)
        self.opt.step()
        self.history.clear()


class LocalHiddenEncoder:


    def __init__(self, path, layer, llm, device):
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        probe = "Hello 🧪!"
        if (tokenizer.encode(probe, add_special_tokens=False) != llm.tokenize(probe)
                or tokenizer.encode(probe, add_special_tokens=True) != llm.tokenize(probe, add_special=True)):
            raise RuntimeError("MLPM 本地 tokenizer 与推理服务的 token ID 或 BOS 不一致")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(
            path, local_files_only=True, torch_dtype=dtype
        ).to(device).eval()
        self.model.requires_grad_(False)
        self.device = device
        depth = self.model.config.num_hidden_layers
        self.layer = max(1, round(0.75 * depth)) if layer is None else layer
        if not -(depth + 1) <= self.layer <= depth:
            raise ValueError(f"MLPM 隐藏层索引 {self.layer} 超出范围")
        self.vocab_size = int(self.model.config.vocab_size)

        ids = tokenizer.encode("Federated memory test 中文", add_special_tokens=True)
        if len(ids) < 3:
            raise ValueError("无法构造因果性检查序列")
        prefix = self.encode(ids[:-1], [len(ids)-2])
        extended = self.encode(ids, [len(ids)-2])
        if not np.allclose(prefix, extended, rtol=.01, atol=.01):
            raise ValueError("追加 token 改变了前缀隐藏状态，请核对因果模型或数值精度")
        print(f"[Encoder] 本地 backbone={path} 层={self.layer} 词表={self.vocab_size}", flush=True)


    @torch.inference_mode()
    def encode(self, token_ids, positions):
        ids = torch.as_tensor([token_ids], dtype=torch.long, device=self.device)
        states = self.model(ids, use_cache=False, output_hidden_states=True).hidden_states
        return states[self.layer][0, list(positions)].float().cpu().numpy()


class MLPMBlock(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.gate = nn.Linear(width, 4 * width, bias=False)
        self.up = nn.Linear(width, 4 * width, bias=False)
        self.down = nn.Linear(4 * width, width, bias=False)


    def forward(self, x):
        update = self.down(F.silu(self.gate(x)) * self.up(x))
        return self.norm(x + update)


class MLPMemory(nn.Module):


    def __init__(self, input_dim, vocab_size):
        super().__init__()
        width = 256
        self.layers = nn.Sequential(
            nn.Linear(input_dim, width),
            *(MLPMBlock(width) for _ in range(8)),
            nn.Linear(width, vocab_size, bias=False),
        )


    def forward(self, x):
        return self.layers(x)
