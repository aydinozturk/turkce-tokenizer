"""Örgü Base. Tied embeddings, pre-RMSNorm, GQA, RoPE and SwiGLU."""

import math

import torch
import torch.nn.functional as F
from profiles import HEAD_DIM, T, V, selected
from torch import nn

if torch.cuda.is_available():
    from liger_kernel.ops.cross_entropy import LigerCrossEntropyFunction
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction


def norm(x, w):
    if not x.is_cuda:
        return F.rms_norm(x, w.shape, w, eps=1e-5)
    return LigerRMSNormFunction.apply(x, w, 1e-5, 0.0, "llama", False)


def rotate(x, c, s):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * c - b * s, b * c + a * s), dim=-1)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D, FF, L = cfg.width, cfg.ff, cfg.layers
        self.heads = (cfg.heads, cfg.kv_heads, cfg.kv_heads)
        self.qkv = nn.Linear(D, D + 2 * cfg.kv_width, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.up = nn.Linear(D, 2 * FF, bias=False)
        self.down = nn.Linear(FF, D, bias=False)
        self.attn_norm = nn.Parameter(torch.ones(D))
        self.ff_norm = nn.Parameter(torch.ones(D))
        for linear in (self.qkv, self.proj, self.up, self.down):
            nn.init.normal_(
                linear.weight,
                std=0.02
                / (math.sqrt(2 * L) if linear in (self.proj, self.down) else 1),
            )

    def forward(self, x, c, s):
        b, t, _ = x.shape
        q, k, v = (
            self.qkv(norm(x, self.attn_norm))
            .view(b, t, sum(self.heads), HEAD_DIM)
            .transpose(1, 2)
            .split(self.heads, dim=1)
        )
        y = F.scaled_dot_product_attention(
            rotate(q, c, s), rotate(k, c, s), v, is_causal=True, enable_gqa=True
        )
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, -1))
        a, b = self.up(norm(x, self.ff_norm)).chunk(2, dim=-1)
        hidden = LigerSiLUMulFunction.apply(a, b) if x.is_cuda else F.silu(a) * b
        return x + self.down(hidden)


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D, L = cfg.width, cfg.layers
        self.emb = nn.Embedding(V, D)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(L))
        self.final = nn.Parameter(torch.ones(D))
        half = HEAD_DIM // 2
        angles = torch.outer(torch.arange(T), 10000.0 ** (-torch.arange(half) / half))
        self.register_buffer("cos", angles.cos().bfloat16())
        self.register_buffer("sin", angles.sin().bfloat16())

    def forward(self, ids, targets=None):
        t = ids.size(1)
        x = self.emb(ids)
        if x.is_cuda:
            x = x.bfloat16()
        for layer in self.layers:
            x = layer(x, self.cos[:t], self.sin[:t])
        x = norm(x, self.final)
        if targets is None:
            return F.linear(x[:, -1], self.emb.weight)
        logits = F.linear(x.flatten(0, 1), self.emb.weight)
        if not logits.is_cuda:
            return F.cross_entropy(logits, targets.reshape(-1))
        return LigerCrossEntropyFunction.apply(
            logits,
            targets.reshape(-1),
            None,
            -100,
            0.0,
            0.0,
            "mean",
            None,
            False,
            False,
            False,
            torch.float32,
        )[0]


def setup():
    torch.manual_seed(73)
    _, cfg = selected()
    model = Model(cfg).cuda()
    print("params", sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.parameters() if p.ndim == dim],
                "weight_decay": 0.1 if dim == 2 else 0.0,
            }
            for dim in (1, 2)
        ],
        lr=1e-4,
        betas=(0.9, 0.95),
        fused=True,
    )
    return model, optimizer
