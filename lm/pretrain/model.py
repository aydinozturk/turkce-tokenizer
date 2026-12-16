"""Örgü-405M. Tied embeddings, pre-RMSNorm, GQA, RoPE and SwiGLU."""

import math

import torch
import torch.nn.functional as F
from liger_kernel.ops.cross_entropy import LigerCrossEntropyFunction
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from liger_kernel.ops.swiglu import LigerSiLUMulFunction
from torch import nn

V, D, FF, L, T = 88000, 1280, 3168, 18, 2048


def norm(x, w):
    return LigerRMSNormFunction.apply(x, w, 1e-5, 0.0, "llama", False)


def rotate(x, c, s):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * c - b * s, b * c + a * s), dim=-1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 1920, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.up = nn.Linear(D, 2 * FF, bias=False)
        self.down = nn.Linear(FF, D, bias=False)
        self.attn_norm = nn.Parameter(torch.ones(D))
        self.ff_norm = nn.Parameter(torch.ones(D))
        for l in (self.qkv, self.proj, self.up, self.down):
            nn.init.normal_(
                l.weight,
                std=0.02 / (math.sqrt(2 * L) if l in (self.proj, self.down) else 1),
            )

    def forward(self, x, c, s):
        b, t, _ = x.shape
        q, k, v = (
            self.qkv(norm(x, self.attn_norm))
            .view(b, t, 30, 64)
            .transpose(1, 2)
            .split([20, 5, 5], dim=1)
        )
        y = F.scaled_dot_product_attention(
            rotate(q, c, s), rotate(k, c, s), v, is_causal=True, enable_gqa=True
        )
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, D))
        a, b = self.up(norm(x, self.ff_norm)).chunk(2, dim=-1)
        return x + self.down(LigerSiLUMulFunction.apply(a, b))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.layers = nn.ModuleList(Block() for _ in range(L))
        self.final = nn.Parameter(torch.ones(D))
        angles = torch.outer(torch.arange(T), 10000.0 ** (-torch.arange(32) / 32))
        self.register_buffer("cos", angles.cos().bfloat16())
        self.register_buffer("sin", angles.sin().bfloat16())

    def forward(self, ids, targets=None):
        t = ids.size(1)
        x = self.emb(ids).bfloat16()
        for layer in self.layers:
            x = layer(x, self.cos[:t], self.sin[:t])
        x = norm(x, self.final)
        if targets is None:
            return F.linear(x[:, -1], self.emb.weight)
        logits = F.linear(x.view(-1, D), self.emb.weight)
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
    model = Model().cuda()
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
