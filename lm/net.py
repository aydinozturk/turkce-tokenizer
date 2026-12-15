import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


class Linear(nn.Linear):
    def __init__(self, i, o):
        super().__init__(i, o, bias=False)

    def __call__(self, x):
        return x @ self.weight.astype(x.dtype).T


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.h = d // 64
        self.qkv = Linear(d, 3 * d)
        self.out = Linear(d, d)
        self.gate = Linear(d, d * 6)
        self.down = Linear(d * 3, d)
        self.rope = nn.RoPE(64)

    def __call__(self, x):
        b, t, d = x.shape
        z = mx.fast.rms_norm(x, None, 1e-5)
        q, k, v = map(
            lambda a: a.reshape(b, t, self.h, 64).transpose(0, 2, 1, 3),
            mx.split(self.qkv(z), 3, axis=-1),
        )
        a = mx.fast.scaled_dot_product_attention(
            self.rope(q), self.rope(k), v, scale=0.125, mask="causal"
        )
        x = x + self.out(a.transpose(0, 2, 1, 3).reshape(b, t, d))
        u, v = mx.split(self.gate(mx.fast.rms_norm(x, None, 1e-5)), 2, axis=-1)
        return x + self.down(nn.silu(u) * v)


class GPT(nn.Module):
    def __init__(self, vocab=52032, d=256, layers=5, e=128, omitted=0):
        super().__init__()
        # Keep the Transformer unchanged. At most one coordinate per row
        # is fixed at zero to hit the exact embedding budget.
        if not 0 <= omitted < vocab:
            raise ValueError(omitted)
        self.omitted = omitted
        self.emb = mx.random.normal((vocab, e - bool(omitted))) * 0.04
        if omitted:
            self.extra = mx.random.normal((vocab-omitted, 1)) * 0.04
        self.up = Linear(e, d)
        self.blocks = [Block(d) for _ in range(layers)]
        self.proj = Linear(d, e)
        self.gain = mx.ones((e,)) * 1.5

    def __call__(self, ids, last=False):
        table = self.emb.astype(mx.bfloat16)
        if self.omitted:
            col = mx.pad(self.extra.astype(table.dtype), ((0, self.omitted), (0, 0)))
            table = mx.concatenate([table, col], axis=1)
        x = self.up(table[ids])
        for layer in self.blocks:
            x = layer(x)
        if last:
            x = x[:, -1:, :]
        z = self.proj(mx.fast.rms_norm(x, None, 1e-5))
        return mx.fast.rms_norm(z, self.gain.astype(z.dtype), 1e-5) @ table.T

    def size(self):
        return sum(v.size for _, v in tree_flatten(self.parameters()))
