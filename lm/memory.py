import ctypes as ct
import hashlib
from pathlib import Path

import numpy as np


def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)


class Memory:
    def __init__(self, data):
        self.lib = ct.CDLL("lm/cache/ngram.dylib")
        self.lib.build.restype = self.lib.stats.restype = self.lib.hist.restype = None
        self.data = np.asarray(data, dtype=np.uint16, order="C")
        assert self.data.ndim == 1 and len(data) < 2**31
        fid = hashlib.sha256(self.data).hexdigest()[:24]
        path = Path("lm/cache") / (fid + ".idx")
        if not path.exists():
            order = np.empty(len(data), np.int32)
            self.lib.build(ptr(self.data), len(data), ptr(order))
            order.tofile(path.with_suffix(".partial"))
            path.with_suffix(".partial").replace(path)
        self.maximum = int(self.data.max())
        self.order = np.memmap(path, dtype=np.int32, mode="r")
        assert len(self.order) == len(data)

    def stats(self, ids):
        a = np.asarray(ids, dtype=np.uint16, order="C")
        out = np.zeros((len(a) - 1, 8, 2), np.int32)
        self.lib.stats(
            ptr(self.data), len(self.data), ptr(self.order), ptr(a), len(a), ptr(out)
        )
        return out

    def hist(self, ids, vocab):
        assert vocab > self.maximum
        a = np.asarray(ids[-8:], dtype=np.uint16, order="C")
        out = np.zeros((8, vocab), np.int32)
        self.lib.hist(
            ptr(self.data),
            len(self.data),
            ptr(self.order),
            ptr(a),
            len(a),
            ptr(out),
            vocab,
        )
        return out


def from_config(cfg):
    data = np.memmap("lm/cache/" + cfg["key"] + ".bin", mode="r", dtype=np.uint16)
    return Memory(data[: 1 + cfg["steps"] * cfg["batch"] * cfg["ctx"]])


# Each row is a normalized mixture: lambda = cap * count / (count + scale).
def mix(prob, total, hits, cap, smooth):
    p = np.asarray(prob, dtype=np.float64)
    for i in range(8):
        n = total[i]
        c = hits[i]
        scale = smooth * (8 if i == 0 else 1 if i == 1 else 0.25)
        w = cap * (0.35 if i == 0 else 1.0) / (n + scale)
        p = (1 - w * n) * p + w * c
    return p


if __name__ == "__main__":
    rng = np.random.default_rng(12)
    data = rng.integers(0, 5, 2000)
    mem = Memory(data)
    ids = list(data[-35:]) + [2]
    stats = mem.stats(ids)
    for i in range(1, len(ids)):
        hist = mem.hist(ids[:i], 5)
        for k in range(1, 9):
            ref = np.zeros(5)
            if i >= k:
                for j in range(k, len(data)):
                    if list(data[j - k : j]) == ids[i - k : i]:
                        ref[data[j]] += 1
            assert (hist[k - 1] == ref).all()
            assert list(stats[i - 1, k - 1]) == [ref.sum(), ref[ids[i]]]
        assert abs(mix(np.ones(5) * 0.2, hist.sum(1), hist, 0.45, 3).sum() - 1) < 1e-6
    print("Index, prefix matching and normalized mixture OK")
