"""Read blocks across file boundaries without copying the whole corpus."""

import numpy as np


class Blocks:
    def __init__(self, paths, width):
        self.parts = [
            np.memmap(p, dtype="<i4", mode="r") for p in paths if p.stat().st_size
        ]
        self.offsets = np.cumsum([0] + [a.size for a in self.parts])
        self.width = width
        assert all(a.min() >= 0 and a.max() <= 87998 for a in self.parts)

    def __len__(self):
        return (self.offsets[-1] - 1) // self.width

    def __getitem__(self, ids):
        starts = ids * self.width
        files = np.searchsorted(self.offsets, starts, side="right") - 1
        out = np.empty((len(ids), self.width + 1), dtype=np.int32)
        for row, start, f in zip(out, starts, files, strict=True):
            used = 0
            pos = start - self.offsets[f]
            while used < len(row):
                a = self.parts[f][pos : pos + len(row) - used]
                row[used : used + len(a)] = a
                used += len(a)
                f += 1
                pos = 0
        return out
