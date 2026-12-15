"""Check whether the n-gram memory by itself accounts for all of the gain."""

import json
import sys
from pathlib import Path

import numpy as np
from codec import Codec
from memory import from_config, mix


def control(run):
    cfg = json.load(open(run / "config.json"))
    t = Codec(cfg["key"])
    mem = from_config(cfg)
    counts = np.bincount(mem.data, minlength=52032) + 0.1
    unigram = counts / counts.sum()
    groups = json.load(open("lm/cache/common.json"))
    out = {}
    for name, docs in groups.items():
        ids = [t.enc(s) for s in docs]
        nbytes = sum(len(s.encode()) for s in docs)
        total, hits = np.concatenate([mem.stats([t.bos, *seq]) for seq in ids]).T
        p = unigram[np.concatenate(ids)]

        def bpb(cap, smooth):
            return -np.log2(mix(p, total, hits, cap, smooth)).sum() / nbytes

        if name == "dev":
            _, a, b = min(
                (bpb(cap, smooth), cap, smooth)
                for cap in (0.35, 0.5, 0.65, 0.8, 0.95, 0.99)
                for smooth in (0.25, 1, 4, 16, 64)
            )
        out[name] = [float(-np.log2(p).sum() / nbytes), float(bpb(a, b))]
    mean = np.mean([v for k, v in out.items() if k != "dev"], axis=0)
    print(run, a, b, mean, flush=True)
    (run / "control.json").write_text(
        json.dumps(dict(cap=a, smooth=b, domains=out, macro=mean.tolist()), indent=2)
    )


if __name__ == "__main__":
    for path in sys.argv[1:]:
        control(Path(path))
