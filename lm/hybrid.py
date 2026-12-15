import argparse
import json
from pathlib import Path

import numpy as np
from evaluate import measure, restore
from memory import from_config, mix


def evaluate(run, test=False):
    model, t, cfg = restore(run)
    mem = from_config(cfg)
    groups = json.load(open("lm/cache/common.json"))
    base = {}
    enhanced = {}
    for domain, docs in groups.items():
        if domain != "dev" and not test:
            continue
        items = [(i, t.enc(s)) for i, s in enumerate(docs)]
        assert all(t.dec(ids) == docs[i] and len(ids) <= cfg["ctx"] for i, ids in items)
        bits = measure(model, t, items, cfg["ctx"], True)
        stats = np.concatenate([mem.stats([t.bos, *ids]) for _, ids in items])
        raw = np.concatenate([bits[i] for i, _ in items]).astype(float)
        prob = np.exp2(-raw)
        total, hits = stats.T
        lengths = np.array([len(s.encode()) for s in docs])

        def mixed(a, b):
            return -np.log2(mix(prob, total, hits, a, b))

        if domain == "dev":
            best, cap, smooth = min(
                (mixed(a, b).sum(), a, b)
                for a in (0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95)
                for b in (0.25, 1.0, 4.0, 16.0, 64.0)
            )
            setting = dict(cap=cap, smooth=smooth)
            (run / "memory.json").write_text(json.dumps(setting))
            print(run, setting, flush=True)
        hybrid = mixed(cap, smooth)
        lens = [len(ids) for i, ids in items]
        idx = np.cumsum([0] + lens[:-1])

        def rows(x):
            return np.column_stack([lengths, lens, np.add.reduceat(x, idx)]).tolist()

        base[domain] = rows(raw)
        enhanced[domain] = rows(hybrid)
        print(
            run,
            domain,
            round(raw.sum() / lengths.sum(), 6),
            round(hybrid.sum() / lengths.sum(), 6),
            flush=True,
        )
    for group in [base, enhanced]:
        prefix = "mem-" if group is enhanced else ""
        (run / (prefix + "dev.json")).write_text(json.dumps({"dev": group.pop("dev")}))
        if test:
            (run / (prefix + "test.json")).write_text(json.dumps(group))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    for run in a.runs:
        evaluate(run, a.test)
