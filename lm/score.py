"""Rank alternatives for the same sentence. Each result includes all text tokens."""

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate import measure, restore
from memory import from_config, mix


def rank(run, choices, memory):
    model, t, cfg = restore(run)
    items = []
    for i, s in enumerate(choices):
        ids = t.enc(s)
        if not 0 < len(ids) <= cfg["ctx"] or t.dec(ids) != s:
            raise ValueError(
                f"Girdi 1–{cfg['ctx']} token olmalı ve kayıpsız çözülebilmeli."
            )
        items.append((i, ids))
    bits = measure(model, t, items, cfg["ctx"], True)
    if memory:
        mem = from_config(cfg)
        setting = json.load(open(run / "memory.json"))
    rows = []
    for i, ids in items:
        raw = bits[i].astype(float)
        score = raw.sum()
        if memory:
            n, c = mem.stats([t.bos, *ids]).T
            score = -np.log2(mix(np.exp2(-raw), n, c, **setting)).sum()
        rows.append((score, score / len(choices[i].encode()), choices[i]))
    return sorted(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("choices", nargs="+")
    p.add_argument("--run", type=Path, default=Path("lm/runs/corpus-ek-73"))
    p.add_argument("--memory", action="store_true")
    args = p.parse_args()
    for bits, bpb, s in rank(args.run, args.choices, args.memory):
        print(f"{bits:.2f} bit  {bpb:.3f} bit/bayt  {s}")
