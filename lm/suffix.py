"""Preference for observed apostrophe suffix versus an alternative with the opposite vowel."""

import json
import re
import sys
from pathlib import Path

import numpy as np
from evaluate import measure, restore
from memory import from_config, mix


def examples():
    groups = json.load(open("lm/cache/common.json"))
    pairs = [
        ("da", "de"),
        ("ta", "te"),
        ("dan", "den"),
        ("tan", "ten"),
        ("ya", "ye"),
        ("ın", "in"),
        ("un", "ün"),
    ]
    swap = dict(pairs + [(v, k) for k, v in pairs])
    seen = set()
    for category, docs in groups.items():
        if category == "dev":
            continue
        for doc in docs:
            for m in re.finditer(r"\b(\w+)['’](" + "|".join(swap) + r")\b", doc):
                stem, suffix = m.groups()
                if not (stem.isalpha() or stem.isdecimal()):
                    continue
                key = (stem, suffix)
                if key in seen:
                    continue
                seen.add(key)
                prefix = doc[max(0, m.start() - 64) : m.start(2)]
                yield [category, stem, suffix, prefix + suffix, prefix + swap[suffix]]


def evaluate(run):
    rows = list(examples())
    m, t, cfg = restore(run)
    mem = from_config(cfg)
    setting = json.load(open(run / "memory.json"))
    encoded = [
        (i, t.enc(text)) for i, text in enumerate(x for r in rows for x in r[-2:])
    ]
    bits = measure(m, t, encoded, cfg["ctx"], True)
    values = []
    for i, ids in encoded:
        n, c = mem.stats([t.bos, *ids]).T
        p = mix(np.exp2(-bits[i].astype(float)), n, c, **setting)
        values.append([float(bits[i].sum()), float(-np.log2(p).sum())])
    scores = np.array(values).reshape(-1, 2, 2)
    pref = scores[:, 0, :] < scores[:, 1, :]
    numeric = np.array([r[1].isdecimal() for r in rows])
    print(run, len(rows), pref.sum(0), numeric.sum(), pref[numeric].sum(0), flush=True)
    (run / "suffix.json").write_text(
        json.dumps((scores[:, 1, :] - scores[:, 0, :]).tolist())
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        evaluate(Path(arg))
