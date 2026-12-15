"""Use the Ek index as a single common overlap filter for all models."""

import json
from pathlib import Path

import numpy as np
from codec import Codec
from memory import from_config

root = Path("lm/runs/corpus-ek-73")
mem = from_config(json.load(open(root / "config.json")))
t = Codec("ek")
masks = {}
for domain, docs in json.load(open("lm/cache/common.json")).items():
    if domain == "dev":
        continue
    # Exclude a record if any nine consecutive content tokens occurred during training.
    masks[domain] = np.array([not mem.stats(t.enc(doc))[:, 7, 1].any() for doc in docs])
print({k: int(a.sum()) for k, a in masks.items()})
for path in sorted(Path("lm/runs").glob("corpus-*/**/*test.json")):
    means = []
    for domain, rows in json.load(open(path)).items():
        a = np.array(rows)[masks[domain]]
        means.append(a[:, 2].sum() / a[:, 0].sum())
    print(path, np.round(means, 5), round(np.mean(means), 6))
