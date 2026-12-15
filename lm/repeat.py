"""Confirm pilot with fresh random initializations on the same training order."""

import json
import subprocess as sp
import sys
from pathlib import Path

import numpy as np

keys = ["ek", "bpe", "bonur", "min"]
for seed in (137, 911):
    for key in keys:
        run = Path("lm/runs") / f"repeat-{key}-{seed}"
        if not (run / "step").exists() or int((run / "step").read_text()) != 2000:
            print("train", run, flush=True)
            with open(run.with_suffix(".log"), "w") as f:
                sp.run(
                    [
                        sys.executable,
                        "lm/fit.py",
                        key,
                        "--tag",
                        "repeat",
                        "--seed",
                        str(seed),
                        "--steps",
                        "2000",
                    ],
                    check=True,
                    stdout=f,
                )
        if not (run / "mem-test.json").exists():
            for cmd in [["verify.py"], ["hybrid.py", "--test"], ["agreement.py"]]:
                sp.run([sys.executable, "lm/" + cmd[0], *cmd[1:], str(run)], check=True)
results = {}
for k in keys:
    scores = []
    for tag, seed in [("pilot", 42), ("repeat", 137), ("repeat", 911)]:
        run = Path("lm/runs") / f"{tag}-{k}-{seed}"
        row = []
        for path in ["test.json", "mem-test.json"]:
            domains = json.load(open(run / path))
            row.append(
                np.mean(
                    [
                        np.sum(a, axis=0)[2] / np.sum(a, axis=0)[0]
                        for a in domains.values()
                    ]
                )
            )
        row.extend((np.array(json.load(open(run / "agreement.json"))) > 0).mean(0))
        scores.append(row)
    results[k] = dict(
        scores=np.array(scores).tolist(),
        mean=np.mean(scores, axis=0).tolist(),
        std=np.std(scores, axis=0, ddof=1).tolist(),
    )
    print(k, results[k]["mean"], flush=True)
Path("lm/repeats.json").write_text(json.dumps(results, indent=2))
