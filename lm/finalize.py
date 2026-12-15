"""Evaluate locked experiments and write independent row-aligned metrics."""

import hashlib
import json
import subprocess as sp
import sys
from pathlib import Path

runs = []
sel = json.load(open("lm/selection.json"))
for tag, keys, seed in [("pilot", list(sel["dev"]), 42), ("corpus", sel["chosen"], 73)]:
    for key in keys:
        run = Path(f"lm/runs/{tag}-{key}-{seed}")
        cfg = json.load(open(run / "config.json"))
        assert int((run / "step").read_text()) == cfg["steps"]
        runs.append(run)
        if not (run / "mem-test.json").exists():
            sp.run([sys.executable, "lm/hybrid.py", str(run), "--test"], check=True)
        sp.run([sys.executable, "lm/agreement.py", str(run)], check=True)
sp.run([sys.executable, "lm/report.py"], check=True)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


with open("lm/checksums.txt", "w") as f:
    for run in runs:
        for path in sorted(run.iterdir()):
            print(sha(path), path, sep="  ", file=f)
    for path in [
        *sorted(Path("lm/cache").glob("*.bin")),
        Path("lm/cache/common.json"),
        *sorted(Path("models").glob("*.json")),
    ]:
        print(sha(path), path, sep="  ", file=f)
