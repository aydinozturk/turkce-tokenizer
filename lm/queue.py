"""Run the additional vocabulary trials, then compare with the original Ek on a common corpus."""

import json
import subprocess as sp
import sys
from pathlib import Path

import numpy as np

P = Path("lm/runs")


def train(key, tag, seed, steps):
    run = P / f"{tag}-{key}-{seed}"
    if not (run / "step").exists() or int((run / "step").read_text()) != steps:
        print("train", run, steps, flush=True)
        with open(run.with_suffix(".log"), "w") as log:
            sp.run(
                [
                    sys.executable,
                    "lm/fit.py",
                    key,
                    "--steps",
                    str(steps),
                    "--seed",
                    str(seed),
                    "--tag",
                    tag,
                ],
                stdout=log,
                check=True,
            )
    sp.run([sys.executable, "lm/verify.py", str(run)], check=True)
    if not (run / "mem-dev.json").exists():
        sp.run([sys.executable, "lm/hybrid.py", str(run)], check=True)
    dev = np.array(json.load(open(run / "dev.json"))["dev"])
    return dev[:, 2].sum() / dev[:, 0].sum()


keys = ["ek", "bpe", "bonur", "min", "trend", "ek8", "ek16"]
loss = {k: train(k, "pilot", 42, 2000) for k in keys}
print("development ranking", sorted(loss.items(), key=lambda p: p[1]), flush=True)
# Always retain Ek and BPE, add best other variant by validation BPB.
third = min([k for k in keys if k not in ["ek", "bpe"]], key=loss.get)
chosen = ["ek", "bpe", third]
Path("lm/selection.json").write_text(
    json.dumps(dict(dev=loss, chosen=chosen), indent=2)
)
for key in chosen:
    size = Path("lm/cache/" + key + ".bin").stat().st_size // 2
    train(key, "corpus", 73, (size - 1) // 4096)
