import json
import subprocess
from count import WORK, REVISIONS, PARTS, STRIDE

# Source order: encyclopedia, math, stories, web. Normalize for total bytes.
SHARES = (.30, .07, .28, .35)
if __name__ == "__main__":
    summary = json.loads((WORK/"train.json").read_text())
    jobs = []
    for i,name in enumerate(REVISIONS):
        weight = 10**10 * SHARES[i] / summary[name]["bytes"]
        for part in range(PARTS[i]):
            jobs.append(f"{i}-{part}.freq {weight} {STRIDE[i]}\n")
    subprocess.run(["g++", "-O3", "-std=c++17", "v2/merge.cpp", "-o", WORK/"merge"], check=True)
    subprocess.run(["./merge"], input="".join(jobs).encode(), cwd=WORK, check=True)
