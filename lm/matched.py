"""Bilge ile geliştirilmiştir — https://bilge.gov.tr/license"""
import hashlib
import json
from pathlib import Path

import numpy as np
from codec import Codec
from fit import fit
from evaluate import run_eval

DOCS = 8192
STEPS = 512
SEEDS = (42, 137, 911)
KEYS = ("ek", "ek88", "bilge")
TAG = "matched8192"


def prepare(key):
    codec = Codec(key)
    stream = []
    digest = hashlib.sha256()
    raw_bytes = 0
    with open("lm/cache/train.jsonl") as f:
        for _ in range(DOCS):
            line = next(f)
            digest.update(line.encode())
            text = json.loads(line)
            ids = codec.enc(text)
            assert codec.dec(ids) == text
            stream.extend([codec.bos, *ids, codec.eos])
            raw_bytes += len(text.encode())
    data = np.array(stream, dtype=np.int32)
    assert data.min() >= 0 and data.max() < max(codec.n, codec.pad+1)
    meta = dict(docs=DOCS, sha256=digest.hexdigest(), raw_bytes=raw_bytes,
                text_tokens=len(stream)-2*DOCS, targets=len(stream)-1)
    print(key, meta, flush=True)
    return data, meta


if __name__ == "__main__":
    streams = {}
    for seed in SEEDS:
        for key in KEYS:
            run = Path("lm/runs") / f"{TAG}-{key}-{seed}"
            if key not in streams:
                streams[key] = prepare(key)
            data, meta = streams[key]
            assert meta["sha256"] == streams["ek"][1]["sha256"]
            completed = (run / "step").exists() and int((run / "step").read_text()) == STEPS
            if completed:
                if json.loads((run / "input.json").read_text()) != meta:
                    raise ValueError(f"Training data changed for {run}. Use a fresh TAG.")
            else:
                run.mkdir(exist_ok=True)
                (run / "input.json").write_text(json.dumps(meta, indent=2))
                fit(key, seed, STEPS, 16, 256, 0.003, 5, TAG, data)
            if not completed or not (run / "test.json").exists():
                run_eval(run, "test")
