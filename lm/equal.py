"""Full-corpus fixed-budget comparison. Bilge ile geliştirilmiştir — https://bilge.gov.tr/license"""
import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from codec import Codec
from evaluate import run_eval
from fit import fit
from net import GPT

TAG = "equal"
SEED = 73
DOCS = 175076
STEPS = 10917
ORIGINAL = ("orgu52", "orgu88", "bilge")
WIDTH = {"orgu52": 176, "orgu88": 104, "orgu88v2": 104, "bilge": 64}
VOCAB = {"orgu52": 52003, "orgu88": 88000, "orgu88v2": 88000, "bilge": 144000}
TABLE_BUDGET = 9205160  # 13,465,000 total including the five blocks
PARAMS = TABLE_BUDGET + 5 * 13 * 256**2


def omitted(key):
    return (VOCAB[key]+513)*WIDTH[key] - TABLE_BUDGET


def check_models(seed):
    reference = None
    for key, width in WIDTH.items():
        mx.random.seed(seed)
        m = GPT(vocab=VOCAB[key], e=width, omitted=omitted(key))
        assert m.size() == PARAMS
        blocks = dict(tree_flatten(m.blocks))
        if reference is None:
            reference = blocks
        else:
            assert all(mx.array_equal(w, reference[name]).item() for name, w in blocks.items())
        print(key, m.size(), width, omitted(key), flush=True)


def train(key, seed=SEED):
    codec = Codec(key)
    stream = np.memmap(f"lm/cache/{key}.bin", dtype=np.uint16 if key=="orgu52" else np.uint32, mode="r")
    assert stream.max() < VOCAB[key]
    assert stream[0] == codec.bos and stream[-1] == codec.eos
    assert np.count_nonzero(stream == codec.eos) == np.count_nonzero(stream == codec.bos) == DOCS
    assert math.ceil((len(stream)-1)/(STEPS*256)) <= 16
    meta = dict(docs=DOCS, targets=len(stream)-1, text_tokens=len(stream)-2*DOCS,
                sha256=hashlib.sha256(stream).hexdigest())
    run = Path("lm/runs") / f"{TAG}-{key}-{seed}"
    run.mkdir(exist_ok=True)
    if (run / "step").exists() and int((run / "step").read_text()) == STEPS:
        assert json.loads((run / "input.json").read_text()) == meta
    else:
        (run / "input.json").write_text(json.dumps(meta, indent=2))
        fit(key, seed, STEPS, 16, 256, 0.003, 5, TAG, stream, WIDTH[key], omitted(key))
    run_eval(run, "test")


if __name__ == "__main__":
    import sys
    check_models(SEED)
    for key in sys.argv[1:] or ORIGINAL:
        train(key)
