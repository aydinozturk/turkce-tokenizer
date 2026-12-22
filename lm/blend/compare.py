"""Pilot: train control and enriched with lm/fit.py fit(), score both on identical held-out targets."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lm"))  # fit.py does `from net import GPT`
PILOT, RUNS = ROOT / "data/blend/pilot", ROOT / "lm/runs"
KEY, VOCAB, E, OMITTED, LAYERS, LR = (
    "orgu88v2",
    88000,
    104,
    192,
    5,
    0.003,
)  # LR = fit.py default
STEPS, CTX, BATCH, TARGETS, GRAM = 500, 256, 16, 32768, 32
TRAIN_TOKENS = STEPS * 4096 + 1
GROUPS = {
    "web": ["FineWeb2-HQ", "Cosmos", "Mogan"],
    "bilge": ["Wiki-Tr-Plus", "Synthetic-Web", "Synthetic-Stories", "Synthetic-Math"],
}
NAMES = [n for g in GROUPS.values() for n in g]
MUL, ONE = np.uint64(0x9E3779B97F4A7C15), np.uint64(1)


def read(path):
    size = path.stat().st_size
    if size % 4:
        raise ValueError(f"{path}: {size} bytes is not a uint32 array")
    return np.memmap(path, dtype="<u4", mode="r")


def grams(t, k=GRAM):
    """64-bit hashes of every k-token window along the last axis (wraparound arithmetic)."""
    t = np.asarray(t, dtype=np.uint64)
    m = t.shape[-1] - k + 1
    h = np.zeros(t.shape[:-1] + (m,), np.uint64)
    for i in range(k):
        h = h * MUL + t[..., i : i + m] + ONE
    return h


def snapshot(d):
    return {
        p.name: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in d.iterdir()
        if p.is_file()
    }


def preflight(pilot, runs, seed, tags, max_overlap, vocab=VOCAB):
    """Validate inputs and refuse overwrites before any training. Returns (train, val, checks)."""
    out = pilot / f"comparison-{seed}.json"
    if out.exists():
        raise FileExistsError(out)
    for t in tags.values():
        if (runs / f"{t}-{KEY}-{seed}").exists():
            raise FileExistsError(runs / f"{t}-{KEY}-{seed}")
    train, hashes, val = {}, {}, {}
    for k in tags:
        a = read(pilot / f"{k}.bin")
        if len(a) != TRAIN_TOKENS:
            raise ValueError(f"{k}.bin has {len(a)} tokens, expected {TRAIN_TOKENS}")
        if int(a.max()) >= vocab:
            raise ValueError(f"{k}.bin has token >= {vocab}")
        train[k], hashes[k] = a, np.sort(grams(a))  # sorted once, reused per eval
    for n in NAMES:
        a = read(pilot / f"{n}.val")
        if len(a) < TARGETS + 1:
            raise ValueError(f"{n}.val has {len(a)} tokens, need >= {TARGETS + 1}")
        val[n] = np.array(a[: TARGETS + 1])
        if int(val[n].max()) >= vocab:
            raise ValueError(f"{n}.val has token >= {vocab}")
    # Every scored window of GRAM tokens (inputs and targets) must be absent from both training streams.
    windows = TARGETS + 2 - GRAM

    def count(h, s):
        i = np.minimum(np.searchsorted(s, h), len(s) - 1)
        return int((s[i] == h).sum())

    overlap = {}
    for n in NAMES:
        h = grams(val[n])
        overlap[n] = {k: count(h, hashes[k]) for k in tags}
    frac = max(v for d in overlap.values() for v in d.values()) / windows
    if frac > max_overlap:
        raise ValueError(f"eval/training overlap {frac:.4g} > {max_overlap}: {overlap}")
    checks = {
        "train_tokens": {k: len(a) for k, a in train.items()},
        "val_targets_scored": {n: len(a) - 1 for n, a in val.items()},
        "max_token": max(int(a.max()) for a in [*train.values(), *val.values()]),
        "overlap_gram": GRAM,
        "overlap_windows_per_file": windows,
        "overlap_windows": overlap,
        "overlap_max_fraction": frac,
        "run_dirs_new": True,
        "comparison_new": True,
    }
    return train, val, checks


def train(stream, seed, tag):
    from fit import fit

    fit(
        KEY,
        seed,
        STEPS,
        BATCH,
        CTX,
        LR,
        LAYERS,
        tag,
        stream=stream,
        e=E,
        omitted=OMITTED,
    )
    run = RUNS / f"{tag}-{KEY}-{seed}"
    cfg = json.loads((run / "config.json").read_text())
    want = {
        "seed": seed,
        "steps": STEPS,
        "batch": BATCH,
        "ctx": CTX,
        "lr": LR,
        "layers": LAYERS,
        "e": E,
        "omitted": OMITTED,
        "vocab": VOCAB,
        "targets": TRAIN_TOKENS - 1,
    }
    if {k: cfg.get(k) for k in want} != want or (run / "step").read_text() != str(
        STEPS
    ):
        raise RuntimeError(f"unexpected run config in {run}: {cfg}")
    last = json.loads((run / "log.jsonl").read_text().splitlines()[-1])["nll"]
    if not math.isfinite(last):
        raise RuntimeError(f"non-finite training loss in {run}")
    return run, last


def load_model(run):
    import mlx.core as mx
    from net import GPT

    model = GPT(layers=LAYERS, vocab=VOCAB, e=E, omitted=OMITTED)
    model.load_weights(str(run / "model.safetensors"))
    mx.eval(model.parameters())
    return model


def nats(model, tokens, batch=BATCH):
    """Mean nats/token over the first TARGETS targets, in fixed non-overlapping CTX-token contexts, no padding."""
    import mlx.core as mx

    t = np.asarray(tokens[: TARGETS + 1], dtype=np.int32)
    if len(t) != TARGETS + 1:
        raise ValueError(f"need {TARGETS + 1} tokens, got {len(t)}")
    x, y = t[:-1].reshape(-1, CTX), t[1:].reshape(-1, CTX)
    total = 0.0
    for i in range(0, len(x), batch):
        loss = mx.fast.cross_entropy(
            model(mx.array(x[i : i + batch])), mx.array(y[i : i + batch])
        )
        total += mx.sum(loss.astype(mx.float32)).item()
    if not math.isfinite(total):
        raise RuntimeError("non-finite eval loss")
    return total / TARGETS


def summarize(control, enriched):
    rel = lambda a, b: (b - a) / a
    macro = {}
    for g, names in GROUPS.items():
        a, b = (float(np.mean([s[n] for n in names])) for s in (control, enriched))
        macro[g] = {"control": a, "enriched": b, "relative": rel(a, b)}
    return {
        "relative": {n: rel(control[n], enriched[n]) for n in NAMES},
        "macro": macro,
    }


def run(seed, max_overlap):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tags = {k: f"cmp-{k}-{stamp}" for k in ("control", "enriched")}
    before = snapshot(PILOT)
    streams, val, checks = preflight(PILOT, RUNS, seed, tags, max_overlap)
    RUNS.mkdir(exist_ok=True)  # fit() needs lm/runs to exist (relative to cwd root)
    runs, last = {}, {}
    for k, tag in tags.items():
        runs[k], last[k] = train(streams[k], seed, tag)
    score = {}
    for k in tags:
        model = load_model(runs[k])
        score[k] = {n: nats(model, val[n]) for n in NAMES}
        del model
    if snapshot(PILOT) != before:
        raise RuntimeError("pilot directory changed during run")
    checks.update(finite_loss=True, no_overwrite=True)
    result = dict(
        seed=seed,
        tags=tags,
        steps=STEPS,
        ctx=CTX,
        targets_per_file=TARGETS,
        nats_per_token=score,
        train_nll_last50=last,
        **summarize(score["control"], score["enriched"]),
        checks=checks,
    )
    with open(PILOT / f"comparison-{seed}.json", "x") as f:  # "x": never overwrite
        json.dump(result, f, indent=1, allow_nan=False)
    print(json.dumps(result["macro"], indent=1))


def fraction(s):
    v = float(s)
    if not 0.0 <= v <= 1.0:  # also rejects NaN
        raise argparse.ArgumentTypeError(f"{s} not in [0, 1]")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=73)
    p.add_argument(
        "--max-overlap",
        type=fraction,
        default=0.0,
        help="max fraction of eval windows found in training",
    )
    a = p.parse_args()
    os.chdir(ROOT)  # fit() writes to relative lm/runs
    run(a.seed, a.max_overlap)


if __name__ == "__main__":
    main()
