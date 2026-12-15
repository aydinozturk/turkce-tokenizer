"""Evaluate the same raw documents. Targets include every text token, neither BOS nor EOS."""

import argparse
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from codec import Codec
from net import GPT


def restore(run):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    assert int((run / "step").read_text()) == cfg["steps"]
    model = GPT(layers=cfg["layers"], vocab=cfg.get("vocab", 52032),
                e=cfg.get("e", 128), omitted=cfg.get("omitted", 0))
    model.load_weights(str(run / "model.safetensors"))
    model.eval()
    mx.eval(model.parameters())
    return model, Codec(cfg["key"]), cfg


def measure(model, t, items, ctx, detail=False):
    items = sorted(items, key=lambda p: len(p[1]))
    scores = {}
    pos = 0
    while pos < len(items):
        length = len(items[pos][1])
        batch = items[pos : pos + min(64, max(1, 1536 // length))]
        pos += len(batch)
        w = max(len(ids) for _, ids in batch)
        assert w <= ctx
        arr = np.full((len(batch), w + 1), t.pad, dtype=np.int32)
        arr[:, 0] = t.bos
        for i, (_, ids) in enumerate(batch):
            arr[i, 1 : len(ids) + 1] = ids
        x = mx.array(arr)
        logits = model(x[:, :-1])
        ce = mx.fast.cross_entropy(logits.astype(mx.float32), x[:, 1:])
        bits = np.array(ce) / math.log(2)
        for (key, ids), row in zip(batch, bits):
            scores[key] = (
                row[: len(ids)].copy() if detail else float(row[: len(ids)].sum())
            )
    return scores


def prepare():
    groups = json.load(open("lm/cache/eval.json"))
    for name in ("ek", "min", "bpe", "bonur", "trend"):
        t = Codec(name)
        for k, docs in groups.items():

            def valid(s):
                ids = t.enc(s)
                return 0 < len(ids) <= 256 and t.dec(ids) == s

            groups[k] = list(filter(valid, docs))
        print(name, {k: len(v) for k, v in groups.items()})
    Path("lm/cache/common.json").write_text(json.dumps(groups, ensure_ascii=False))


def run_eval(run, split):
    m, t, cfg = restore(run)
    groups = json.load(open("lm/cache/common.json"))
    out = {}
    for domain, docs in groups.items():
        if (domain == "dev") != (split == "dev"):
            continue
        items = [(i, t.enc(s)) for i, s in enumerate(docs)]
        score = measure(m, t, items, cfg["ctx"])
        rows = [
            [len(s.encode()), len(items[i][1]), score[i]] for i, s in enumerate(docs)
        ]
        n, toks, bits = np.sum(rows, axis=0)
        out[domain] = rows
        print(run, domain, len(rows), int(n), int(toks), round(bits / n, 6), flush=True)
    (Path(run) / (split + ".json")).write_text(json.dumps(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    args = p.parse_args()
    if args.prepare:
        prepare()
    for run in args.runs:
        run_eval(run, args.split)
