"""Verify each training stream and compare the full-corpus Örgü runs."""
import hashlib
import json
from pathlib import Path

import numpy as np

from codec import Codec
from equal import DOCS, PARAMS, SEED, STEPS, TAG, WIDTH, ORIGINAL, omitted


def audit(key):
    t = Codec(key)
    stream = np.memmap(f"lm/cache/{key}.bin", mode="r",
                       dtype=np.uint16 if key == "orgu52" else np.uint32)
    ends = np.flatnonzero(stream == t.eos)
    assert len(ends) == DOCS
    raw_bytes = start = 0
    digest = hashlib.sha256()
    with open("lm/cache/train.jsonl", "rb") as f:
        for end in ends:
            line = next(f)
            digest.update(line)
            text = json.loads(line)
            raw_bytes += len(text.encode())
            assert stream[start] == t.bos
            assert t.dec(stream[start+1:end].tolist()) == text
            start = int(end)+1
        assert not f.read() and start == len(stream)
    return dict(sha256=hashlib.sha256(stream).hexdigest(), raw_bytes=raw_bytes,
                source_sha256=digest.hexdigest(), docs=DOCS, text_tokens=len(stream)-2*DOCS)


def compare(v2=False):
    checked = json.loads(Path("lm/cache/equal-audit.json").read_text())
    if v2:
        checked["orgu88v2"] = audit("orgu88v2")
    assert len({c["source_sha256"] for c in checked.values()}) == 1
    docs = json.loads(Path("lm/cache/common.json").read_text())
    del docs["dev"]
    out = dict(seed=SEED, steps=STEPS, test_records=sum(map(len, docs.values())), models={})
    rng = np.random.default_rng(712)
    draws = {k: rng.integers(len(v), size=(5000, len(v)), dtype=np.int32) for k, v in docs.items()}
    samples = {}
    for key in (WIDTH if v2 else ORIGINAL):
        e = WIDTH[key]
        run = Path("lm/runs") / f"{TAG}-{key}-{SEED}"
        cfg = json.loads((run / "config.json").read_text())
        meta = json.loads((run / "input.json").read_text())
        assert cfg["params"] == PARAMS and cfg["e"] == e and cfg["omitted"] == omitted(key)
        assert cfg["seed"] == SEED and cfg["key"] == key
        assert cfg["steps"] == int((run / "step").read_text()) == STEPS
        assert meta["sha256"] == checked[key]["sha256"] and cfg["targets"] == meta["targets"]
        logs = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
        assert logs[-1]["step"] == STEPS and all(np.isfinite(x["nll"]) for x in logs)
        scores = json.loads((run / "test.json").read_text())
        row = out["models"][key] = dict(params=PARAMS, width=e, omitted=omitted(key),
            input=checked[key], seconds=logs[-1]["sec"], domains={})
        codec = Codec(key)
        total = np.zeros(3)
        draw = []
        for domain, texts in docs.items():
            a = np.array(scores[domain])
            assert np.isfinite(a).all() and (a > 0).all()
            assert np.array_equal(a[:, 0], [len(t.encode()) for t in texts])
            for t, n in zip(texts, a[:, 1]):
                ids = codec.enc(t)
                assert n == len(ids) <= cfg["ctx"] and codec.dec(ids) == t
            raw, tokens, bits = a.sum(axis=0)
            total += a.sum(axis=0)
            row["domains"][domain] = dict(tokens=int(tokens), bpb=bits/raw)
            ix = draws[domain]
            draw.append(a[:, 2][ix].sum(1)/a[:, 0][ix].sum(1))
        row.update(macro_bpb=np.mean([v["bpb"] for v in row["domains"].values()]),
                   micro_bpb=total[2]/total[0], test_tokens=int(total[1]),
                   test_bytes=int(total[0]), bits_per_token=total[2]/total[1])
        samples[key] = np.mean(draw, axis=0)
    candidate = "orgu88v2" if v2 else "orgu88"
    out[candidate+"_vs"] = {}
    a = out["models"][candidate]
    for ref in (ORIGINAL if v2 else ("orgu52", "bilge")):
        b = out["models"][ref]
        pct = 100*(1-samples[candidate]/samples[ref])
        out[candidate+"_vs"][ref] = dict(token_savings_pct=100*(1-a["test_tokens"]/b["test_tokens"]),
            macro_savings_pct=100*(1-a["macro_bpb"]/b["macro_bpb"]),
            ci95_pct=np.quantile(pct, [.025, .975]).tolist())
    Path("lm/equal-v2.json" if v2 else "lm/equal.json").write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    import sys
    if "--audit" in sys.argv:
        data = {}
        for k in ORIGINAL:
            data[k] = audit(k)
            print(k, data[k], flush=True)
        Path("lm/cache/equal-audit.json").write_text(json.dumps(data, indent=2))
    else:
        compare("--v2" in sys.argv)
