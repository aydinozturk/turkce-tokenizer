"""Turkish evaluation for the local Örgü Base export, run from repository root."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from local import Orgu88V2, batch_logits, complete, default_model, load, mx


def score(texts):
    rows = sorted(
        [(i, tok.encode(s)) for i, s in enumerate(texts)], key=lambda x: len(x[1])
    )
    out = np.zeros(len(rows))
    while rows:
        n = min(64, max(1, 768 // len(rows[0][1])))
        batch, rows = rows[:n], rows[n:]
        width = len(batch[-1][1])
        assert width <= 2048
        a = np.full((len(batch), width + 1), tok.pad, dtype=np.int32)
        a[:, 0] = tok.bos
        for i, (_, ids) in enumerate(batch):
            a[i, 1 : 1 + len(ids)] = ids
        x = mx.array(a)
        ce = np.array(mx.fast.cross_entropy(batch_logits(w, x[:, :-1]), x[:, 1:]))
        for (i, ids), row in zip(batch, ce, strict=True):
            out[i] = row[: len(ids)].sum() / math.log(2)
    assert np.isfinite(out).all()
    return out


def corpus():
    domains = json.loads(Path("lm/cache/common.json").read_text())
    del domains["dev"]
    report = {}
    for name, texts in domains.items():
        bits = score(texts)
        count = sum(len(s.encode()) for s in texts)
        report[name] = {
            "n": len(texts),
            "bytes": count,
            "bpb": float(bits.sum() / count),
        }
        print(name, report[name], flush=True)
    print("macro", np.mean([x["bpb"] for x in report.values()]))
    return report


def contrasts():
    from tr_pairs import pairs

    rows = pairs()
    values = score(
        [x + y for _, p, q, a, b in rows for x in (p, q) for y in (a, b)]
    ).reshape(-1, 2, 2)
    results = {}
    for (tag, p, q, a, b), scores in zip(rows, values, strict=True):
        group = results.setdefault(tag, [])
        for prompt, answers, bits in [
            (p, (a, b), scores[0]),
            (q, (b, a), scores[1, ::-1]),
        ]:
            group.append(
                {
                    "prompt": prompt,
                    "good": answers[0],
                    "bad": answers[1],
                    "advantage_bits": float(bits[1] - bits[0]),
                }
            )
    for tag, group in results.items():
        wins = np.array([x["advantage_bits"] for x in group]) > 0
        print(
            tag,
            wins.sum(),
            len(group),
            wins.reshape(-1, 2).all(axis=1).sum(),
            [x["prompt"] + x["bad"] for x in group if x["advantage_bits"] <= 0][:2],
        )
    return results


def samples():
    out = []
    for prompt in [
        "Bir zamanlar küçük bir kasabada",
        "Dün akşam eve döndüğümde kapının önünde",
        "Türkiye'nin başkenti",
        "Güneş sisteminin en büyük gezegeni",
        "Yağmur yağmaya başlayınca şemsiyemi",
        "Ankara'da bu sabah başlayan yoğun kar yağışı nedeniyle",
        "Tencereye iki su bardağı su ekledikten sonra",
        "Ece'nin kalemi kırmızı, Can'ın kalemi mavi renkteydi. Ece'nin kaleminin rengi",
    ]:
        mx.random.seed(73)
        ans = complete(w, tok, prompt, 60, 0.7)
        print(ans[:205])
        out.append({"prompt": prompt, "text": ans})
    return out


if __name__ == "__main__":
    w, meta = load(default_model)
    tok = Orgu88V2()
    kind = sys.argv[1]
    result = {"samples": samples, "contrasts": contrasts, "corpus": corpus}[kind]()
    (default_model.parent / f"tr-{kind}.json").write_text(
        json.dumps({"meta": meta, "results": result}, ensure_ascii=False, indent=2)
    )
