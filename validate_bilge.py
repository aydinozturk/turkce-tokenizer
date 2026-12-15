"""Confirm the selected sizes on unused Wikipedia records. Bilge ile geliştirilmiştir — https://bilge.gov.tr/license"""
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from bench_bilge import Ek144, FILE, FINAL, load_base, savings
from prune_bilge import training_texts


def main():
    sweep = json.loads(Path("results/bilge_sweep.json").read_text())
    minimum = max(sweep["thresholds"])
    base = load_base()
    tests = json.loads(Path("data/test.json").read_text())
    tests["wiki3"] = json.loads((FILE.parent / "wiki3.json").read_text())
    # At 84K only CNN with expanded selection fails among the seven sets.
    for key in ("original", "expanded"):
        for d, n in sweep["baseline"].items():
            assert (sweep[key]["84000"][d] >= n) == (key == "expanded" and d == "cnn")
    freq = Counter(w for s in tests["cnn"] for w, _ in base.pre_tokenizer.pre_tokenize_str(s))
    lo, hi = 84000, 88000
    cnn = {}
    while hi - lo > 1:
        mid = (lo + hi) // 2
        m = Ek144(base, size=mid, expanded=True)
        cnn[mid] = sum(count * len(m.split(w)) for w, count in freq.items())
        if cnn[mid] < sweep["baseline"]["cnn"]:
            hi = mid
        else:
            lo = mid
    print("Seven-set threshold", hi, cnn, flush=True)
    seen = {x[:100] for docs in tests.values() for x in docs}
    for expanded in (False, True):
        seen.update(x[:100] for x in training_texts(expanded))
    wiki = pq.read_table("data/wiki.parquet", columns=["text"])["text"].to_pylist()
    random.Random(42).shuffle(wiki)
    fresh = []
    for s in wiki[149000:154000]:
        text = s[:1500].strip()
        if len(s) > 300 and text[:100] not in seen:
            seen.add(text[:100])
            fresh.append(text)
    ref = {"fresh": [len(base.encode(s, add_special_tokens=False).ids) for s in fresh]}
    control = {d: [len(base.encode(s, add_special_tokens=False).ids) for s in tests[d]]
               for d in (*FINAL, "cnn")}
    result = {"seven_min": hi, "cnn": cnn, "records": len(fresh), "Bilge": sum(ref["fresh"])}
    for expanded in (False, True):
        rows = result["expanded" if expanded else "original"] = {}
        for size in (minimum, 84000, hi, 88000):
            m = Ek144(base, size=size, expanded=expanded)
            seq = [m.encode(s) for s in fresh]
            assert all(m.decode(ids) == s for ids, s in zip(seq, fresh))
            counts = {"fresh": list(map(len, seq))}
            row = rows[size] = {"tokens": sum(counts["fresh"]), "ci": savings(ref, counts, ("fresh",))}
            if size in (minimum, hi):
                previous = {d: [len(m.encode(s)) for s in docs] for d, docs in tests.items()}
                row["previous"] = {d: sum(v) for d, v in previous.items()}
                row["macro"] = savings(control, previous)
                row["cnn"] = savings(control, previous, ("cnn",))
                if size == hi:
                    assert all(n < sweep["baseline"][d] for d, n in row["previous"].items())
                assert row["macro"][1] > 0
            print(expanded, size, row, flush=True)
    Path("results/bilge_validation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
