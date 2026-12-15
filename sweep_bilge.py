"""Nested vocabulary search. Bilge ile geliştirilmiştir — https://bilge.gov.tr/license"""
import json
from pathlib import Path

import numpy as np

from bench_bilge import Ek144, FILE, FINAL, REV, load_base, probes, savings

SIZES = (72000, 76000, 80000, 84000, 88000)


def main():
    base = load_base()
    tests = json.loads(Path("data/test.json").read_text())
    tests["wiki3"] = json.loads((FILE.parent / "wiki3.json").read_text())
    ref = {d: [len(base.encode(s, add_special_tokens=False).ids) for s in docs]
           for d, docs in tests.items()}
    report = dict(revision=REV, baseline={d: sum(v) for d, v in ref.items()})
    pairs = probes()
    # Reuse pre-tokenization and count each distinct piece only once per size.
    pieces = {}
    docs = {}
    for d in FINAL:
        docs[d] = [np.array([pieces.setdefault(w, len(pieces))
                            for w, _ in base.pre_tokenizer.pre_tokenize_str(s)], dtype=int)
                   for s in tests[d]]
    for expanded in (False, True):
        rows = report["expanded" if expanded else "original"] = {}
        tag = "_expanded" if expanded else ""
        removed = json.loads((FILE.parent / f"removed{tag}.json").read_text())

        def evaluate(size, full=False):
            if size in rows and not full:
                return rows[size]["passes"]
            m = Ek144(base, size=size, expanded=expanded)
            ids = sorted(set(range(144000)) - set(removed[:144000-size]))
            assert m.tokens == [base.id_to_token(i) for i in ids]
            lengths = np.array([len(m.split(w)) for w in pieces])
            counts = {d: [int(lengths[ix].sum()) for ix in docs[d]] for d in FINAL}
            row = rows[size] = {d: sum(v) for d, v in counts.items()}
            row["total"] = sum(row.values())
            row["macro"] = savings(ref, counts, digits=9)
            row["passes"] = all(row[d] < sum(ref[d]) for d in FINAL) and row["macro"][1] > 0
            if full:
                row["errors"] = 0
                for d, texts in tests.items():
                    seq = [m.encode(s) for s in texts]
                    row["errors"] += sum(m.decode(a) != s for a, s in zip(seq, texts))
                    nums = list(map(len, seq))
                    if d in FINAL:
                        assert nums == counts[d]
                    row[d] = sum(nums)
                    counts[d] = nums
                assert not row["errors"]
                row["wiki3_ci"] = savings(ref, counts, ("wiki3",))
                row["roots"] = 0
                for word, root in pairs:
                    a = m.encode(word)
                    row["roots"] += any(m.decode(a[:i]) == root for i in range(1, len(a)))
            print(tag, size, row, flush=True)
            return row["passes"]

        for size in SIZES:
            evaluate(size, True)
        lo = max(s for s in SIZES if not rows[s]["passes"])
        hi = min((s for s in SIZES if rows[s]["passes"]), default=144000)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if evaluate(mid):
                hi = mid
            else:
                lo = mid
        if hi not in SIZES:
            evaluate(hi, True)
            assert rows[hi]["passes"]
        report.setdefault("thresholds", []).append(hi)
    Path("results/bilge_sweep.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
