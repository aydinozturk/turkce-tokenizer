"""Plain-text benchmark. Bilge ile geliştirilmiştir — https://bilge.gov.tr/license"""
import json
from pathlib import Path

import numpy as np

from bench import probes
from orgu import FILE, REV, Orgu52, OrguBilge, load_base

Ek144 = OrguBilge  # Compatibility with the original experiment scripts.
FINAL = ("wiki2", "imst", "opus")


def savings(ref, alt, domains=FINAL, digits=3):
    rng = np.random.default_rng(42)
    estimates, samples = [], []
    for domain in domains:
        a, b = np.array(ref[domain]), np.array(alt[domain])
        estimates.append(100 * (1 - b.sum() / a.sum()))
        ix = rng.integers(len(a), size=(5000, len(a)))
        samples.append(100 * (1 - b[ix].sum(1) / a[ix].sum(1)))
    ci = np.quantile(np.mean(samples, axis=0), [.025, .975])
    return [round(float(x), digits) for x in [np.mean(estimates), *ci]]


def main(compact=False, expanded=False):
    base = load_base()
    tests = json.loads(Path("data/test.json").read_text())
    if expanded:
        tests["wiki3"] = json.loads((FILE.parent / "wiki3.json").read_text())
    pairs = probes()
    report = {"revision": REV, "probes": len(pairs)}
    if expanded:
        report["wiki3_records"] = len(tests["wiki3"])
        report["selection"] = "expanded"
    counts = {}
    models = [("Bilge", base), ("Min144", OrguBilge(base, False)),
                        ("Örgü-144K", OrguBilge(base)), ("Örgü-52K", Orgu52())]
    if compact:
        models.extend((f"Örgü-{k}K", OrguBilge(base, size=k*1000, expanded=expanded)) for k in (80, 64))
    for name, model in models:
        if model is base:
            def encode(s):
                return base.encode(s, add_special_tokens=False).ids
        else:
            encode = model.encode
        for s in ["", "👩🏽‍💻 İ I\u0307", "  Ankara'da\t\r\n", "<|im_start|><|pad|>"]:
            assert model.decode(encode(s)) == s
        hits = 0
        for word, root in pairs:
            ids = encode(word)
            hits += any(model.decode(ids[:i]) == root for i in range(1, len(ids)))
        row = report[name] = {"root_hits": hits, "errors": 0}
        counts[name] = {}
        for domain, docs in tests.items():
            seq = [encode(s) for s in docs]
            row["errors"] += sum(model.decode(ids) != s for ids, s in zip(seq, docs))
            nums = counts[name][domain] = list(map(len, seq))
            row[domain] = sum(nums)
            if name in ("Örgü-80K", "Örgü-64K"):
                larger = "Örgü-144K" if name == "Örgü-80K" else "Örgü-80K"
                assert all(x >= y for x, y in zip(nums, counts[larger][domain]))
            elif isinstance(model, OrguBilge):
                assert all(x <= y for x, y in zip(nums, counts["Bilge"][domain]))
                if name == "Örgü-144K":
                    assert nums == counts["Min144"][domain]
        row["total_final"] = sum(row[k] for k in FINAL)
    for ref in ("Bilge", "Örgü-52K"):
        report["Örgü-144K_savings_vs_" + ref] = savings(counts[ref], counts["Örgü-144K"])
    if compact:
        for name in ("Örgü-80K", "Örgü-64K"):
            report[name]["savings_vs_Bilge"] = savings(counts["Bilge"], counts[name])
            if expanded:
                report[name]["wiki3_savings_vs_Bilge"] = savings(counts["Bilge"], counts[name], ("wiki3",))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    main(args.compact or args.expanded, args.expanded)
