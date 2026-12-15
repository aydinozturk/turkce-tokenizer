"""Paired, domain-stratified analysis of matched raw-text training runs."""
import json
from pathlib import Path

import numpy as np
from matched import KEYS, SEEDS, STEPS, TAG


def report():
    groups = json.loads(Path("lm/cache/common.json").read_text())
    del groups["dev"]
    reference = {k: np.array([len(s.encode()) for s in docs]) for k, docs in groups.items()}
    out = {"seeds": SEEDS, "test_records": sum(map(len, groups.values())), "models": {}}
    rng = np.random.default_rng(712)
    draws = {d: rng.integers(len(b), size=(5000, len(b)), dtype=np.int32)
             for d, b in reference.items()}
    bootstrap = {}
    sha = set()
    for key in KEYS:
        runs = [Path("lm/runs") / f"{TAG}-{key}-{seed}" for seed in SEEDS]
        scores = []
        times = []
        for seed, run in zip(SEEDS, runs):
            cfg = json.loads((run / "config.json").read_text())
            meta = json.loads((run / "input.json").read_text())
            sha.add(meta["sha256"])
            assert cfg["seed"] == seed and cfg["steps"] == int((run / "step").read_text()) == STEPS
            assert cfg["targets"] == meta["targets"] and cfg["key"] == key
            scores.append(json.loads((run / "test.json").read_text()))
            times.append(json.loads((run / "log.jsonl").read_text().splitlines()[-1])["sec"])
        row = out["models"][key] = dict(input=meta, params=cfg["params"], seconds=times, domains={})
        samples, macro, totals = [], [], np.zeros(3)
        for domain, lengths in reference.items():
            a = np.array([score[domain] for score in scores])
            assert np.all(a[:, :, 0] == lengths) and np.all(a[:, :, 1] == a[0, :, 1])
            assert np.all(np.isfinite(a)) and np.all(a > 0)
            mean = a.mean(axis=0)
            totals += mean.sum(axis=0)
            bpb = a[:, :, 2].sum(axis=1) / lengths.sum()
            macro.append(bpb)
            ix = draws[domain]
            samples.append(mean[:, 2][ix].sum(1) / lengths[ix].sum(1))
            row["domains"][domain] = dict(records=len(lengths), tokens=int(mean[:, 1].sum()),
                                           bytes=int(lengths.sum()), bpb=float(bpb.mean()))
        macro = np.mean(macro, axis=0)
        bootstrap[key] = np.mean(samples, axis=0)
        n, tokens, bits = totals
        row.update(by_seed=macro.tolist(), bpb=float(macro.mean()), sd=float(macro.std(ddof=1)),
                   micro_bpb=float(bits/n), tokens=int(tokens), bytes=int(n), bits_per_token=float(bits/tokens))
    assert len(sha) == 1
    out["comparisons"] = {}
    for candidate, ref in [("ek88", "ek"), ("bilge", "ek"), ("ek88", "bilge")]:
        a, b = [out["models"][key] for key in (candidate, ref)]
        delta = 100 * (1 - bootstrap[candidate] / bootstrap[ref])
        out["comparisons"][candidate + "_vs_" + ref] = dict(
            token_saving_pct=100*(1-a["tokens"]/b["tokens"]),
            macro_bpb_saving_pct=100*(1-a["bpb"]/b["bpb"]),
            paired_ci95_pct=np.quantile(delta, [.025, .975]).tolist(),
            by_seed_pct=(100*(1-np.array(a["by_seed"])/b["by_seed"])).tolist())
    Path("lm/matched.json").write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    report()
