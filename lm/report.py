"""Per-domain paired bootstrap. Positive savings mean fewer bits per input byte."""

import csv
import json
from pathlib import Path

import numpy as np


def sample(run):
    regular = json.load(open(run / "test.json"))
    hybrid = json.load(open(run / "mem-test.json"))
    return {
        k: np.column_stack([np.array(v), np.array(hybrid[k])[:, 2]])
        for k, v in regular.items()
    }


def report(runs, output):
    rng = np.random.default_rng(712)
    groups = {r.name: sample(r) for r in runs}
    baseline = next(iter(groups.values()))
    draws = {
        k: rng.integers(len(d), size=(3000, len(d)), dtype=np.int32)
        for k, d in baseline.items()
    }
    values = {}
    for name, data in groups.items():
        assert list(data) == list(baseline)
        raw = []
        for domain, rows in data.items():
            assert np.array_equal(rows[:, 0], baseline[domain][:, 0])
            assert (rows > 0).all() and np.isfinite(rows).all()
            s = np.vstack([rows.sum(0), rows[draws[domain]].sum(1)])
            raw.append(s[:, 2:] / s[:, 0, None])
        raw = np.stack(raw)
        for i in range(2):
            values[name + (" + bellek" if i else "")] = raw[:, :, i]
    order = sorted(values, key=lambda n: values[n][:, 0].mean())
    with open(output + ".csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["model", *baseline.keys(), "macro"])
        for name in order:
            a = values[name][:, 0]
            writer.writerow([name, *np.r_[a, a.mean()].round(6)])
    with open(output + "-paired.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["candidate", "reference", "percent", "low95", "high95"])
        for name, a in values.items():
            for ref, b in values.items():
                delta = (1 - a.mean(0) / b.mean(0)) * 100
                w.writerow(
                    [
                        name,
                        ref,
                        *np.r_[delta[0], np.quantile(delta[1:], [0.025, 0.975])].round(
                            4
                        ),
                    ]
                )


if __name__ == "__main__":
    for tag in ["pilot", "corpus", "repeat"]:
        runs = sorted(r.parent for r in Path("lm/runs").glob(tag + "-*/mem-test.json"))
        if runs:
            report(runs, "lm/" + tag)
