"""Plain-text comparison. Bilge ile geliştirilmiştir — https://bilge.gov.tr/license"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orgu import Orgu52, Orgu88, Orgu88V2, load_base, REV
from bench import probes
from bench_bilge import FINAL


def compare(ref, new, domains):
    rng = np.random.default_rng(42)
    estimates, samples = [], []
    for d in domains:
        x,y = np.array(ref[d]),np.array(new[d])
        estimates.append(100*(1-y.sum()/x.sum()))
        draws = []
        for _ in range(50):
            ix = rng.integers(len(x), size=(100,len(x)))
            draws.extend(100*(1-y[ix].sum(1)/x[ix].sum(1)))
        samples.append(draws)
    a,b = np.quantile(np.mean(samples, axis=0), [.025,.975])
    return [round(float(x),4) for x in (np.mean(estimates),a,b)]


def main():
    fresh = Path("data/orgu-v2/work/holdout.json")
    tests = json.loads(Path("data/test.json").read_text())
    holdout = json.loads(fresh.read_text())
    tests.update(holdout)
    wiki = Path("data/orgu-v2/wiki3.json")
    if wiki.exists():
        tests["wiki3"] = json.loads(wiki.read_text())
    pairs = probes()
    out = dict(bilge_revision=REV, records={d:len(v) for d,v in tests.items()},
               holdout_sha256=hashlib.sha256(fresh.read_bytes()).hexdigest(),
               model_sha256=hashlib.sha256(Path("models/orgu88-v2.json").read_bytes()).hexdigest(),
               root_probes=len(pairs), results={})
    counts = {}
    for key, factory in [("bilge",load_base),("orgu52",Orgu52),("orgu88",Orgu88),("orgu88_v2",Orgu88V2)]:
        model = factory()
        encode = (lambda s:model.encode(s,add_special_tokens=False).ids) if key=="bilge" else model.encode
        row = out["results"][key] = {"errors":0, "root_hits":0, "tokens":{}}
        for w,root in pairs:
            ids = encode(w)
            row["root_hits"] += any(model.decode(ids[:i])==root for i in range(1,len(ids)))
        counts[key] = {}
        for d, docs in tests.items():
            values = []
            for doc in docs:
                ids = encode(doc)
                row["errors"] += model.decode(ids)!=doc
                values.append(len(ids))
            counts[key][d] = values
            row["tokens"][d] = sum(values)
        assert row["errors"]==0
        row["primary_total"] = sum(row["tokens"][d] for d in FINAL)
        row["holdout_total"] = sum(row["tokens"][d] for d in holdout)
        print(key, row, flush=True)
    for key in ("bilge","orgu52","orgu88"):
        out["v2_vs_"+key] = {k:compare(counts[key], counts["orgu88_v2"], domains)
                             for k,domains in [("primary",FINAL), ("holdout",tuple(holdout))]}
        print(key, out["v2_vs_"+key])
    Path("results/orgu88-v2.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    main()
