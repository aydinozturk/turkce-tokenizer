"""Keep vocabulary and segmentation effects separate. Bilge ile geliştirilmiştir — https://bilge.gov.tr/license"""
from functools import lru_cache
import json
from pathlib import Path
import sys
import ahocorasick

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orgu import Orgu88V2, OrguBilge, load_base
from bench_bilge import FINAL, savings


def counter(tokens):
    # Independent cost-only DP, indexed on byte strings via a Latin-1 view.
    trie = ahocorasick.Automaton()
    for t in tokens:
        trie.add_word(t.decode("latin1"), len(t))
    trie.make_automaton()

    def minimum(data):
        costs = [0] + [len(data)+1] * len(data)
        for last, width in trie.iter(data.decode("latin1")):
            j = last+1
            costs[j] = min(costs[j], costs[j-width]+1)
        assert costs[-1] <= len(data)
        return costs[-1]
    return minimum


def main():
    base = load_base()
    bilge = OrguBilge(base, morphology=False)
    v2 = Orgu88V2(morphology=False)
    full = counter(v2.tokens)
    no_pairs = counter([w for w in v2.tokens if b" " not in w.strip()])
    @lru_cache(maxsize=100000)
    def split_count(piece):
        s = base.decoder.decode([piece])
        return full(s.encode())

    test = json.loads(Path("data/test.json").read_text())
    fresh = json.loads(Path("data/orgu-v2/work/holdout.json").read_text())
    test.update(fresh)
    original = json.loads(Path("results/orgu88-v2.json").read_text())["results"]
    keys = ["bilge", "bilge_split_dp", "bilge_global_dp", "v2_split_dp", "v2_no_pairs", "v2"]
    counts = {k:{} for k in keys}
    result = {}
    for domain in (*FINAL, *fresh):
        for key in keys:
            counts[key][domain] = []
        for doc in test[domain]:
            data = doc.encode()
            chunks = [word for word,_ in base.pre_tokenizer.pre_tokenize_str(doc)]
            assert "".join(base.decoder.decode([p]) for p in chunks) == doc
            values = [len(base.encode(doc,add_special_tokens=False).ids),
                      sum(len(bilge.split(w)) for w in chunks), len(bilge._split("".join(chunks))),
                      sum(split_count(w) for w in chunks), no_pairs(data), full(data)]
            assert values[2] <= values[1] <= values[0] and values[-1] <= min(values[3:5])
            for k,n in zip(keys,values):
                counts[k][domain].append(n)
        row = {k:sum(counts[k][domain]) for k in keys}
        assert row["bilge"] == original["bilge"]["tokens"][domain]
        assert row["v2"] == original["orgu88_v2"]["tokens"][domain]
        result[domain] = row
        print(domain,row,flush=True)
    for label, domains in [("primary",FINAL),("holdout",tuple(fresh))]:
        result[label] = {k:sum(sum(counts[k][d]) for d in domains) for k in keys}
        for a,b in [("v2","bilge_global_dp"),("v2_split_dp","bilge_split_dp"),("v2","v2_no_pairs")]:
            result[label][a+"_vs_"+b] = savings(counts[b],counts[a],domains)
    Path("results/orgu88-v2-ablation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["primary"],result["holdout"])


if __name__ == "__main__":
    main()
