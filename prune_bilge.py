"""Bilge ile geliştirilmiştir — https://bilge.gov.tr/license"""
import csv
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from bench_bilge import FILE, load_base

DIR = FILE.parent


def training_texts(expanded=False):
    """Reproduce train.py without overwriting the existing models or test sets."""
    wiki = pq.read_table("data/wiki.parquet", columns=["text"])["text"].to_pylist()
    random.Random(42).shuffle(wiki)
    tests = json.loads(Path("data/test.json").read_text())
    excluded = {s[:100] for docs in tests.values() for s in docs}
    if expanded:
        holdout = list(dict.fromkeys(s[:1500].strip() for s in wiki[64000:69000]
                                    if len(s) > 300 and s.strip()[:100] not in excluded))
        (DIR / "wiki3.json").write_text(json.dumps(holdout, ensure_ascii=False))
        excluded.update(s[:100] for s in holdout)
    with open("data/news.csv") as f:
        news = [r["headline"] for r in csv.DictReader(f)]
    with open("data/train.conllu") as f:
        boun = [s[9:].strip() for s in f if s.startswith("# text = ")]
    web = pq.read_table("data/web.parquet", columns=["text"])["text"].to_pylist()
    articles = pq.read_table("data/articles.parquet", columns=["Icerik"])["Icerik"].to_pylist()
    extra = wiki[69000:149000] if expanded else []
    return dict.fromkeys(s.strip()[:3000] for s in wiki[1500:41500] + news + boun + web + articles + extra
                         if s and s.strip() and s.strip()[:100] not in excluded)


def collect(expanded=False):
    pre = load_base().pre_tokenizer
    texts = training_texts(expanded)
    print(len(texts), sum(map(len, texts)), flush=True)
    counts = Counter()
    for s in texts:
        counts.update(w for w, _ in pre.pre_tokenize_str(s))
    print(len(counts), counts.total(), flush=True)
    (DIR / ("expanded_counts.json" if expanded else "train_counts.json")).write_text(json.dumps(counts, ensure_ascii=False))


def prune(expanded=False):
    import subprocess
    base = load_base()
    counts = json.loads((DIR / ("expanded_counts.json" if expanded else "train_counts.json")).read_text())
    if not expanded:
        assert len(counts) == 1113738 and sum(counts.values()) == 36843005
    binary = DIR / "prune"
    subprocess.run(["c++", "-std=c++17", "-O3", "prune_bilge.cpp", "-o", binary], check=True)
    with (DIR / "input.txt").open("w") as f:
        print(base.get_vocab_size(), 256, file=f)
        for i in range(256, base.get_vocab_size()):
            t = base.id_to_token(i)
            print(int(len(t) == 1), t, file=f)
        for w, count in counts.items():
            print(count, w, file=f)
    with (DIR / "input.txt").open() as f:
        output = subprocess.check_output([binary], stdin=f, text=True)
    removed = [tuple(map(int, line.split())) for line in output.splitlines()]
    assert len(removed) == len(set(i for i, _ in removed)) == 80000
    tag = "_expanded" if expanded else ""
    (DIR / f"removed{tag}.json").write_text(json.dumps([i for i, _ in removed]))
    for size in (88000, 84000, 80000, 76000, 72000, 64000):
        cut = removed[:base.get_vocab_size()-size]
        ids = sorted(set(range(base.get_vocab_size())) - {i for i, _ in cut})
        assert len(ids) == size
        (DIR / f"ek{size}{tag}.json").write_text(json.dumps(ids))
        print(size, sum(cost for _, cost in cut), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    collect(args.expanded)
    prune(args.expanded)
