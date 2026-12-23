import csv
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

random.seed(42)
wiki = pq.read_table("data/wiki.parquet", columns=["text"])["text"].to_pylist()
random.shuffle(wiki)


def boun(split):
    return [
        x[9:].strip()
        for x in open("data/" + split + ".conllu")
        if x.startswith("# text = ")
    ]


tests = dict(
    wiki=[x[:1500] for x in wiki[:1500] if len(x) > 300],
    boun=boun("test"),
    cnn=pq.read_table("data/cnn.parquet")["Icerik"].to_pylist(),
)
tests.update(
    wiki2=[x[:1500] for x in wiki[61500:63500] if len(x) > 300],
    imst=boun("imst"),
    opus=[
        r["tr"] for r in pq.read_table("data/opus.parquet")["translation"].to_pylist()
    ],
)
web = pq.read_table("data/web.parquet")["text"].to_pylist()
articles = pq.read_table("data/articles.parquet")["Icerik"].to_pylist()
tests = {
    k: list(dict.fromkeys(x.strip() for x in v if x and x.strip()))
    for k, v in tests.items()
}
excluded = set(x for v in tests.values() for x in v)
news = [r["headline"] for r in csv.DictReader(open("data/news.csv"))]
prefixes = {x[:100] for x in excluded}
train = list(
    dict.fromkeys(
        x.strip()[:3000]
        for x in wiki[1500:41500] + news + boun("train") + web + articles
        if x and x.strip() and x.strip()[:100] not in prefixes
    )
)
import ahocorasick

random.Random(371).shuffle(train)
# Keep validation and final records separate. Test snippets are at most 384 characters.
dev = {"dev": [x for x in wiki[63500:64000] if len(x) > 300]}
test = {k: tests[k] for k in ("wiki2", "imst", "opus", "boun", "cnn")}
seen = set()
groups = {}
matcher = ahocorasick.Automaton()
for k, docs in {**dev, **test}.items():
    groups[k] = []
    for s in docs:
        s = s[:384].strip()
        if len(s) < 24 or s in seen:
            continue
        seen.add(s)
        matcher.add_word(s, s)
        groups[k].append(s)
matcher.make_automaton()
overlap = {s for doc in train for _, s in matcher.iter(doc)}
for k, docs in groups.items():
    groups[k] = [x for x in docs if x not in overlap]
print(len(train), len(overlap), {k: len(v) for k, v in groups.items()})
Path("lm/cache/eval.json").write_text(json.dumps(groups, ensure_ascii=False))

from codec import Codec
def prepare():
    groups = json.load(open("lm/cache/eval.json"))
    for name in ("ek", "min", "bpe", "bonur", "trend"):
        t = Codec(name)
        for k, docs in groups.items():

            def valid(s):
                ids = t.enc(s)
                return 0 < len(ids) <= 256 and t.dec(ids) == s

            groups[k] = list(filter(valid, docs))
        print(name, {k: len(v) for k, v in groups.items()})
    Path("lm/cache/common.json").write_text(json.dumps(groups, ensure_ascii=False))



prepare()
import hashlib
print(hashlib.sha256(Path("lm/cache/common.json").read_bytes()).hexdigest())
