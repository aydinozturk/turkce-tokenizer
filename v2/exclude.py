"""Create 32-byte rolling fingerprints locally. Never transfer the test text."""
import json
import random
import pyarrow.parquet as pq
from pathlib import Path

def fingerprint(b):
    h = 0
    for n in b:
        h = (h*257+n) % (1 << 64)
    return h

if __name__ == "__main__":
    samples = json.loads(Path("data/test.json").read_text())
    # Rebuild the same extra Wikipedia holdout without the previous tokenizer.
    wiki = pq.read_table("data/wiki.parquet", columns=["text"])["text"].to_pylist()
    random.Random(42).shuffle(wiki)
    excluded = {s[:100] for docs in samples.values() for s in docs}
    samples["wiki3"] = list(dict.fromkeys(
        s[:1500].strip() for s in wiki[64000:69000]
        if len(s)>300 and s.strip()[:100] not in excluded))
    keys = set()
    for texts in samples.values():
        for text in texts:
            b = text.strip().encode()
            if len(b) >= 32:
                keys.add(fingerprint(b[:32]))
    root = Path("data/orgu-v2")
    root.mkdir(parents=True, exist_ok=True)
    (root/"wiki3.json").write_text(json.dumps(samples["wiki3"],ensure_ascii=False))
    (root/"exclude.txt").write_text("".join(f"{k}\n" for k in sorted(keys)))
