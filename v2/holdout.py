"""Freeze equal-sized test samples from the excluded document partitions."""
import hashlib
import json
from count import WORK, REVISIONS, PARTS

result = {}
for i, source in enumerate(REVISIONS):
    texts = set()
    for part in range(PARTS[i]):
        with (WORK/f"{i}-{part}.held").open() as f:
            texts.update(json.loads(line) for line in f)
    assert len(texts) >= 1000
    # Independent of record order and of all tokenizers.
    result[source] = sorted(texts, key=lambda t: hashlib.sha256(t.encode()).digest())[:1000]
(WORK/"holdout.json").write_text(json.dumps(result, ensure_ascii=False))
