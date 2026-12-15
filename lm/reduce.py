import json
from pathlib import Path

for n in (8192, 16384):
    spec = json.load(open("models/bpe.json"))
    m = spec["model"]
    m["vocab"] = {s: i for s, i in m["vocab"].items() if i < n}
    m["merges"] = m["merges"][: n - 256]
    Path(f"models/{n}.json").write_text(json.dumps(spec, ensure_ascii=False))
