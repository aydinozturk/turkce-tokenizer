"""Break tool-call argument mistakes into kinds, reporting aggregate counts only.

    python lm/sft/arg_errors.py MODEL_DIR TEST.jsonl --rows 60 --out errors.json

For each supervised call turn the model generates greedily (KV cache, as score.py). Every expected
argument is classed by where its value can be found in the prompt (user message, earlier tool
result, tool catalog, nowhere = inferred; nested and small ints apart) and by the outcome:
right, missing, or wrong value. Extra keys and wrong tool names are counted too. No values or tool
names are written, so the output is safe to commit for private data.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from orgu import Orgu88V2
from score import greedy, load, parse, spans


def source(v, users, tools, header):
    if isinstance(v, (dict, list)):
        return "nested"
    if isinstance(v, bool) or v is None:
        return "bool/null"
    s = str(v)
    if isinstance(v, int) and len(s) <= 2:
        return "small int"
    if s.lower() in users.lower():
        return "user message"
    if s in tools:
        return "tool result"
    if s in header:
        return "tool catalog"
    return "inferred"


def classify(prompt_text, want, got, tally):
    lines = prompt_text.split("\n")
    header = lines[0]
    users = "\n".join(l for l in lines if l.startswith('{"user"'))
    tools = "\n".join(l for l in lines if l.startswith('{"tool_response"'))
    wc, gc = want.get("calls") or [], (got or {}).get("calls") or []
    tally["call_turns"] += 1
    if got is None:
        tally["unparsed"] += 1
        return
    if not gc:
        tally["answered_text_instead"] += 1
        return
    if [c.get("name") for c in gc] != [c.get("name") for c in wc]:
        tally["wrong_name_or_count"] += 1
    for w, g in zip(wc, gc):
        if w.get("name") != g.get("name"):
            continue
        wa, ga = w.get("arguments") or {}, g.get("arguments") or {}
        tally["extra_keys"] += len(ga.keys() - wa.keys())
        for k, v in wa.items():
            where = source(v, users, tools, header)
            outcome = "missing" if k not in ga else "right" if ga[k] == v else "wrong"
            tally[f"{where}|{outcome}"] += 1
            if outcome == "wrong" and where == "tool result" and str(ga[k]) in tools:
                tally["tool result|wrong but copied another value from results"] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("--rows", type=int, default=60)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(args.model, device)
    tok = Orgu88V2()

    def decode(ids, sep=b""):
        # sep stands in for special tokens: prompts need "\n" so a tool result after EOS starts a line.
        return b"".join(tok.tokens[i] if i < len(tok.tokens) else sep for i in ids).decode("utf-8", "replace").strip()

    tally = Counter()
    with args.data.open() as f:
        rows = [json.loads(line) for line in f][: args.rows]
    for r in rows:
        for a, b in spans(r["labels"]):
            want = parse(decode(r["input_ids"][a:b]))
            if not want or "calls" not in want:
                continue
            got = parse(decode(greedy(model, r["input_ids"][:a], b - a + 16, device)))
            classify(decode(r["input_ids"][:a], b"\n"), want, got, tally)
    json.dump(dict(sorted(tally.items())), args.out.open("w"), indent=1)
    print(json.dumps(dict(sorted(tally.items()))))


if __name__ == "__main__":
    main()
