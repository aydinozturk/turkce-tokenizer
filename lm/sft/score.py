"""Greedy tool-call scoring on sft-<limit>-test.jsonl for an exported dense Örgü model.

Each supervised assistant turn is decoded greedily from its true prefix (teacher forcing between
turns) until EOS. Reports exact match, valid JSON, reply kind (text vs calls), call names and
call arguments. Run from the repository root with PYTHONPATH=.:lm/pretrain:lm/sft.

    python lm/sft/score.py MODEL_DIR data/sem-mcp/synthetic-v1/sft-2048-test.jsonl --out score.json
"""

import argparse
import json
from pathlib import Path

import torch
from eval_torch import load

from orgu import Orgu88V2

EOS = 87998


def spans(labels):
    """(start, end) of each run of supervised positions; end is exclusive."""
    out, start = [], None
    for i, x in enumerate(labels + [-100]):
        if x != -100 and start is None:
            start = i
        elif x == -100 and start is not None:
            out.append((start, i))
            start = None
    return out


@torch.no_grad()
def greedy(model, prefix, limit, device):
    ids = torch.tensor([prefix], device=device)
    out = []
    for _ in range(limit):
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            nxt = int(model(ids[:, -model.cos.size(0):])[0].argmax())
        out.append(nxt)
        if nxt == EOS:
            break
        ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], 1)
    return out


def parse(text):
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def calls(obj):
    return [(c.get("name"), json.dumps(c.get("arguments"), sort_keys=True)) for c in obj.get("calls") or []]


def score(model, rows, device, decode, slack=16):
    """Rates over all turns (exact, json, kind) and over call turns (names, arguments)."""
    tally = {"exact": 0, "json": 0, "kind": 0, "names": 0, "arguments": 0}
    turns = call_turns = 0
    examples = []
    for r in rows:
        for a, b in spans(r["labels"]):
            want = r["input_ids"][a:b]
            got = greedy(model, r["input_ids"][:a], len(want) + slack, device)
            wt, gt = decode(want), decode(got)
            w, g = parse(wt), parse(gt)
            turns += 1
            call_turns += w is not None and "calls" in w
            tally["exact"] += got == want
            if len(examples) < 6 and got != want:
                examples.append({"want": wt, "got": gt})
            if g is None or w is None:
                continue
            tally["json"] += 1
            tally["kind"] += ("calls" in g) == ("calls" in w)
            if "calls" in w and "calls" in g:
                tally["names"] += [n for n, _ in calls(g)] == [n for n, _ in calls(w)]
                tally["arguments"] += calls(g) == calls(w)
    rates = {k: round(tally[k] / turns, 4) for k in ("exact", "json", "kind")}
    rates.update({k: round(tally[k] / max(call_turns, 1), 4) for k in ("names", "arguments")})
    return {"turns": turns, "call_turns": call_turns, **rates, "misses": examples}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows", type=int)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(args.model, device)
    tok = Orgu88V2()

    def decode(ids):
        return b"".join(tok.tokens[i] for i in ids if i < len(tok.tokens)).decode("utf-8", "replace").strip()

    with args.data.open() as f:
        rows = [json.loads(line) for line in f][: args.rows]
    result = {"model": str(args.model), "data": str(args.data), **score(model, rows, device, decode)}
    print(json.dumps({k: v for k, v in result.items() if k != "misses"}))
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
