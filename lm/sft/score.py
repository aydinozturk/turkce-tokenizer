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
import torch.nn.functional as F
from eval_torch import load
import model as arch
from model import HEAD_DIM, norm, rotate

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


def cached(model, ids, cache):
    """Logits for the last of `ids` (1, t) given per-layer (k, v) for earlier positions.

    Mirrors Block.forward; used only with t == len(prefix) on an empty cache or t == 1.
    """
    p = cache[0][0].size(2) if cache else 0
    t = ids.size(1)
    x = model.emb(ids)
    if x.is_cuda:
        x = x.bfloat16()
    c, s = model.cos[p : p + t], model.sin[p : p + t]
    out = []
    for i, layer in enumerate(model.layers):
        q, k, v = (
            layer.qkv(norm(x, layer.attn_norm))
            .view(1, t, sum(layer.heads), HEAD_DIM)
            .transpose(1, 2)
            .split(layer.heads, dim=1)
        )
        q, k = rotate(q, c, s), rotate(k, c, s)
        if cache:
            k, v = torch.cat([cache[i][0], k], 2), torch.cat([cache[i][1], v], 2)
        out.append((k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=p == 0 and t > 1, enable_gqa=True)
        x = x + layer.proj(y.transpose(1, 2).reshape(1, t, -1))
        a, b = layer.up(norm(x, layer.ff_norm)).chunk(2, dim=-1)
        x = x + layer.down(arch.LigerSiLUMulFunction.apply(a, b) if x.is_cuda else F.silu(a) * b)
    return F.linear(norm(x, model.final)[:, -1], model.emb.weight), out


@torch.no_grad()
def greedy(model, prefix, limit, device):
    """Greedy continuation; KV-cached for real models that fit, full recompute otherwise."""
    if hasattr(model, "layers") and len(prefix) + limit <= model.cos.size(0):
        out, cache, ids = [], None, torch.tensor([prefix], device=device)
        for _ in range(limit):
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                logits, cache = cached(model, ids, cache)
            nxt = int(logits[0].argmax())
            out.append(nxt)
            if nxt == EOS:
                break
            ids = torch.tensor([[nxt]], device=device)
        return out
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
    unseen = [r for r in rows if r.get("unseen")]
    if unseen:
        # Dialogues calling tools withheld from training (prepare_general.py).
        result["unseen"] = score(model, unseen, device, decode)
    print(json.dumps({k: v for k, v in result.items() if k not in ("misses", "unseen")}))
    if unseen:
        print("unseen", json.dumps({k: v for k, v in result["unseen"].items() if k != "misses"}))
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
