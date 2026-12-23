"""SFT rows that teach using whatever tools are offered, from prepare.py's clean-*.jsonl.

For each dialogue (deterministic per record):
- the catalog is template v2: short description, parameter types, "?" for optional;
- a subset of the offered tools is kept: every tool the dialogue calls plus random distractors,
  8-24 in all, in random order, so the model must read the list instead of recalling it;
- in training, 30% of dialogues rename tool namespaces consistently (catalog and calls), so names
  alone cannot carry the answer;
- HELD_OUT tools (mid-frequency, chosen by rank) never appear in training or validation targets:
  dialogues that call them are dropped there and kept in test, flagged "unseen", to measure use of
  tools the model has never been trained on.

    python lm/sft/prepare_general.py data/sem-mcp/final-16384 data/sem-mcp/general-16384 --limit 16384

Output stays private like its source. held_out.json names the withheld tools.
"""

import argparse
import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from prepare import SPLITS, Encoder, dump, prefix

NAMESPACES = ["depo", "kayit", "sistem", "veri", "isletme", "servis", "app", "api", "crm", "ofis", "panel", "hub"]
RANKS = range(20, 60, 5)  # 8 tools, neither the most common nor the rarest


def called(record):
    return [json.loads(m["content"])["name"] for m in record["messages"] if m["role"] == "tool_call"]


def held_out(path):
    counts = Counter(n for line in path.open() for n in called(json.loads(line)))
    ranked = [n for n, _ in counts.most_common()]
    return sorted(ranked[r] for r in RANKS if r < len(ranked))


def rename(record, tools, rng):
    spaces = sorted({f["function"]["name"].rpartition(".")[0] for f in tools} - {""})
    new = {s: rng.choice([n for n in NAMESPACES if n != s]) for s in spaces}
    if len(set(new.values())) < len(new):  # two namespaces must not merge
        return record, tools

    def name(n):
        space, dot, rest = n.rpartition(".")
        return new.get(space, space) + dot + rest if dot else n

    tools = [{**t, "function": {**t["function"], "name": name(t["function"]["name"])}} for t in tools]
    msgs = []
    for m in record["messages"]:
        if m["role"] == "tool_call":
            call = json.loads(m["content"])
            m = {**m, "content": dump({**call, "name": name(call["name"])})}
        msgs.append(m)
    return {**record, "messages": msgs}, tools


def transform(record, split, rng):
    tools = json.loads(record["tools"])
    used = set(called(record))
    if len(tools) > 8:
        size = rng.randint(8, 24)
        others = [t for t in tools if t["function"]["name"] not in used]
        keep = [t for t in tools if t["function"]["name"] in used]
        tools = keep + rng.sample(others, max(0, min(len(others), size - len(keep))))
    tools = rng.sample(tools, len(tools))
    if split == "train" and rng.random() < 0.3:
        record, tools = rename(record, tools, rng)
    return {**record, "tools": dump(tools)}


def run(source, dest, limit):
    os.umask(0o077)
    dest.mkdir(parents=True, exist_ok=False)
    hidden = held_out(source / "clean-train.jsonl")
    (dest / "held_out.json").write_text(json.dumps(hidden, ensure_ascii=False, indent=1) + "\n")
    report = {"limit": limit, "template": 2, "held_out_tools": len(hidden), "splits": {}}
    with tempfile.TemporaryDirectory() as tmp:
        enc = Encoder(tmp)
        for split in SPLITS:
            stats, seen = Counter(), set()
            with (dest / f"sft-{limit}-{split}.jsonl").open("x") as out:
                for line_no, line in enumerate((source / f"clean-{split}.jsonl").open(), 1):
                    record = json.loads(line)
                    unseen = bool(set(called(record)) & set(hidden))
                    if unseen and split != "test":
                        stats["dropped_held_out"] += 1
                        continue
                    rng = random.Random(hashlib.sha256(line.encode()).digest())
                    row = prefix(transform(record, split, rng), enc, limit, stats, version=2)
                    if not row:
                        continue
                    key = hashlib.sha256(np.asarray(row["input_ids"], dtype="<i4").tobytes()).digest()
                    if key in seen:
                        stats["duplicate_prefix"] += 1
                        continue
                    seen.add(key)
                    stats["examples"] += 1
                    stats["unseen"] += unseen
                    stats["tokens"] += len(row["input_ids"])
                    stats["labels"] += len(row["labels"]) - row["labels"].count(-100)
                    print(dump({**row, "clean_line": line_no, "unseen": unseen}), file=out)
            report["splits"][split] = stats
            print(split, dict(stats), flush=True)
    (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--limit", type=int, default=16384)
    args = ap.parse_args()
    run(args.source, args.dest, args.limit)
