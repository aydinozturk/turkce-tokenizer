"""Turkish instruction data -> Örgü SFT rows in the chat template (no tools).

Sources (downloaded by hand into RAW, Apache-2.0 as declared on their cards):
- CohereLabs/aya_dataset, Turkish rows (human-written); its test split stays test.
- merve/turkish_instructions (Alpaca-style: talimat, giriş, çıktı).

Rows are normalized, empty or very long pairs dropped, prompts deduplicated, and merve rows split by
a hash of the prompt (95% train, 2.5% validation, 2.5% test). Every row is one user turn and one
{"text"} answer, encoded with chat.encode(template 2, tools=[]) so the same server serves it.

    python lm/sft/prepare_instruct.py data/instruct/raw data/instruct/sft --limit 2048
"""

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from chat import encode
from prepare import Encoder, dump

SYSTEM = "Sen yardımsever bir Türkçe asistansın."


def norm(text):
    return unicodedata.normalize("NFC", (text or "").replace("\r\n", "\n")).strip()


def key(text):
    return " ".join(re.sub(r"\W+", " ", text.casefold()).split())


def hashed(text):
    return int(hashlib.sha256(key(text).encode()).hexdigest()[:8], 16)


def bucket(text):
    h = hashed(text) % 1000
    return "train" if h < 950 else "validation" if h < 975 else "test"


def sources(raw):
    for name in ("train", "test"):
        for r in pq.read_table(raw / f"aya/{name}.parquet").to_pylist():
            if r["language"] == "Turkish":
                yield "aya", "test" if name == "test" else None, r["inputs"], r["targets"]
    with (raw / "merve/instructions.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r = {k.strip(): v for k, v in r.items()}
            prompt = norm(r.get("talimat"))
            extra = norm(r.get("giriş"))
            yield "merve", None, prompt + ("\n\n" + extra if extra else ""), r.get("çıktı")


class Tok:
    """chat.encode needs bos, eos and encode(); the compiled encoder is much faster."""

    def __init__(self, enc):
        self.bos, self.eos, self.enc = enc.tok.bos, enc.tok.eos, enc

    def encode(self, text):
        return self.enc.encode(text).tolist()


def run(raw, dest, limit, merve_keep=1.0):
    os.umask(0o077)
    dest.mkdir(parents=True, exist_ok=False)
    stats, seen = Counter(), set()
    with tempfile.TemporaryDirectory() as tmp:
        tok = Tok(Encoder(tmp))
        files = {s: (dest / f"sft-{limit}-{s}.jsonl").open("x") for s in ("train", "validation", "test")}
        for source, split, prompt, answer in sources(raw):
            prompt, answer = norm(prompt), norm(answer)
            stats[source + "_rows"] += 1
            if len(prompt) < 3 or len(answer) < 2 or len(prompt) + len(answer) > 6000:
                stats["dropped_size"] += 1
                continue
            k = key(prompt)
            if k in seen:
                stats["dropped_duplicate"] += 1
                continue
            seen.add(k)
            split = split or ("train" if source == "aya" else bucket(prompt))
            # Keep a hashed share of translated training rows; validation and test stay whole.
            if source == "merve" and split == "train" and (hashed(prompt) // 1000) % 1000 >= merve_keep * 1000:
                stats["dropped_merve_share"] += 1
                continue
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer}]
            ids, labels = encode(messages, [], tok, 2)
            if len(ids) > limit:
                stats["dropped_long"] += 1
                continue
            stats[f"{split}_{source}"] += 1
            stats[f"{split}_tokens"] += len(ids)
            stats[f"{split}_labels"] += sum(x != -100 for x in labels)
            print(dump({"input_ids": ids, "labels": labels, "source": source}), file=files[split])
        for f in files.values():
            f.close()
    (dest / "report.json").write_text(json.dumps({"limit": limit, "system": SYSTEM, "merve_keep": merve_keep, **stats}, indent=2) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--limit", type=int, default=2048)
    ap.add_argument("--merve-keep", type=float, default=1.0, help="Share of merve training rows to keep")
    args = ap.parse_args()
    run(args.raw, args.dest, args.limit, args.merve_keep)
