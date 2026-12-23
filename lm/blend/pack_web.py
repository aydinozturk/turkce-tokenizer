"""Offline candidate pack. Only consumes pinned, already present public samples."""

import json
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from build import SEED, Dedup, Encoder, digest, domain, make_filter, quality, rows
from compare import GRAM, NAMES, PILOT, grams, read
from fetch import DATA, ROOT, SHA256, WEB, location, sha256, valid_existing

OUTPUT = DATA / "web-v1"


def heldout(enc):
    # Check complete validation files and each common text including dev.
    arrays = [grams(read(PILOT / (name + ".val"))) for name in NAMES]
    for texts in json.loads((ROOT / "lm/cache/common.json").read_text()).values():
        for text in texts:
            ids = enc.encode(text)
            if len(ids) >= GRAM:
                arrays.append(grams(ids))
    return np.unique(np.concatenate(arrays))


def shared(tokens, held):
    if len(tokens) < GRAM:
        return False
    keys = grams(tokens)
    pos = np.searchsorted(held, keys).clip(max=len(held) - 1)
    return bool((held[pos] == keys).any())


def write_documents(
    records, f, enc, scan, dedup, used, held, tail, stats, site_token_cap
):
    for row in records:
        stats["rows"] += 1
        site = domain(row.get("url"))
        text = unicodedata.normalize("NFC", (row["text"] or "").strip())
        reason = quality(text, row, site)
        if reason:
            stats[reason] += 1
            continue
        if int.from_bytes(digest(site.encode())[:8], "little") % 10 == 1:
            stats["held_site"] += 1
            continue
        data = text.encode()
        if scan.overlap(data, len(data)):
            stats["eval_prefix"] += 1
            continue
        ids = enc.encode(text)
        if used[site] + len(ids) + 2 > site_token_cap:
            stats["site_cap"] += 1
            continue
        if not stats["docs"] and ids.tolist() != enc.tok.encode(text):
            raise ValueError("Tokenizer mismatch")
        doc = np.empty(len(ids) + 2, dtype="<u4")
        doc[0], doc[-1], doc[1:-1] = enc.tok.bos, enc.tok.eos, ids
        stream = np.concatenate([tail, doc])
        if shared(stream, held):
            stats["eval_32gram"] += 1
            continue
        if dedup.duplicate(text):
            stats["duplicate"] += 1
            continue
        f.write(doc.tobytes())
        tail = stream[-(GRAM - 1) :].copy()
        used[site] += len(doc)
        stats.update(docs=1, tokens=len(doc), text_bytes=len(data))
    return tail


def pack():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    pilot = json.loads((PILOT / "report.json").read_text())
    for name in SHA256:
        if not valid_existing(name, location(name)):
            raise FileNotFoundError(location(name))
    for path, expected in pilot["inputs"].items():
        if path not in SHA256 and sha256(ROOT / path) != expected:
            raise ValueError(path)
    for name, expected in pilot["outputs"].items():
        if sha256(PILOT / name) != expected:
            raise ValueError(name)
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        tmp = Path(tmp)
        out = tmp / "pack"
        out.mkdir()
        enc, scan, dedup = Encoder(tmp), make_filter(tmp), Dedup()
        held = heldout(enc)
        used = Counter()
        tail = np.empty(0, dtype="<u4")
        report = {
            "pilot_manifest": sha256(PILOT / "report.json"),
            "seed": SEED,
            "held_32grams": len(held),
            "site_token_cap": 40000,
            "sources": {},
        }
        for name in WEB:
            stats = Counter()
            with (out / (name + ".bin")).open("wb") as f:
                tail = write_documents(
                    rows(name),
                    f,
                    enc,
                    scan,
                    dedup,
                    used,
                    held,
                    tail,
                    stats,
                    report["site_token_cap"],
                )
            if not stats["tokens"]:
                raise ValueError(name)
            report["sources"][name] = stats
            print(name, dict(stats), flush=True)
        report["sites"] = len(used)
        report["outputs"] = {p.name: sha256(p) for p in sorted(out.iterdir())}
        (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        out.rename(OUTPUT)


if __name__ == "__main__":
    pack()
