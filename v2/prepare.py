"""Deterministic filtering, global deduplication and document-level holdouts."""
import ctypes
import hashlib
import json
from multiprocessing import Pool
import os
from pathlib import Path
import subprocess

import numpy as np
import orjson

from download import ROOT, REVISIONS

WORK = ROOT/"work"
WORK.mkdir(parents=True, exist_ok=True)


def files():
    return [p for source in REVISIONS for p in sorted((ROOT/source).glob("*.json*"))]


def records(path):
    with path.open("rb") as f:
        for raw in f:
            yield orjson.loads(raw)["text"].strip().encode()


def initialize():
    global lib
    lib = ctypes.CDLL(str(WORK/"scan.so"))
    lib.init(os.fsencode(ROOT/"exclude.txt"))
    lib.overlap.argtypes = [ctypes.c_char_p, ctypes.c_int]


def scan(path):
    out = WORK/(path.name+"."+path.parent.name+".hash")
    stats = dict(total=0, short=0, overlap=0, invalid=0)
    with out.open("wb") as f:
        for b in records(path):
            stats["total"] += 1
            h = bytes(16)
            if len(b) < 100:
                stats["short"] += 1
            elif b"\x00" in b or b"\xef\xbf\xbd" in b:
                stats["invalid"] += 1
            elif lib.overlap(b, len(b)):
                stats["overlap"] += 1
            else:
                h = hashlib.blake2b(b, digest_size=16).digest()
            f.write(h)
    print(path, stats, flush=True)
    return out, stats


if __name__ == "__main__":
    paths = files()
    assert len(paths) == 145 and (ROOT/"exclude.txt").stat().st_size > 0
    subprocess.run(["g++","-O3","-shared","-fPIC","v2/scan.cpp","-o",WORK/"scan.so"], check=True)
    with Pool(14, initializer=initialize) as pool:
        rows = pool.map(scan, paths, chunksize=1)
    hashes = np.concatenate([np.fromfile(p, dtype="V16") for p, _ in rows])
    _, first = np.unique(hashes, return_index=True)
    keep = np.zeros(len(hashes), dtype=np.uint8)
    keep[first] = 1
    prefix = hashes.view("<u8")[::2]
    keep[(prefix % 400 == 0) & (keep == 1)] = 2
    keep[hashes == np.void(bytes(16))] = 0
    summary = {}
    start = 0
    for path, (out, stats) in zip(paths, rows):
        part = keep[start:start+stats["total"]]
        start += len(part)
        part.tofile(out.with_suffix(".mask"))
        stats["train"] = int((part == 1).sum())
        stats["holdout"] = int((part == 2).sum())
        stats["duplicate"] = 2*stats["total"] - sum(stats.values())
        d = summary.setdefault(path.parent.name, {})
        for k,v in stats.items():
            d[k] = d.get(k,0)+v
    print(summary)
    (WORK/"counts.json").write_text(json.dumps(summary, indent=2))
