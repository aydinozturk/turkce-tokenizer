"""Bounded-memory web extensions in deterministic Parquet order. Resumable per shard."""

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from build import Dedup, Encoder, make_filter
from fetch import DATA, ROOT, WEB, sha256
from pack_web import PILOT, heldout, write_documents
from public_sources import LOCK, catalog, fetch, local, verified

EXTRA = DATA / "web-extra-v1"


def records(path, name):
    cols = ["text", "url"]
    if name == "FineWeb2-HQ":
        cols.extend(["language_score", "quality_score"])
    if name == "Mogan":
        cols.append("lang_score")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=cols):
        yield from batch.to_pylist()


def extend(first, only=None, download=False, stream=False):
    os.umask(0o077)
    src = catalog()
    pilot = json.loads((PILOT / "report.json").read_text())
    for p, h in pilot["inputs"].items():
        if "/" in p and sha256(ROOT / p) != h:
            raise ValueError(p)
    for p, h in pilot["outputs"].items():
        if sha256(PILOT / p) != h:
            raise ValueError(p)
    EXTRA.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=EXTRA) as tmp:
        tmp = Path(tmp)
        enc, scan = Encoder(tmp), make_filter(tmp)
        held = heldout(enc)
        for i in range(1, first):
            for name in WEB:
                if only not in (None, name) or i >= len(src[name]["files"]):
                    continue
                meta = src[name]["files"][i]
                path = local(name, i)
                dest = EXTRA / f"{name}-{i:05d}"
                spec = {
                    "source": name,
                    "index": i,
                    "input": meta,
                    "lock": sha256(LOCK),
                    "pilot": sha256(PILOT / "report.json"),
                    "recipe": "natural-v1",
                    "site_cap_per_shard": 40000,
                }
                if dest.exists():
                    old = json.loads((dest / "manifest.json").read_text())
                    if (
                        old["spec"] != spec
                        or sha256(dest / "train.bin") != old["sha256"]
                    ):
                        raise ValueError(dest)
                    continue
                if (download or stream) and not path.exists():
                    if stream:
                        path = tmp / "current.parquet"
                    fetch((name, i, meta), dest=path)
                if not verified(path, meta):
                    raise ValueError(f"Missing or invalid shard {path}")
                work = tmp / dest.name
                work.mkdir()
                stats = Counter()
                with (work / "train.bin").open("xb") as f:
                    write_documents(
                        records(path, name),
                        f,
                        enc,
                        scan,
                        Dedup(),
                        Counter(),
                        held,
                        np.empty(0, dtype="<u4"),
                        stats,
                        40000,
                    )
                if (
                    not stats["tokens"]
                    or stats["rows"] != pq.ParquetFile(path).metadata.num_rows
                ):
                    raise ValueError(name)
                report = {
                    "spec": spec,
                    "stats": stats,
                    "sha256": sha256(work / "train.bin"),
                }
                (work / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
                work.rename(dest)
                if path.parent == tmp:
                    path.unlink()
                print(name, i, dict(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--only", choices=list(WEB))
    p.add_argument("--download", action="store_true")
    p.add_argument(
        "--stream",
        action="store_true",
        help="Download missing public inputs into a one-shard scratch area",
    )
    args = p.parse_args()
    extend(args.first, args.only, args.download, args.stream)
