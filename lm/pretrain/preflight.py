"""Read-only loader audit for an existing BİLGEM, local pilot or web pack."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from profiles import BLOCKS_PER_STEP, N, T, training_steps
from shards import Blocks


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inspect(paths, documents, expected=None):
    results = {}
    for path in paths:
        size = path.stat().st_size
        require(size % 4 == 0, f"truncated {path}")
        ids = np.memmap(path, dtype="<i4", mode="r") if size else np.empty(0, "<i4")
        sha = digest(ids)
        if expected is not None:
            require(sha == expected[path.name], f"hash mismatch {path}")
        row = {"tokens": len(ids), "sha256": sha}
        if size:
            require(ids.min() >= 0 and ids.max() <= 87998, f"invalid ID {path}")
            if documents:
                marks = np.flatnonzero(ids >= 87997)
                require(
                    len(marks) >= 2
                    and len(marks) % 2 == 0
                    and marks[0] == 0
                    and marks[-1] == len(ids) - 1
                    and (ids[marks[::2]] == 87997).all()
                    and (ids[marks[1::2]] == 87998).all()
                    and (marks[2::2] == marks[1:-1:2] + 1).all()
                    and (marks[1::2] > marks[::2] + 1).all(),
                    f"broken document {path}",
                )
                row["docs"] = len(marks) // 2
        results[path.name] = row
    return results


def audit(paths, documents, validation=False, expected=None):
    files = inspect(paths, documents, expected)
    blocks = Blocks(paths, T)
    count = int(blocks.offsets[-1])
    require(count > T, "insufficient data")
    if validation:
        sample = np.random.default_rng(81).choice(len(blocks), 128, replace=False)
    else:
        sample = np.random.default_rng(73).permutation(len(blocks))[:BLOCKS_PER_STEP]
        require(len(sample) == BLOCKS_PER_STEP, "no complete training step")
    indices = set(sample.tolist()) | {0, len(blocks) - 1}
    for offset in blocks.offsets[1:-1]:
        indices.add(int((offset - 1) // T))
    for i in sorted(indices):
        if not 0 <= i < len(blocks):
            continue
        start = i * T
        end = start + T + 1
        parts = [
            a[max(0, start - lo) : end - lo]
            for lo, a in zip(blocks.offsets[:-1], blocks.parts, strict=True)
            if lo < end and lo + len(a) > start
        ]
        np.testing.assert_array_equal(blocks[np.array([i])][0], np.concatenate(parts))
    batch = blocks[sample]
    result = {
        "files": files,
        "tokens": count,
        "docs": sum(v.get("docs", 0) for v in files.values()) if documents else None,
        "batch": list(batch.shape),
        "sample_sha256": digest(batch),
        "indices_sha256": digest(sample.astype("<i8")),
    }
    if not validation:
        result["full_step_targets"] = training_steps(count) * N
    return result


def sources(train, val):
    # v2.prepare.files packs whole source files in REVISIONS order.
    counts = json.loads(
        (
            Path(__file__).resolve().parents[2] / "results/orgu88-v2-data.json"
        ).read_text()
    )
    index, totals = 0, {}
    for name in (
        "Wiki-Tr-Plus",
        "Synthetic-Math",
        "Synthetic-Stories",
        "Synthetic-Web",
    ):
        first = index
        docs = held = tokens = valid_tokens = 0
        while docs < counts[name]["train"] or held < counts[name]["holdout"]:
            require(index < 145, f"incomplete source {name}")
            a, b = train[f"{index:03d}.bin"], val[f"{index:03d}.val"]
            docs += a.get("docs", 0)
            held += b.get("docs", 0)
            tokens += a["tokens"]
            valid_tokens += b["tokens"]
            index += 1
        require((docs, held) == (counts[name]["train"], counts[name]["holdout"]), name)
        totals[name] = {
            "first": first,
            "last": index - 1,
            "tokens": tokens,
            "validation_tokens": valid_tokens,
        }
    require(index == 145, "unassigned shards")
    return totals


def check(root, mode):
    if mode == "bilge":
        meta = json.loads((root / "packed.json").read_text())
        require(
            (meta["bytes"], meta["tokens"]) == (68288357022, 9138586365), "wrong pack"
        )
        train = audit([root / f"{i:03d}.bin" for i in range(145)], True)
        val = audit([root / f"{i:03d}.val" for i in range(145)], True, True)
        require(train["tokens"] == meta["tokens"], "token count mismatch")
        require((train["docs"], val["docs"]) == (14314668, 35660), "document counts")
        return {
            "train": train,
            "validation": val,
            "sources": sources(train["files"], val["files"]),
        }
    if mode == "web":
        meta = json.loads((root / "manifest.json").read_text())
        paths = [root / (name + ".bin") for name in ("Cosmos", "Mogan", "FineWeb2-HQ")]
        train = audit(paths, True, expected=meta["outputs"])
        for path in paths:
            for key in ("tokens", "docs"):
                require(
                    train["files"][path.name][key] == meta["sources"][path.stem][key],
                    key,
                )
        return {"train": train}
    hashes = json.loads((root / "report.json").read_text())["outputs"]
    result = {}
    for name in ("control", "enriched"):
        result[name] = audit([root / (name + ".bin")], False, expected=hashes)
        require(result[name]["tokens"] == 2048001, name)
    paths = [root / name for name in hashes if name.endswith(".val")]
    require(len(paths) == 7, "missing validation sets")
    result["pilot_validation"] = inspect(paths, True, hashes)
    require(
        all(x["tokens"] >= 32769 for x in result["pilot_validation"].values()),
        "short val",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bilge", "pilot", "web"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.mode), indent=2))
