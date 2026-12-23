"""Portable, content-pinned block index for a dense run. Never opens private SFT files."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from profiles import N, ROPE_THETA, T, YARN
from shards import Blocks

TOKENIZER = "5f0fee6447d16ba9379afa3c416711742dab283376595cb4f7798a4f69eb4c14"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def runtime_digest():
    here = Path(__file__).resolve().parent
    names = (
        "mix.py",
        "profiles.py",
        "model.py",
        "shards.py",
        "train.py",
        "check_resume.py",
        "export.py",
        "check.py",
        "warm.py",
    )
    return hashlib.sha256(
        "".join(checksum(here / x) for x in names).encode()
    ).hexdigest()


def verify_smoke(r, pin, torch_version, cuda_version, hardware):
    require(
        r["device"] == "cuda"
        and r["parameters"] == 1082083328
        and r["step"] == 10
        and r["mix_sha256"] == pin
        and r["runtime_sha256"] == runtime_digest()
        and r["hardware"] == hardware
        and ("H100" in hardware or "A100" in hardware)
        and r["torch"] == torch_version
        and cuda_version
        and r["cuda"] == cuda_version
        and r.get("context", [2048, 10000.0, None]) == [T, ROPE_THETA, YARN],
        "Smoke result does not match this run",
    )
    for key in (
        "resumed_loss",
        "validation_loss",
        "grad",
        "tokens_per_second",
        "read_s",
        "write_s",
        "peak_cuda_bytes",
    ):
        require(
            isinstance(r[key], (float, int)) and math.isfinite(r[key]) and r[key] > 0,
            key,
        )
    require(
        r["checkpoint_bytes"] >= 12 * r["parameters"] and len(r["sha256"]) == 64,
        "checkpoint result",
    )


def dataset_path(root, key):
    prefix, rel = key.split("/", 1)
    require(
        prefix in root and ".." not in Path(rel).parts and not Path(rel).is_absolute(),
        "path",
    )
    path = root[prefix] / rel
    require(
        path.resolve().is_relative_to(root[prefix].resolve()), "outside public pack"
    )
    return path


class Indexed:
    def __init__(self, paths, index):
        self.parts = [
            np.memmap(p, dtype="<i4", mode="r")
            if p.stat().st_size
            else np.empty(0, "<i4")
            for p in paths
        ]
        self.index = index
        require(
            index.ndim == 2 and index.shape[1] == 2 and len(index) > 0, "index shape"
        )
        lengths = np.array([len(p) for p in self.parts])
        require(
            index.dtype == np.dtype("<u4") and index[:, 0].max() < len(paths),
            "invalid file id",
        )
        require(
            np.all((index[:, 1].astype(np.int64) + 1) * T < lengths[index[:, 0]]),
            "invalid offset",
        )

    def __len__(self):
        return len(self.index)

    def __getitem__(self, ids):
        out = np.empty((len(ids), T + 1), dtype=np.int32)
        for row, (file, block) in zip(out, self.index[ids], strict=True):
            start = int(block) * T
            row[:] = self.parts[file][start : start + T + 1]
        return out


def load_mix(folder, roots, pin, *, preview=False):
    path = folder / "mix.json"
    require(checksum(path) == pin, "manifest SHA-256")
    meta = json.loads(path.read_text())
    require(
        meta["format"] == 1 and meta["tokenizer"] == TOKENIZER and meta["context"] == T,
        "mix format",
    )
    require(meta["mode"] == "bilge-web" or preview, "web preview cannot train")
    idx = folder / "blocks.u32"
    require(checksum(idx) == meta["index_sha256"], "index SHA-256")
    index = np.memmap(idx, dtype="<u4", mode="r").reshape(-1, 2)

    def checked(entries):
        paths = []
        for entry in entries:
            p = dataset_path(roots, entry["path"])
            require(
                p.stat().st_size == entry["tokens"] * 4
                and checksum(p) == entry["sha256"],
                "shard changed: " + p.name,
            )
            paths.append(p)
            if len(entries) >= 145 and len(paths) % 12 == 0:
                print(
                    "verified",
                    len(paths),
                    "/",
                    len(entries),
                    flush=True,
                    file=sys.stderr,
                )
        return paths

    blocks = Indexed(checked(meta["train"]), index)
    require(
        meta["targets"] == len(blocks) * T and meta["targets"] % N == 0, "target count"
    )
    val = None
    if meta["mode"] == "bilge-web":
        require(
            len(meta["validation"]) == 145 and len(meta["train"]) >= 148,
            "incomplete mix",
        )
        val = Blocks(checked(meta["validation"]), T)
        ids = np.random.default_rng(81).choice(len(val), 128, replace=False)
        require(
            hashlib.sha256(val[ids]).hexdigest() == meta["validation_sha256"],
            "holdout changed",
        )
    return blocks, val
