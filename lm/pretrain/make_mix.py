"""Freeze eligible 2048-target windows. No network access. Preview cannot start training."""

import argparse
import ctypes as C
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from mix import TOKENIZER, checksum, load_mix, require
from preflight import check, inspect
from profiles import BLOCKS_PER_STEP, T
from tr_pairs import pairs

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "blend"))
from build import Encoder
from compare import PILOT, read
from extend_web import EXTRA
from fetch import ROOT, WEB
from pack_web import OUTPUT, heldout
from public_sources import LOCK, catalog


class Guard:
    def __init__(self, tmp):
        so = tmp / "guard.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-O3",
                HERE / "guard.cpp",
                "-o",
                so,
            ],
            check=True,
        )
        self.lib = C.CDLL(str(so))
        for name in ("hashes", "validation", "phrase", "scan"):
            fn = getattr(self.lib, name)
            fn.argtypes = [C.c_void_p, C.c_size_t]
            fn.restype = None
        self.lib.scan.argtypes += [C.c_void_p, C.c_void_p]
        self.lib.scan.restype = C.c_int

        self.lib.matches.argtypes = [C.c_void_p, C.c_size_t]
        self.lib.matches.restype = C.c_uint64

    def matches(self, batch):
        require(batch.ndim == 2 and batch.shape[1] == T + 1, "invalid batch")
        batch = np.ascontiguousarray(batch, dtype="<u4")
        return self.lib.matches(batch.ctypes.data, len(batch))

    def add(self, values, name="validation"):
        a = np.ascontiguousarray(values, dtype="<u8" if name == "hashes" else "<u4")
        getattr(self.lib, name)(a.ctypes.data, len(a))

    def scan(self, values):
        a = np.ascontiguousarray(values, dtype="<u4")
        require(a.ndim == 1, "invalid token array")
        bad = np.zeros(1 + len(a) // T, dtype=np.uint8)
        counts = np.zeros(4, dtype=np.uint64)
        require(
            not self.lib.scan(
                a.ctypes.data, len(a), bad.ctypes.data, counts.ctypes.data
            ),
            "invalid BOS/EOS or token",
        )
        bad = bad[: max(0, (len(a) - 1) // T)]
        info = dict(
            zip(
                ("docs", "duplicate_docs", "held_windows", "phrases"),
                map(int, counts),
                strict=True,
            )
        )
        info["dropped_blocks"] = int(np.count_nonzero(bad))
        return np.flatnonzero(bad == 0), info


def fixed(tmp, guard):
    require(
        checksum(PILOT / "report.json")
        == "19e8b7f74ca94a73616eda86a162f97061c9e573f66a3e9eaeb8a44590612869",
        "pilot digest",
    )
    require(
        checksum(OUTPUT / "manifest.json")
        == "c51271029203c603b2f5fac4745e77732c27de8e015bdc6b17bd56a4ba56d873",
        "v1 digest",
    )
    pilot = json.loads((PILOT / "report.json").read_text())
    for p, h in pilot["inputs"].items():
        if "/" in p:
            require(checksum(ROOT / p) == h, p)
    for p, h in pilot["outputs"].items():
        if p.endswith(".val"):
            require(checksum(PILOT / p) == h, p)
    enc = Encoder(tmp)
    guard.add(heldout(enc), "hashes")
    for texts in json.loads(
        (ROOT / "data/orgu-v2/work/holdout.json").read_text()
    ).values():
        for text in texts:
            guard.add(enc.encode(text))
    for _, p, q, a, b in pairs():
        for prompt in (p, q):
            for end in (a, b):
                guard.add(enc.encode(prompt + end), "phrase")
    return checksum(PILOT / "report.json")


def web_files(counts):
    src = catalog()
    v1 = check(OUTPUT, "web")["train"]["files"]
    for name, n in zip(WEB, counts, strict=True):
        require(1 <= n <= len(src[name]["files"]), name)
        for i in range(n):
            if i == 0:
                path = OUTPUT / (name + ".bin")
                info = v1[path.name]
                key = "web/" + path.name
            else:
                folder = EXTRA / f"{name}-{i:05d}"
                rec = json.loads((folder / "manifest.json").read_text())
                path = folder / "train.bin"
                spec = rec["spec"]
                require(
                    spec
                    == {
                        "source": name,
                        "index": i,
                        "input": src[name]["files"][i],
                        "lock": checksum(LOCK),
                        "pilot": checksum(PILOT / "report.json"),
                        "recipe": "natural-v1",
                        "site_cap_per_shard": 40000,
                    },
                    name,
                )
                info = inspect([path], True, {path.name: rec["sha256"]})[path.name]
                require(
                    all(info[k] == rec["stats"][k] for k in ("tokens", "docs")), name
                )
                key = "extra/" + folder.name + "/train.bin"
            yield name, path, key, info


def web_quotas(available, goal):
    """Balance sources up to availability. No sampling with replacement."""
    require(sum(available.values()) >= goal, "insufficient unique natural web targets")
    order = sorted(available, key=available.get)
    quotas = {}
    for i, name in enumerate(order):
        take = min(available[name], goal // (len(order) - i))
        quotas[name] = take
        goal -= take
    require(goal == 0, "web quota")
    return quotas


def select(groups, target):
    if target:
        available = {k: sum(map(len, v)) for k, v in groups.items() if k != "bilge"}
        quotas = web_quotas(available, 8_000_000_000 // T)
        quotas["bilge"] = 9_000_000_000 // T
    chosen = []
    totals = {}
    for name, rows in groups.items():
        ids = np.concatenate(rows)
        if target:
            n = quotas[name]
            require(len(ids) >= n, f"{name} has {len(ids) * T}, needs {n * T} targets")
            ids = ids[np.random.default_rng(73).choice(len(ids), n, replace=False)]
        chosen.append(ids)
        totals[name] = len(ids) * T
    index = np.concatenate(chosen)
    # Discard the final incomplete step deterministically across sources.
    n = len(index) // BLOCKS_PER_STEP * BLOCKS_PER_STEP
    require(n > 0, "no optimizer step")
    keep = np.sort(np.random.default_rng(77).choice(len(index), n, replace=False))
    return index[keep], totals


def build(dest, counts, bilge, target):
    require(not dest.exists(), "choose a new version directory")
    require(not target or bilge is not None, "target requires BILGE")
    dest.parent.mkdir(parents=True, exist_ok=True)
    roots = {"web": OUTPUT, "extra": EXTRA, "bilge": bilge}
    with tempfile.TemporaryDirectory(dir=dest.parent) as name:
        tmp = Path(name)
        out = tmp / "version"
        out.mkdir()
        guard = Guard(tmp)
        meta = {
            "format": 1,
            "context": T,
            "tokenizer": TOKENIZER,
            "seed": 73,
            "lock": checksum(LOCK),
            "pilot": fixed(tmp, guard),
            "counts": dict(zip(WEB, counts, strict=True)),
            "mode": "bilge-web" if bilge else "preview",
            "target_recipe": target,
            "train": [],
            "validation": [],
        }
        sources = []
        if bilge:
            baseline = check(bilge, "bilge")
            (out / "bilge-audit.json").write_text(json.dumps(baseline, indent=2) + "\n")
            meta["validation_sha256"] = baseline["validation"]["sample_sha256"]
            for file, info in baseline["validation"]["files"].items():
                meta["validation"].append({"path": "bilge/" + file, **info})
            valid = np.concatenate(
                [
                    read(bilge / p)
                    for p in baseline["validation"]["files"]
                    if (bilge / p).stat().st_size
                ]
            )
            guard.scan(
                valid
            )  # seed exact matches, including documents shorter than 32 tokens
            guard.add(valid)
            del valid
            for file, info in baseline["train"]["files"].items():
                sources.append(("bilge", bilge / file, "bilge/" + file, info))
        sources.extend(web_files(counts))
        groups = {}
        for i, (group, path, key, info) in enumerate(sources):
            ids = read(path) if info["tokens"] else np.empty(0, "<u4")
            good, stats = guard.scan(ids)
            require(stats["docs"] == info.get("docs", 0), key)
            groups.setdefault(group, []).append(
                np.column_stack([np.full(len(good), i), good]).astype("<u4")
            )
            meta["train"].append(
                {
                    "path": key,
                    "group": group,
                    **info,
                    **stats,
                    "eligible_blocks": len(good),
                }
            )
        index, meta["available_before_rounding"] = select(groups, target)
        index.tofile(out / "blocks.u32")
        meta["targets"] = len(index) * T
        meta["selected"] = {
            k: int(
                np.isin(
                    index[:, 0],
                    [i for i, e in enumerate(meta["train"]) if e["group"] == k],
                ).sum()
            )
            * T
            for k in groups
        }
        meta["index_sha256"] = checksum(out / "blocks.u32")
        (out / "mix.json").write_text(json.dumps(meta, indent=2) + "\n")
        pin = checksum(out / "mix.json")
        blocks, _ = load_mix(out, roots, pin, preview=True)
        order = np.random.default_rng(73).permutation(len(blocks))
        batch = blocks[order[:BLOCKS_PER_STEP]]
        require(
            batch.shape == (BLOCKS_PER_STEP, T + 1) and batch.min() >= 0 and batch.max() <= 87998,
            "batch",
        )
        (out / "mix.sha256").write_text(pin + "\n")
        out.rename(dest)
        print(meta["mode"], meta["targets"], meta["selected"], pin, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--counts",
        required=True,
        nargs=3,
        type=int,
        metavar=("COSMOS", "MOGAN", "FINEWEB"),
    )
    parser.add_argument("--bilge", type=Path)
    parser.add_argument("--target", action="store_true")
    args = parser.parse_args()
    build(args.dest, args.counts, args.bilge, args.target)
