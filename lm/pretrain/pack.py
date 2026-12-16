"""Run after v2/prepare.py with PYTHONPATH=.:v2. Linux fork shares the read-only trie."""

import ctypes as c
import json
import subprocess
from multiprocessing import get_context
from pathlib import Path

from prepare import WORK, files, records

from orgu import SUFFIXES, Orgu88V2


def pack(item):
    index, path = item
    mask = (WORK / (path.name + "." + path.parent.name + ".mask")).read_bytes()
    target = WORK / f"{index:03d}.bin"
    valid = WORK / f"{index:03d}.val"
    buf = c.create_string_buffer(65536)
    nbytes = 0
    checked = False
    with target.open("wb") as f, valid.open("wb") as g:
        for b, flag in zip(records(path), mask, strict=True):
            if not flag:
                continue
            if len(buf) < 4 * (len(b) + 2):
                buf = c.create_string_buffer(4 * (len(b) + 2))
            n = lib.encode(b, len(b), buf)
            ids = memoryview(buf).cast("B")[: 4 * n]
            if not checked:
                assert ids.cast("i").tolist() == [
                    tok.bos,
                    *tok.encode(b.decode()),
                    tok.eos,
                ]
                checked = True
            (f if flag == 1 else g).write(ids)
            if flag == 1:
                nbytes += len(b)
    print(index, path.parent.name, target.stat().st_size // 4, flush=True)
    return nbytes, target.stat().st_size // 4


if __name__ == "__main__":
    subprocess.run(
        [
            "g++",
            "-O3",
            "-shared",
            "-fPIC",
            "lm/pretrain/encode.cpp",
            "-o",
            WORK / "encode.so",
        ],
        check=True,
    )
    lib = c.CDLL(str(WORK / "encode.so"))
    tok = Orgu88V2()
    lemmas = set(json.loads(Path("models/lemmas.json").read_text()))
    for i, b in enumerate(tok.tokens):
        p = b.decode(errors="replace")
        lib.add(
            b,
            len(b),
            i,
            100 * ("�" in p) - 10 * (p in SUFFIXES),
            int(p.lstrip() in lemmas),
        )
    paths = files()
    assert len(paths) == 145
    with get_context("fork").Pool(12) as pool:
        stats = pool.map(pack, enumerate(paths), chunksize=1)
    size, tokens = map(sum, zip(*stats))
    assert size == 68288357022, size
    (WORK / "packed.json").write_text(json.dumps({"bytes": size, "tokens": tokens}))
    print(size, tokens)
