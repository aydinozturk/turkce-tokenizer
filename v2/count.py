import ctypes
import json
from multiprocessing import Pool
import os
import subprocess

import orjson
from prepare import WORK, files, records, REVISIONS

PARTS = [1, 3, 6, 12]
STRIDE = [4, 32, 64, 128]


def count(task):
    source, part, paths = task
    lib = ctypes.CDLL(str(WORK/"count.so"))
    lib.count_doc.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.dump.argtypes = [ctypes.c_char_p]
    stem = WORK/f"{source}-{part}"
    n = size = 0
    with stem.with_suffix(".held").open("wb") as held:
        for path in paths:
            mask = (WORK/(path.name+"."+path.parent.name+".mask")).read_bytes()
            for b, flag in zip(records(path), mask, strict=True):
                if flag == 1:
                    lib.count_doc(b, len(b), n % STRIDE[source] == 0)
                    n += 1
                    size += len(b)
                elif flag == 2:
                    held.write(orjson.dumps(b.decode()[:1500])+b"\n")
    if not lib.dump(os.fsencode(stem.with_suffix(".freq"))):
        raise OSError(stem)
    print(source, part, n, size, flush=True)
    return source, n, size


if __name__ == "__main__":
    subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC","v2/count.cpp","-o",WORK/"count.so"],check=True)
    summary = json.loads((WORK/"counts.json").read_text())
    jobs = []
    for i,name in enumerate(REVISIONS):
        paths = [p for p in files() if p.parent.name == name]
        for part in range(PARTS[i]):
            jobs.append((i, part, paths[part::PARTS[i]]))
    with Pool(16) as pool:
        rows = pool.map(count, reversed(jobs), chunksize=1)
    for i,name in enumerate(REVISIONS):
        assert sum(n for k,n,_ in rows if k==i)==summary[name]["train"]
        summary[name]["bytes"] = sum(b for k,_,b in rows if k==i)
    (WORK/"train.json").write_text(json.dumps(summary,indent=2))
    print(summary)
