"""Choose 87,997 ordinary pieces plus BOS, EOS, PAD. No external vocabulary."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

WORK = Path("data/orgu-v2/work")
OUTPUT = Path("models/orgu88-v2.json")
PLAIN = 87997


def read(path, weighted=True):
    with path.open("rb") as f:
        while length := f.read(1):
            word = f.read(length[0])
            assert len(word) == length[0]
            freq = int.from_bytes(f.read(4), "little") if weighted else 1
            assert freq > 0
            yield word, freq


def acceptable(b):
    return len(b) == 1 or len(b) <= 40 and not re.search(rb"\d{6}|@|://", b)


def main():
    # Map each byte bijectively to a non-space Unicode code point for the
    # generic shortest-path pruning routine. No UTF-8 text normalization.
    alphabet = "".join(chr(0x100+i) for i in range(256))
    def symbols(b):
        return "".join(map(alphabet.__getitem__, b))

    pool = dict.fromkeys(w for w, _ in read(WORK/"candidates.bin", False) if acceptable(w))
    assert list(pool)[:256] == [bytes([i]) for i in range(256)]
    pairs = [(w,n) for w,n in read(WORK/"pairs.bin") if acceptable(w)][:6000]
    pool.update(dict.fromkeys(w for w,n in pairs))
    # Include common bare forms for sentence starts.
    for i,(w,_) in enumerate(read(WORK/"words.bin")):
        if i == 30000:
            break
        if w.startswith(b" ") and len(w)>1 and acceptable(w):
            pool[w[1:]] = None
    print("Candidate pool", len(pool), flush=True)
    with (WORK/"prune.txt").open("w") as out:
        print(len(pool), 0, file=out)
        for w in pool:
            print(int(len(w)==1), symbols(w), file=out)
        for w,n in read(WORK/"words.bin"):
            print(n, symbols(w), file=out)
            if w.startswith(b" ") and n >= 100 and len(w)>1:
                print(n//50, symbols(w[1:]), file=out)
        for w,n in pairs:
            print(n, symbols(w), file=out)
    subprocess.run(["g++","-std=c++17","-O3","prune_bilge.cpp","-o",WORK/"prune"], check=True)
    with (WORK/"prune.txt").open() as f:
        removed = subprocess.check_output([WORK/"prune", str(PLAIN)], stdin=f, text=True)
    cut = {int(line.split()[0]) for line in removed.splitlines()}
    vocab = [w for i,w in enumerate(pool) if i not in cut]
    assert len(set(vocab)) == len(vocab) == PLAIN
    assert vocab[:256] == [bytes([i]) for i in range(256)]
    OUTPUT.parent.mkdir(exist_ok=True)
    model = {"name":"Örgü-88K v2", "format":"orgu-hex-v1", "bos":PLAIN, "eos":PLAIN+1,
             "pad":PLAIN+2, "pieces":[w.hex() for w in vocab]}
    OUTPUT.write_text(json.dumps(model, ensure_ascii=False, indent=1)+"\n")
    print("Selected", len(vocab), "including", sum(b" " in w[1:] for w in vocab),
          "pieces containing an internal space")
    print("SHA-256", hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
