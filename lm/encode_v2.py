"""Encode training documents in order using independent worker processes."""
from multiprocessing import Pool
import json
from pathlib import Path

import numpy as np

from codec import Codec


def initialize():
    global codec
    codec = Codec("orgu88v2")


def encode(line):
    text = json.loads(line)
    ids = codec.enc(text)
    assert codec.dec(ids) == text
    return np.asarray([codec.bos, *ids, codec.eos], dtype=np.uint32).tobytes()


if __name__ == "__main__":
    tmp = Path("lm/cache/orgu88v2.tmp")
    with Pool(6, initializer=initialize) as pool, open("lm/cache/train.jsonl") as src, tmp.open("wb") as dest:
        for i, data in enumerate(pool.imap(encode, src, chunksize=64), start=1):
            dest.write(data)
            if i % 20000 == 0:
                print(i, dest.tell()//4, flush=True)
        assert i == 175076
    tmp.replace(tmp.with_suffix(".bin"))
