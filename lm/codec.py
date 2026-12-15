import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import sentencepiece as sp
from tokenizers import Tokenizer

from orgu import Orgu52, Orgu88, Orgu88V2, load_base


class Codec:
    def __init__(self, key):
        self.key = key
        key = {"orgu52": "ek", "orgu88": "ek88"}.get(key, key)
        if key in ("ek", "min", "ek8", "ek16"):
            t = Orgu52(
                path={"ek8": "models/8192.json", "ek16": "models/16384.json"}.get(
                    key, "models/bpe.json"
                ),
                morphology=key != "min",
            )
            self.enc, self.dec, self.n = t.encode, t.decode, len(t.tokens)
        elif key == "orgu88v2":
            t = Orgu88V2()
            self.enc, self.dec, self.n = t.encode, t.decode, len(t.tokens)
        elif key in ("ek88", "bilge"):
            t = Orgu88() if key == "ek88" else load_base()
            self.enc = t.encode if key == "ek88" else lambda s: t.encode(s, add_special_tokens=False).ids
            self.dec = t.decode
            self.n = 88000 if key == "ek88" else t.get_vocab_size()
            self.bos, self.eos, self.pad = range(3)
            return
        elif key == "trend":
            t = sp.SentencePieceProcessor(model_file="data/trendyol.model")
            self.enc, self.dec, self.n = t.encode, t.decode, t.vocab_size()
        else:
            t = Tokenizer.from_file(
                {"bpe": "models/bpe.json", "bonur": "data/tr.json"}[key]
            )
            self.enc = lambda x: t.encode(x, add_special_tokens=False).ids
            self.dec = lambda x: t.decode(x, skip_special_tokens=False)
            self.n = t.get_vocab_size()
        self.bos, self.eos, self.pad = range(self.n, self.n + 3)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        t = Codec(key)
        path = Path("lm/cache") / key
        with (
            open("lm/cache/train.jsonl") as f,
            open(path.with_suffix(".tmp"), "wb") as out,
        ):
            for i, line in enumerate(f):
                s = json.loads(line)
                ids = t.enc(s)
                if t.dec(ids) != s:
                    raise ValueError((key, i, repr(s[:40])))
                out.write(np.asarray([t.bos, *ids, t.eos], dtype=np.uint32 if t.n > 65533 else np.uint16).tobytes())
                if i % 20000 == 0:
                    print(key, i, out.tell() // (4 if t.n > 65533 else 2), flush=True)
        path.with_suffix(".tmp").replace(path.with_suffix(".bin"))
