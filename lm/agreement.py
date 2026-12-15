"""Balanced Turkish verb/person matching. Crossed pairs cancel fixed suffix preferences."""

import json
import sys
from pathlib import Path

import numpy as np
from evaluate import measure, restore

stems = """okula git
eve gel
işe başla
kitap oku
bir mektup yaz
sabah erken kalk
toplantıya katıl
müzik dinle
biraz dinlen
yemek ye
su iç
otobüse bin
kapıyı aç
pencereyi kapat
marketten ekmek al
aileyi ara
burada bekle
çok çalış
sınavı geç
bir arkadaşla konuş
çok sevin
dışarı çık
otobüsü kaçır
bir film izle
bir hata yap
haberleri gör
bunu düşün
içeri gir
cevabı bul
yolda yürü
yardım et
çok gül""".splitlines()


def forms(stem):
    last = next(x for x in reversed(stem) if x in "aeıioöuü")
    v = dict(zip("aeıioöuü", "ıiıiuüuü"))[last]
    d = "t" if stem[-1] in "fstkçşhp" else "d"
    return [stem + d + v + x + "." for x in ["m", "k", "n", "n" + v + "z"]]


def items():
    for stem in stems:
        verbs = forms(stem)
        for adverb in ("dün", "bugün", "geçen hafta", "o gün"):
            for a, b, offset in [("Ben", "Biz", 0), ("Sen", "Siz", 2)]:
                yield [
                    f"{pron} {adverb} {verbs[i]}"
                    for pron in (a, b)
                    for i in (offset, offset + 1)
                ]


if __name__ == "__main__":
    from memory import from_config, mix

    for r in sys.argv[1:]:
        run = Path(r)
        m, t, cfg = restore(run)
        mem = from_config(cfg)
        settings = json.load(open(run / "memory.json"))
        texts = [s for group in items() for s in group]
        encoded = [(i, t.enc(s)) for i, s in enumerate(texts)]
        ce = measure(m, t, encoded, cfg["ctx"], True)
        values = []
        for i, ids in encoded:
            total, hits = mem.stats([t.bos, *ids]).T
            p = mix(np.exp2(-ce[i].astype(float)), total, hits, **settings)
            values.append([float(ce[i].sum()), float(-np.log2(p).sum())])
        scores = np.array(values).reshape(-1, 4, 2)
        margins = scores[:, 1] + scores[:, 2] - scores[:, 0] - scores[:, 3]
        print(run, len(margins), (margins > 0).sum(0), flush=True)
        (run / "agreement.json").write_text(json.dumps(margins.tolist()))
