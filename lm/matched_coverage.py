"""Count token exposure on the matched training prefix, excluding control tokens."""
import json
from pathlib import Path

import numpy as np
from codec import Codec
from matched import KEYS, prepare


def coverage():
    groups = json.loads(Path("lm/cache/common.json").read_text())
    del groups["dev"]
    report = {}
    for key in KEYS:
        data, meta = prepare(key)
        codec = Codec(key)
        train = np.bincount(data, minlength=codec.n + 3)
        train[[codec.bos, codec.eos, codec.pad]] = 0
        assert train.sum() == meta["text_tokens"]
        scores = []
        for docs in groups.values():
            for s in docs:
                ids = codec.enc(s)
                assert len(ids) <= 256 and codec.dec(ids) == s
                scores.extend(ids)
        freq = train[scores]
        report[key] = dict(train_types=int((train > 0).sum()), test_tokens=len(freq),
                           unseen=int((freq == 0).sum()), seen_under_5=int((freq < 5).sum()),
                           unseen_pct=float(100*(freq == 0).mean()),
                           under_5_pct=float(100*(freq < 5).mean()))
        print(key, report[key], flush=True)
    Path("lm/matched_coverage.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    coverage()
