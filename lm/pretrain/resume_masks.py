"""Recover masks after all v2/prepare.py scan workers finished successfully."""

import numpy as np
from prepare import WORK, files

paths = files()
assert len(paths) == 145
outs = [WORK / (p.name + "." + p.parent.name + ".hash") for p in paths]
parts = [np.fromfile(p, dtype="V16") for p in outs]
hashes = np.concatenate(parts)
assert len(hashes) == 14574070
prefix = hashes.view("<u8")[::2]
# A stable sort preserves the first occurrence. Verify no prefix collision.
ix = np.argsort(prefix, kind="stable")
dup = ix[1:][prefix[ix[1:]] == prefix[ix[:-1]]]
assert (hashes[ix[1:]][prefix[ix[1:]] == prefix[ix[:-1]]] == hashes[dup]).all()
keep = np.where(prefix % 400 == 0, 2, 1).astype("u1")
keep[dup] = 0
keep[hashes == np.void(bytes(16))] = 0
assert (keep == 1).sum() == 14314668 and (keep == 2).sum() == 35660
start = 0
for out, part in zip(outs, parts):
    keep[start : start + len(part)].tofile(out.with_suffix(".mask"))
    start += len(part)
print("verified", len(keep))
