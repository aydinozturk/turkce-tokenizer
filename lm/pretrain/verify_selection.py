"""Second pass on exactly the selected training windows, not raw candidates."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from make_mix import EXTRA, OUTPUT, Guard, fixed
from mix import load_mix, require


def verify(folder, pin, bilge):
    blocks, val = load_mix(
        folder, {"web": OUTPUT, "extra": EXTRA, "bilge": bilge}, pin, preview=True
    )
    with tempfile.TemporaryDirectory() as tmp:
        guard = Guard(Path(tmp))
        fixed(Path(tmp), guard)
        if val is not None:
            guard.add(np.concatenate(val.parts))
        # Inspect each 2049-token slice independently, without artificial joins.
        found = 0
        for first in range(0, len(blocks), 512):
            batch = blocks[np.arange(first, min(first + 512, len(blocks)))]
            found += guard.matches(batch)
        require(found == 0, "heldout match in selected blocks")
        return {
            "mix_sha256": pin,
            "bilge_checked": val is not None,
            "blocks": len(blocks),
            "windows_32": len(blocks) * (2049 - 31),
            "matches": found,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--pin", required=True)
    p.add_argument("--bilge", type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.folder, args.pin, args.bilge), indent=2))
