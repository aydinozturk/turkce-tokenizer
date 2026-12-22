"""Build matched Turkish pretraining pilots from pinned public samples."""

import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pyarrow.parquet as pq
from compare import GRAM, PILOT, TARGETS, TRAIN_TOKENS, grams
from fetch import BILGE, DATA, ROOT, SHA256, WEB, location, sha256, valid_existing

sys.path.insert(0, str(ROOT))
from lm.sft.prepare import Encoder
from v2.exclude import fingerprint

BLOCK = 2048
BASE = {
    "Wiki-Tr-Plus": 50,
    "Synthetic-Math": 100,
    "Synthetic-Stories": 250,
    "Synthetic-Web": 600,
}
RICH = {**BASE, "Synthetic-Web": 300, **dict.fromkeys(WEB, 100)}
SEED = 73
CONTACT = re.compile(
    r"@|\b(?:\+?90[ -]?)?0?5\d{2}[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}\b|\b\d{11}\b|\bTR\d{2}(?:\s?\d){22}\b",
    re.IGNORECASE,
)
SPAM = re.compile(
    r"bahis sitesi|deneme bonusu|sepete ekle|çerezleri kabul|casino|hemen satın al|ücretsiz kargo",
    re.IGNORECASE,
)
TR = set("çğıöşüÇĞİÖŞÜ")
EXCLUSIONS = [
    "data/orgu-v2/exclude.txt",
    "lm/cache/common.json",
    "data/orgu-v2/work/holdout.json",
]


def make_filter(tmp):
    keys = set(map(int, (ROOT / EXCLUSIONS[0]).read_text().split()))
    for file in EXCLUSIONS[1:]:
        for texts in json.loads((ROOT / file).read_text()).values():
            for text in texts:
                prefix = text.strip().encode()[:32]
                if len(prefix) == 32:
                    keys.add(fingerprint(prefix))
    path = tmp / "prefixes.txt"
    path.write_text("".join(f"{x}\n" for x in sorted(keys)))
    lib = tmp / "filter.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            ROOT / "v2/scan.cpp",
            "-o",
            lib,
        ],
        check=True,
    )
    scan = ctypes.CDLL(str(lib))
    scan.init.argtypes = [ctypes.c_char_p]
    scan.init.restype = None
    scan.init(os.fsencode(path))
    scan.overlap.argtypes = [ctypes.c_char_p, ctypes.c_int]
    return scan


def rows(name):
    path = location(name)
    rng = np.random.default_rng(SEED)
    if name in BILGE:
        lines = path.read_bytes().splitlines()
        for i in rng.permutation(len(lines)):
            yield json.loads(lines[i])
        return
    cols = ["text", "url"]
    if name == "FineWeb2-HQ":
        cols.extend(["language_score", "quality_score"])
    if name == "Mogan":
        cols.append("lang_score")
    table = pq.read_table(path, columns=cols)
    for i in rng.permutation(len(table)):
        yield {key: table[key][int(i)].as_py() for key in cols}


def domain(url):
    try:
        host = (urlsplit(url or "").hostname or "").lower().strip(".")
    except ValueError:
        return ""
    parts = host.split(".")
    return ".".join(
        parts[-3:]
        if len(parts) >= 3
        and parts[-1] == "tr"
        and parts[-2] in {"com", "net", "org", "edu", "gov", "bel", "gen", "k12"}
        else parts[-2:]
    )


def digest(data):
    return hashlib.blake2b(data, digest_size=16).digest()


def quality(text, row, site):
    if not 350 <= len(text) <= 16000 or "\0" in text or "�" in text:
        return "length_or_invalid"
    if CONTACT.search(text):
        return "contact"
    if "url" in row:
        if not site or site in {"wikipedia.org", "wiktionary.org"}:
            return "source"
        if (
            row.get("language_score", row.get("lang_score", 1)) < 0.95
            or row.get("quality_score", 1) < 0.1
        ):
            return "score"
        words = text.lower().split()
        if (
            len(words) < 60
            or TR.isdisjoint(text)
            or sum(c.isalpha() for c in text) < len(text) * 0.55
        ):
            return "language"
        if (
            len(set(words)) < 0.32 * len(words)
            or SPAM.search(text)
            or text.count("http") > 3
        ):
            return "spam"
    return None


class Dedup:
    """Exact normalized match or six shared anchors from the same earlier document."""

    def __init__(self):
        self.seen = set()
        self.anchors = defaultdict(list)

    def duplicate(self, text):
        normalized = " ".join(text.casefold().split()).encode()
        key = digest(normalized)
        if key in self.seen:
            return True
        self.seen.add(key)
        # Stable bottom-eight fingerprints of 64-byte spans starting at word boundaries.
        spans = {
            digest(normalized[i : i + 64])[:8]
            for i in range(len(normalized) - 63)
            if normalized[i] == 32
        }
        anchors = sorted(spans)[:8]
        matches = Counter(other for a in anchors for other in self.anchors[a])
        if max(matches.values(), default=0) >= 6:
            return True
        for a in anchors:
            self.anchors[a].append(key)
        return False


def collect(name, enc, scan, dedup, stats):
    train, valid = [], []
    need = BASE.get(name, 100) * BLOCK + 1
    used = Counter()
    for row in rows(name):
        if stats["train_tokens"] >= need and stats["candidate_tokens"] >= 3 * TARGETS:
            break
        stats["read"] += 1
        raw = row["text"].strip()
        text = unicodedata.normalize("NFC", raw)
        site = domain(row.get("url"))
        reason = quality(text, row, site)
        if reason:
            stats[reason] += 1
            continue
        data = text.encode()
        key = int.from_bytes(digest(raw.encode())[:8], "little")
        if name in BILGE and key % 400 == 0:
            stats["original_holdout"] += 1
            continue
        if scan.overlap(data, len(data)):
            stats["eval_overlap"] += 1
            continue
        held = (
            int.from_bytes(digest(site.encode())[:8], "little") if site else key
        ) % 10 == 1
        split = "candidate" if held else "train"
        if stats[split + "_tokens"] >= (3 * TARGETS if held else need):
            stats["quota"] += 1
            continue
        if site and used[site] >= 4000:
            stats["site_cap"] += 1
            continue
        if dedup.duplicate(text):
            stats["duplicate"] += 1
            continue
        ids = enc.encode(text)
        if not train and not valid:
            assert ids.tolist() == enc.tok.encode(text)
        doc = np.array([enc.tok.bos, *ids, enc.tok.eos], dtype="<u4")
        used[site] += len(doc)
        stats[split + "_tokens"] += len(doc)
        stats[split + "_docs"] += 1
        (valid if held else train).append(doc)
    if stats["train_tokens"] < need or stats["candidate_tokens"] < TARGETS + 1:
        raise ValueError((name, stats))
    print(name, dict(stats), flush=True)
    return np.concatenate(train)[1:need].reshape(-1, BLOCK), valid


def mix(pools, bos):
    order = np.random.default_rng(SEED).permutation(sum(BASE.values()))
    for recipe in (BASE, RICH):
        # Sources present in both recipes occupy identical block positions.
        blocks = np.concatenate([pools[k][:n] for k, n in recipe.items()])
        stream = np.empty(TRAIN_TOKENS, dtype="<u4")
        stream[0] = bos
        stream[1:] = blocks[order].ravel()
        yield stream


def validation(docs, train_hashes, stats):
    accepted = []
    for doc in docs:
        if len(doc) >= GRAM:
            hashes = grams(doc)
            idx = np.searchsorted(train_hashes, hashes).clip(max=len(train_hashes) - 1)
            if (train_hashes[idx] == hashes).any():
                stats["shared_span_docs"] += 1
                continue
        accepted.append(doc)
        stats["validation_docs"] += 1
        stats["validation_tokens"] += len(doc)
        if stats["validation_tokens"] >= TARGETS + 1:
            return np.concatenate(accepted)
    raise ValueError("Not enough disjoint validation text")


def build():
    if PILOT.exists():
        raise FileExistsError(PILOT)
    for name in SHA256:
        if not valid_existing(name, location(name)):
            raise FileNotFoundError(location(name))
    sources = {}
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        tmp = Path(tmp)
        out = tmp / "pilot"
        out.mkdir()
        enc = Encoder(tmp)
        scan = make_filter(tmp)
        dedup = Dedup()
        pools, valid = {}, {}
        for name in RICH:
            sources[name] = Counter()
            pools[name], valid[name] = collect(name, enc, scan, dedup, sources[name])
        control, enriched = mix(pools, enc.tok.bos)
        control.tofile(out / "control.bin")
        enriched.tofile(out / "enriched.bin")
        hashes = np.sort(np.concatenate([grams(control), grams(enriched)]))
        for name, docs in valid.items():
            validation(docs, hashes, sources[name]).tofile(out / (name + ".val"))
        report = {
            "seed": SEED,
            "block": BLOCK,
            "blocks": {"control": BASE, "enriched": RICH},
            "sources": sources,
            "inputs": {
                **SHA256,
                **{
                    p: sha256(ROOT / p)
                    for p in [
                        *EXCLUSIONS,
                        "models/orgu88-v2.json",
                        "models/lemmas.json",
                    ]
                },
            },
            "outputs": {p.name: sha256(p) for p in sorted(out.iterdir())},
        }
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        out.rename(PILOT)


if __name__ == "__main__":
    build()
