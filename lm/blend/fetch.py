"""Fetch a small, fixed pretraining sample. No accounts, models or private data."""

import hashlib
import os
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2"))
from download import REVISIONS

DATA = ROOT / "data/blend"
BILGE = {
    "Wiki-Tr-Plus": "turkish_wikipedia_labeled.jsonl",
    "Synthetic-Web": "data70.json",
    "Synthetic-Math": "train-00016-of-00018_generated.json",
    "Synthetic-Stories": "train-00006-of-00043_generated.json",
}
WEB = {
    "Cosmos": (
        "ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0",
        "8c9a64084b6cc2665462971d860d599b574d82ea",
        "data/train-00000-of-00114.parquet",
    ),
    "Mogan": (
        "moganai/mogan-turkish-web",
        "4f1337fed9cdc6d6c0cc7bcc59fb1bafd491c0d0",
        "data/train-00000-of-00392.parquet",
    ),
    "FineWeb2-HQ": (
        "epfml/FineWeb2-HQ",
        "c0c06e94fd3a44ae9e802b2b0fc533817601eb5e",
        "tur_Latn/000_00000.parquet",
    ),
}
PREFIX = 32 * 1024**2
SHA256 = {
    "FineWeb2-HQ": "afd44b234fe48438947946643389ec579a9256349a636f937ff516135658ec87",
    "Cosmos": "0952d0365a7668125646e3e5083c377ba7228e0b3ae578a91474595b1733a4c7",
    "Mogan": "8d8f4e918d842f29fe630a7443dc8b97c1125fe1bd9b0102b07647298e7bcd3e",
    "Synthetic-Stories": "6a3e417f65bd303a311d01652dc33694f0bce4c6bac0b08e7295745ffe5a8634",
    "Synthetic-Math": "42659d15d2710959b875c5ae865e90b96c58be9aea927f2ff7432aee0d2ac176",
    "Wiki-Tr-Plus": "2b90b902e69ac9821edb416de440ab3cfea5ce14467e4bff52bceb65c62cf7ca",
    "Synthetic-Web": "3baa62713edaf2c3505410dc14fd4ba1bb268556876d0f63f71c1dc4c786fb76",
}


def location(name):
    if name in BILGE:
        return DATA / (name + ".jsonl")
    repo, _, file = WEB[name]
    if name == "Mogan":
        return ROOT / "data/web.parquet"
    return DATA / repo.split("/")[0] / file


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def valid_existing(name, dest):
    """True if dest exists with the pinned hash; raises if it differs (file is kept)."""
    if not dest.exists():
        return False
    if sha256(dest) != SHA256[name]:
        raise ValueError("Unexpected existing file: " + str(dest))
    return True


def install(name, dest, write):
    """Write to a temp file, verify the pinned SHA256, then publish without overwriting."""
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=dest.name + ".", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp)
    try:
        write(tmp)
        if sha256(tmp) != SHA256[name]:
            raise ValueError("SHA256 mismatch: " + name)
        try:
            os.link(tmp, dest)  # atomic; fails if dest appeared meanwhile
        except FileExistsError:
            valid_existing(name, dest)
    finally:
        tmp.unlink(missing_ok=True)


def web(name):
    dest = location(name)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if valid_existing(name, dest):
        print(name, "ok", SHA256[name], flush=True)
        return
    repo, rev, file = WEB[name]
    cached = hf_hub_download(repo, file, repo_type="dataset", revision=rev, token=False)
    install(name, dest, lambda tmp: shutil.copyfile(cached, tmp))
    print(name, dest.stat().st_size, SHA256[name], flush=True)


def sample(name):
    dest = location(name)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if valid_existing(name, dest):
        print(name, "ok", SHA256[name], flush=True)
        return
    repo = "BILGEM-AI/BILGE-" + name
    url = f"https://huggingface.co/datasets/{repo}/resolve/{REVISIONS[name]}/{BILGE[name]}"
    with requests.get(
        url, headers={"Range": f"bytes=0-{PREFIX - 1}"}, stream=True, timeout=(15, 90)
    ) as r:
        r.raise_for_status()
        if r.status_code == 206 and not r.headers["Content-Range"].startswith(
            "bytes 0-"
        ):
            raise ValueError(name)
        data = r.raw.read(PREFIX)
        if len(data) != PREFIX:
            raise ValueError("Incomplete sample: " + name)
    data = data[: data.rindex(b"\n") + 1]
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        raise ValueError("SHA256 mismatch: " + name)
    install(name, dest, lambda tmp: tmp.write_bytes(data))
    print(name, len(data), SHA256[name], flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(sample, BILGE))
        list(pool.map(web, WEB))
