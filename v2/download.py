"""Fetch the four public BİLGEM text corpora. No model artifacts or API keys."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time
import requests

REVISIONS = {
    "Wiki-Tr-Plus": "ba6cf9c1a2f55575a60edeea3cdd3462ca1657a7",
    "Synthetic-Math": "365c51f53b4837233f2ecff024575ba9d6d75743",
    "Synthetic-Stories": "ab6ba3710a5064b470a43a23f1d1d5705d11a3ab",
    "Synthetic-Web": "9c63cab2f38c74c7654ce40678f6e02c1c6948e8",
}
ROOT = Path("data/orgu-v2")


def fetch(job):
    path, url, sha = job
    if path.exists() and hashlib.file_digest(path.open("rb"), "sha256").hexdigest() == sha:
        return
    temp = path.with_suffix(".part")
    for i in range(7):
        try:
            digest = hashlib.sha256()
            with requests.get(url, stream=True, timeout=(20, 100)) as r:
                r.raise_for_status()
                with temp.open("wb") as f:
                    for chunk in r.iter_content(2**20):
                        f.write(chunk)
                        digest.update(chunk)
            if digest.hexdigest() != sha:
                raise ValueError("SHA-256 mismatch")
            temp.replace(path)
            print(path, path.stat().st_size, flush=True)
            return
        except (requests.RequestException, ValueError) as err:
            print(path, type(err).__name__, i, flush=True)
            time.sleep(2**i)
    raise RuntimeError(path)


if __name__ == "__main__":
    jobs = []
    for name, revision in REVISIONS.items():
        folder = ROOT / name
        folder.mkdir(parents=True, exist_ok=True)
        repo = "BILGEM-AI/BILGE-" + name
        r = requests.get(f"https://huggingface.co/api/datasets/{repo}/revision/{revision}?blobs=true", timeout=30)
        r.raise_for_status()
        files = [f for f in r.json()["siblings"] if f["rfilename"].endswith((".json", ".jsonl"))]
        for item in files:
            file = item["rfilename"]
            jobs.append((folder/file, f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}",
                         item["lfs"]["sha256"]))
    print(len(jobs), "files", flush=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, jobs))
    print("Verified", len(jobs), flush=True)
