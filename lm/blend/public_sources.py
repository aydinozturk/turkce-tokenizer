"""Pin and fetch only explicitly selected public Hugging Face dataset shards."""

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests
from fetch import DATA, REVISIONS, WEB, location, sha256

LOCK = Path(__file__).with_name("sources-v1.json")
REPOS = {k: ("BILGEM-AI/BILGE-" + k, rev) for k, rev in REVISIONS.items()}
REPOS.update({k: v[:2] for k, v in WEB.items()})


def public():
    session = requests.Session()
    session.trust_env = False
    return session


def metadata(name):
    repo, rev = REPOS[name]
    with public() as s:
        r = s.get(
            f"https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true",
            timeout=40,
        )
        r.raise_for_status()
        result = r.json()
    if result["sha"] != rev:
        raise ValueError(name)
    items = []
    for f in result["siblings"]:
        p = f["rfilename"]
        if name in WEB:
            if not p.endswith(".parquet") or not p.startswith(
                WEB[name][2].split("/")[0] + "/"
            ):
                continue
        elif not p.endswith((".json", ".jsonl")):
            continue
        items.append({"path": p, "bytes": f["size"], "sha256": f["lfs"]["sha256"]})
    items.sort(key=lambda x: x["path"])
    if not items or (name in WEB and items[0]["path"] != WEB[name][2]):
        raise ValueError(name)
    license_name = (
        "CC BY 4.0"
        if name in ("Cosmos", "Wiki-Tr-Plus")
        else "ODC-By"
        if name in WEB
        else "Apache-2.0"
    )
    return {"repo": repo, "revision": rev, "license": license_name, "files": items}


def pin():
    with ThreadPoolExecutor(4) as pool:
        src = dict(zip(REPOS, pool.map(metadata, REPOS), strict=True))
    if sum(len(src[k]["files"]) for k in REVISIONS) != 145:
        raise ValueError("BILGE file count")
    with LOCK.open("x") as f:
        json.dump(src, f, indent=2)
        f.write("\n")


def catalog():
    if (
        sha256(LOCK)
        != "7f6431f1de92e7be23202fee73b6ac401dd6803d3057429b45cf8184f0ada367"
    ):
        raise ValueError("source lock changed")
    data = json.loads(LOCK.read_text())
    for k, (repo, rev) in REPOS.items():
        if (data[k]["repo"], data[k]["revision"]) != (repo, rev):
            raise ValueError(k)
    return data


def local(name, i):
    if i == 0:
        return location(name)
    return DATA / "public" / name / f"{i:05d}.parquet"


def verified(path, meta):
    return (
        path.is_file()
        and path.stat().st_size == meta["bytes"]
        and sha256(path) == meta["sha256"]
    )


def fetch(job, dest=None):
    name, i, meta = job
    path = dest if dest is not None else local(name, i)
    if path.exists():
        if not verified(path, meta):
            raise ValueError(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    repo, rev = REPOS[name]
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/" + quote(meta["path"])
    for attempt in range(5):
        try:
            with (
                public() as s,
                tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f,
            ):
                tmp = Path(f.name)
                with s.get(url, stream=True, timeout=(15, 60)) as r:
                    r.raise_for_status()
                    for block in r.iter_content(2**20):
                        f.write(block)
                        if f.tell() > meta["bytes"]:
                            raise ValueError(name)
            if not verified(tmp, meta):
                raise ValueError(f"bad SHA {name} {i}")
            os.link(tmp, path)
            print(name, i, path.stat().st_size, flush=True)
            return
        except requests.RequestException as exc:
            print(
                name,
                i,
                type(exc).__name__,
                getattr(exc.response, "status_code", None),
                flush=True,
            )
            if attempt == 4:
                raise RuntimeError(f"Public download failed: {name} {i}") from None
            time.sleep(5 * 2**attempt)
        finally:
            if "tmp" in locals():
                tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", action="store_true")
    parser.add_argument(
        "--first",
        type=int,
        default=0,
        help="First N files per web source, including local pilot",
    )
    parser.add_argument("--only", choices=list(WEB))
    args = parser.parse_args()
    if args.pin:
        pin()
    src = catalog()
    jobs = []
    for k, v in src.items():
        files = v["files"]
        print(k, len(files), sum(x["bytes"] for x in files), flush=True)
        if k in WEB and args.first > 0 and args.only in (None, k):
            jobs.extend((k, i, m) for i, m in enumerate(files[: args.first]))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, jobs))
