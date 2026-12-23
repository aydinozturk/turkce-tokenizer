"""Convert local ms-swift tool dialogues to clean JSONL and Örgü SFT prefixes."""

import argparse
import ctypes as ct
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from orgu import SUFFIXES, Orgu88V2

EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}")
SECRET = re.compile(
    r'(?i)"(?:confirmToken|accessToken|apiKey|password)"\s*:\s*"([^"]+)"'
)
THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
SPLITS = ("train", "validation", "test")


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def split_key(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    key = " ".join(re.sub(r"\d+", "#", text).split())
    group = hashlib.sha256(key.encode()).hexdigest()
    bucket = int(group[:8], 16) % 100
    return group, "train" if bucket < 90 else "validation" if bucket < 95 else "test"


class Encoder:
    """Reuse the pretraining tokenizer, stripping BOS/EOS from individual spans."""

    def __init__(self, tmp):
        self.tok = Orgu88V2()
        self.header = lru_cache(256)(self.encode)
        self.max_bytes = max(map(len, self.tok.tokens))
        path = Path(tmp) / "encode.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                ROOT / "lm/pretrain/encode.cpp",
                "-o",
                path,
            ],
            check=True,
        )
        self.lib = ct.CDLL(str(path))
        self.lib.add.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int]
        self.lib.add.restype = None
        self.lib.encode.argtypes = [ct.c_char_p, ct.c_int, ct.c_void_p]
        lemmas = set(json.loads((ROOT / "models/lemmas.json").read_text()))
        for i, b in enumerate(self.tok.tokens):
            p = b.decode(errors="replace")
            self.lib.add(
                b,
                len(b),
                i,
                100 * ("�" in p) - 10 * (p in SUFFIXES),
                int(p.lstrip() in lemmas),
            )
        example = 'Türkçe çağrı: {"name":"ara","arguments":{"sayı":1}}\n'
        assert self.encode(example).tolist() == self.tok.encode(example)

    def encode(self, text):
        b = text.encode()
        out = np.empty(len(b) + 2, dtype=np.int32)
        n = self.lib.encode(b, len(b), out.ctypes.data)
        assert out[0] == self.tok.bos and out[n - 1] == self.tok.eos
        return out[1 : n - 1].copy()


def mask_emails(value, stats):
    if isinstance(value, list):
        return [mask_emails(v, stats) for v in value]
    if isinstance(value, dict):
        return {mask_emails(k, stats): mask_emails(v, stats) for k, v in value.items()}
    if isinstance(value, str) and "@" in value:
        value, count = EMAIL.subn("[EMAIL]", value)
        stats["emails"] += count
    return value


def clean(record, stats):
    tools = json.loads(record["tools"])
    schema = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    if len(schema) != len(tools):
        raise ValueError("duplicate_tool")
    msgs = record["messages"]
    if [m["role"] for m in msgs[:2]] != ["system", "user"] or msgs[-1][
        "role"
    ] != "assistant":
        raise ValueError("invalid_boundary")
    secrets = {s for m in msgs for s in SECRET.findall(m["content"]) if len(s) >= 6}
    stats["secrets"] += len(secrets)
    output = []
    for m in msgs:
        role, content = m["role"], m["content"]
        if role == "assistant":
            content, n = THINK.subn("", content, count=1)
            stats["reasoning_removed"] += n
            if "<think>" in content or "</think>" in content:
                raise ValueError("reasoning_tag")
            if not content.strip():
                continue
        is_json = False
        if role == "tool_response":
            try:
                parsed = json.loads(content)
                is_json = True
                stats["json_results"] += 1
            except json.JSONDecodeError:
                stats["text_results"] += 1
        if "@" in content:
            if is_json:
                content = dump(mask_emails(parsed, stats))
            elif role == "tool_call":
                content = dump(mask_emails(json.loads(content), stats))
            else:
                content = mask_emails(content, stats)
        for key in sorted(secrets, key=len, reverse=True):
            content = content.replace(key, "[REDACTED]")
        content = SECRET.sub(
            lambda m: m.group(0)[: m.start(1) - m.start()] + '[REDACTED]"', content
        )
        if is_json and content != m["content"]:
            json.loads(content)
        msg = {"role": role, "content": content}
        if m.get("loss") is False:
            msg["loss"] = False
            stats["source_muted"] += 1
        if role == "tool_call":
            call = json.loads(content)
            name, args = call["name"], call["arguments"]
            if name not in schema or not isinstance(args, dict):
                raise ValueError("invalid_call")
            params = schema[name]
            if msg.get("loss", True) and (
                set(params.get("required", [])) - args.keys()
                or args.keys() - params.get("properties", {}).keys()
            ):
                raise ValueError("argument_keys")
            if (
                args.get("dryRun") is False
                or "confirmToken" in args
                or (
                    name in {"erp.create", "erp.update", "erp.delete"}
                    and args.get("dryRun") is not True
                )
            ):
                msg["loss"] = False
                stats["write_muted"] += 1
            msg["content"] = dump(call)
            stats["calls"] += 1
        output.append(msg)
    if not output or output[-1]["role"] != "assistant":
        raise ValueError("no_final_answer")
    # ms-swift uses the first call's flag for an entire parallel group.
    for _, calls, _ in turns(output):
        if calls and any(m.get("loss") is False for m in calls):
            for m in calls:
                m["loss"] = False
    return {"tools": dump(tools), "messages": output}


def turns(msgs):
    """Yield complete assistant turns, preserving positional call/result pairs."""
    i = 2
    while i < len(msgs):
        if msgs[i]["role"] == "user":
            i += 1
        start = i
        if i < len(msgs) and msgs[i]["role"] == "assistant":
            i += 1
        first = i
        while i < len(msgs) and msgs[i]["role"] == "tool_call":
            i += 1
        calls = msgs[first:i]
        if start == i:
            raise ValueError("turn_order")
        end = i + len(calls)
        if end > len(msgs) or any(m["role"] != "tool_response" for m in msgs[i:end]):
            raise ValueError("unpaired_call")
        yield start, calls, end
        i = end


def catalog(tools):
    # Determined solely by the available tools, never by the answer.
    funcs = [t["function"] for t in json.loads(tools)]
    if len(funcs) > 24:
        groups = {}
        for func in funcs:
            name, _, suffix = func["name"].rpartition(".")
            groups.setdefault(name, []).append(suffix)
        return {"namespaces": groups}
    return {
        f["name"]: [
            k if k in f["parameters"].get("required", []) else k + "?"
            for k in f["parameters"].get("properties", {})
        ]
        for f in funcs
    }


def short(text, size=120):
    """First sentence of a tool description, at most `size` characters."""
    text = " ".join((text or "").split())
    cut = re.search(r"(?<=[.!?])\s", text)
    text = text[: cut.start()] if cut else text
    return text if len(text) <= size else text[: size - 1].rstrip() + "…"


def catalog_v2(tools):
    """Name, short description and parameter types; "?" marks optional parameters."""
    out = {}
    for t in json.loads(tools):
        f = t["function"]
        params = f.get("parameters") or {}
        need = set(params.get("required", []))
        props = {}
        for k, v in (params.get("properties") or {}).items():
            kind = v.get("type", "any") if isinstance(v, dict) else "any"
            kind = "|".join(kind) if isinstance(kind, list) else kind
            if isinstance(v, dict) and v.get("enum"):
                kind = "|".join(map(str, v["enum"][:8]))
            props[k] = kind + ("" if k in need else "?")
        out[f["name"]] = {"d": short(f.get("description")), "p": props}
    return out


CATALOGS = {1: catalog, 2: catalog_v2}


def prefix(record, enc, limit, stats, version=1):
    msgs = record["messages"]
    ids = [enc.tok.bos]
    labels = [-100]
    header = (
        dump({"system": msgs[0]["content"], "tools": CATALOGS[version](record["tools"])}) + "\n"
    )
    tokens = enc.header(header)
    if len(tokens) >= limit:
        stats["long_header"] += 1
        return None
    ids.extend(tokens.tolist())
    labels.extend([-100] * len(tokens))
    last = 0
    prev = 1
    included = 0
    for start, calls, end in turns(msgs):
        turn = msgs[start]
        before = msgs[prev:start]
        context = (
            "".join(dump({m["role"]: m["content"]}) + "\n" for m in before)
            + "assistant\n"
        )
        if len(context.encode()) > (limit - len(ids)) * enc.max_bytes:
            break
        prompt = enc.encode(context)
        if len(ids) + len(prompt) >= limit:
            break
        answer = {}
        if turn["role"] == "assistant":
            answer["text"] = turn["content"]
        if calls:
            answer["calls"] = [json.loads(c["content"]) for c in calls]
        target = enc.encode(dump(answer)).tolist() + [enc.tok.eos]
        if len(ids) + len(prompt) + len(target) > limit:
            break
        ids.extend(prompt.tolist())
        labels.extend([-100] * len(prompt))
        ids.extend(target)
        muted = turn.get("loss") is False or any(c.get("loss") is False for c in calls)
        labels.extend([-100] * len(target) if muted else target)
        if not muted:
            last = len(ids)
            included += 1
            stats["call_targets" if calls else "text_targets"] += 1
        prev = end - len(calls)
    if not last:
        stats["no_target_fits"] += 1
        return None
    stats["supervised_turns"] += included
    stats["complete" if prev == len(msgs) and last == len(ids) else "prefix"] += 1
    return {"input_ids": ids[:last], "labels": labels[:last]}


def run(source, dest, limit):
    os.umask(0o077)
    paths = sorted(source.glob("train_*.jsonl"))
    if not paths or limit < 2:
        raise ValueError("Missing input files or invalid context")
    dest.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    splits = {s: Counter() for s in SPLITS}
    seen = set()
    targets = set()
    with ExitStack() as stack:
        enc = Encoder(stack.enter_context(tempfile.TemporaryDirectory()))

        def writer(name):
            return stack.enter_context(
                (dest / f"{name}.jsonl").open("x", encoding="utf-8")
            )

        clean_files = {s: writer("clean-" + s) for s in SPLITS}
        short_files = {s: writer(f"sft-{limit}-" + s) for s in SPLITS}
        rejected = writer("excluded")
        for path in paths:
            with path.open(encoding="utf-8") as src:
                for i, line in enumerate(src, 1):
                    counts["source"] += 1
                    ref = {"file": path.name, "line": i}
                    try:
                        record = clean(json.loads(line), counts)
                        raw = dump(record)
                    except (ValueError, KeyError, TypeError, IndexError) as exc:
                        reason = (
                            str(exc)
                            if type(exc) is ValueError and str(exc).isidentifier()
                            else "invalid_record"
                        )
                        counts["invalid"] += 1
                        print(dump({**ref, "reason": reason}), file=rejected)
                        continue
                    key = hashlib.sha256(raw.encode()).digest()
                    if key in seen:
                        counts["duplicates"] += 1
                        continue
                    seen.add(key)
                    group, split = split_key(record["messages"][1]["content"])
                    s = splits[split]
                    s["clean"] += 1
                    print(raw, file=clean_files[split])
                    metrics = Counter()
                    row = prefix(record, enc, limit, metrics)
                    if not row:
                        s.update(metrics)
                    if row:
                        key = hashlib.sha256(
                            np.asarray(row["input_ids"], dtype="<i4").tobytes()
                        ).digest()
                        if key in targets:
                            s["duplicate_prefix"] += 1
                            continue
                        targets.add(key)
                        s.update(metrics)
                        s["examples"] += 1
                        s["tokens"] += len(row["input_ids"])
                        s["labels"] += len(row["labels"]) - row["labels"].count(-100)
                        print(
                            dump({**row, "group": group, "clean_line": s["clean"]}),
                            file=short_files[split],
                        )
            print(path.name, counts["source"], flush=True)
    report = {"limit": limit, "counts": counts, "splits": splits}
    for path in [*paths, ROOT / "models/orgu88-v2.json", ROOT / "models/lemmas.json"]:
        with path.open("rb") as f:
            report.setdefault("sha256", {})[path.name] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()
    (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--limit", type=int, default=2048)
    args = parser.parse_args()
    run(args.source, args.dest, args.limit)
