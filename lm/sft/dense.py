"""Supervised fine-tuning of a dense Örgü model on lm/sft/prepare.py output.

Run from the repository root with PYTHONPATH=.:lm/pretrain:lm/sft. Starts from an exported
LlamaForCausalLM folder (export.py). Only assistant tokens (labels != -100) carry loss; each
optimizer step averages over the step's supervised tokens, so long and short dialogues weigh
by their targets. Writes the best validation export to OUT/best and a JSON log. Never runs tools.

    python lm/sft/dense.py DATA_DIR INIT_DIR OUT --limit 2048
    python lm/sft/dense.py DATA_DIR INIT_DIR OUT --limit 16384 --yarn 8
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from eval_torch import load
from export import export
from model import rope_tables
from profiles import Profile
from shards import Blocks

PAD = 87999


def read(path, limit):
    with path.open() as f:
        rows = [json.loads(line) for line in f]
    for r in rows:
        ids, labels = r["input_ids"], r["labels"]
        if len(ids) != len(labels) or len(ids) > limit or labels[0] != -100:
            raise ValueError(f"{path}: row exceeds the limit or has bad labels")
        if not any(x != -100 for x in labels):
            raise ValueError(f"{path}: row has no supervised token")
    return rows


def batches(rows, budget):
    """Length-sorted micro-batches of at most `budget` padded tokens."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]))
    out, cur = [], []
    for i in order:
        width = len(rows[i]["input_ids"])
        if cur and width * (len(cur) + 1) > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + [cur] if cur else out


def tensors(rows, idx, device):
    width = max(len(rows[i]["input_ids"]) for i in idx)
    ids = torch.full((len(idx), width), PAD, dtype=torch.long)
    labels = torch.full((len(idx), width), -100, dtype=torch.long)
    for j, i in enumerate(idx):
        n = len(rows[i]["input_ids"])
        ids[j, :n] = torch.tensor(rows[i]["input_ids"])
        labels[j, :n] = torch.tensor(rows[i]["labels"])
    # Labels are unshifted: position t predicts labels[t + 1].
    return ids[:, :-1].to(device), labels[:, 1:].to(device)


def summed_loss(model, ids, targets):
    """Sum of cross-entropy over supervised targets (model returns their mean)."""
    n = int((targets != -100).sum())
    with torch.autocast(ids.device.type, torch.bfloat16, enabled=ids.is_cuda):
        return model(ids, targets) * n, n


@torch.no_grad()
def evaluate(model, rows, groups, device):
    model.eval()
    total, count = 0.0, 0
    for idx in groups:
        loss, n = summed_loss(model, *tensors(rows, idx, device))
        total, count = total + loss.item(), count + n
    model.train()
    return total / count


def rate(step, steps, peak, warmup):
    if step <= warmup:
        return peak * step / warmup
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup))))


def train(args, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    limit = args.limit
    train_rows = read(args.data / f"sft-{limit}-train.jsonl", limit)
    val_rows = read(args.data / f"sft-{limit}-validation.jsonl", limit)
    model = load(args.init, device)
    cfg = json.loads((args.init / "config.json").read_text())
    theta = cfg["rope_theta"]
    yarn = args.yarn or (cfg.get("rope_scaling") or {}).get("factor")
    if limit > model.cos.size(0) or yarn:
        cos, sin = rope_tables(max(limit, model.cos.size(0)), theta, yarn)
        model.cos, model.sin = cos.to(device), sin.to(device)
    context = model.cos.size(0)
    model.float().train()
    prof = Profile(
        cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"],
        cfg["num_key_value_heads"], 1, args.lr,
    )
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.ndim == 2], "weight_decay": 0.1},
            {"params": [p for p in model.parameters() if p.ndim != 2], "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    rng = np.random.default_rng(args.seed)
    general = None
    if args.general:
        general = Blocks([Path(p) for p in args.general.split(",")], min(2048, context))
        log_general = {"files": args.general, "blocks": len(general), "ratio": args.general_ratio}
    val_groups = batches(val_rows, args.budget)
    per_epoch = math.ceil(len(train_rows) / args.rows_per_step)
    steps = per_epoch * args.epochs
    warmup = max(1, min(30, steps // 10))
    log = {"limit": limit, "context": context, "rope_theta": theta, "yarn": yarn,
           "train_rows": len(train_rows), "val_rows": len(val_rows), "steps": steps,
           "lr": args.lr, "history": []}
    if general is not None:
        log["general"] = log_general
    best = float("inf") if args.max_steps else evaluate(model, val_rows, val_groups, device)
    log["history"].append({"step": 0, "val": best})
    print("step 0 val", round(best, 4), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    step, t0 = 0, time.time()
    for _ in range(args.epochs):
        perm = rng.permutation(len(train_rows))
        for s in range(per_epoch):
            chunk = perm[s * args.rows_per_step:(s + 1) * args.rows_per_step]
            sub = [train_rows[i] for i in chunk]
            groups = batches(sub, args.budget)
            total = sum(sum(x != -100 for x in r["labels"][1:]) for r in sub)
            plain = None
            if general is not None:
                # General Turkish text keeps the base model's language skill; its targets
                # are counted like supervised tokens, at about `general_ratio` of them.
                n = max(1, round(args.general_ratio * total / general.width))
                plain = torch.from_numpy(general[rng.integers(0, len(general), n)]).long().to(device)
                total += plain[:, 1:].numel()
            step += 1
            for g in opt.param_groups:
                g["lr"] = rate(step, steps, args.lr, warmup)
            opt.zero_grad(set_to_none=True)
            seen = 0.0
            for idx in groups:
                loss, _ = summed_loss(model, *tensors(sub, idx, device))
                (loss / total).backward()
                seen += loss.item()
            if plain is not None:
                for x in plain.split(max(1, args.budget // general.width)):
                    loss, _ = summed_loss(model, x[:, :-1], x[:, 1:])
                    (loss / total).backward()
                    seen += loss.item()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            entry = {"step": step, "train": seen / total, "grad": grad.item(),
                     "tokens": sum(len(r["input_ids"]) for r in sub), "s": round(time.time() - t0, 1)}
            if step % args.eval_every == 0 or step == steps:
                entry["val"] = evaluate(model, val_rows, val_groups, device)
                if entry["val"] < best:
                    best = entry["val"]
                    export(model.state_dict(), step, 0, args.out / "best", prof, context, theta, yarn)
            log["history"].append(entry)
            print(json.dumps(entry), flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break
    log["best_val"] = best
    (args.out / "sft-log.json").write_text(json.dumps(log, indent=1))
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("init", type=Path, help="Exported base model folder")
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--yarn", type=float, help="YaRN factor for contexts past 2048")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--rows-per-step", type=int, default=32)
    ap.add_argument("--budget", type=int, default=16384, help="Padded tokens per micro-batch")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=73)
    ap.add_argument("--max-steps", type=int, help="Stop early (speed and memory checks); skips the step-0 evaluation")
    ap.add_argument("--general", help="Comma-separated Örgü token files (.bin/.val) of plain text")
    ap.add_argument("--general-ratio", type=float, default=1.0,
                    help="General-text targets per supervised target in each step")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
