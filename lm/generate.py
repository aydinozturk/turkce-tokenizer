import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from evaluate import restore
from memory import from_config, mix


def complete(
    model,
    t,
    prompt,
    ctx,
    count=64,
    temperature=0.7,
    k=30,
    seed=42,
    mem=None,
    setting=None,
):
    mx.random.seed(seed)
    ids = [t.bos] + t.enc(prompt)
    start = len(ids)
    for _ in range(count):
        scores = model(mx.array([ids[-ctx:]]), last=True)[0, 0].astype(mx.float32)
        if mem is not None:
            hist = mem.hist(ids, scores.size)
            prob = mix(np.array(mx.softmax(scores)), hist.sum(1), hist, **setting)
            scores = mx.log(mx.array(prob.astype(np.float32)))
        if t.key in ("ek88", "orgu88", "bilge"):
            # Bilge reserves IDs 0..255. Only EOS can be generated.
            scores[2:256] = -float("inf")
        else:
            scores = scores[: t.eos + 1]
        scores[t.bos] = -float("inf")
        if t.key == "bonur":
            scores[0] = -float("inf")
        if t.key == "trend":
            scores[:3] = -float("inf")
        if temperature:
            if k:
                scores = mx.where(scores < mx.sort(scores)[-k], -float("inf"), scores)
            nxt = mx.random.categorical(scores / temperature).item()
        else:
            nxt = mx.argmax(scores).item()
        if nxt == t.eos:
            break
        ids.append(nxt)
    return t.dec(ids[1:]) if len(ids) > start else prompt


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("prompt", nargs="+")
    p.add_argument("--memory", action="store_true")
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--count", type=int, default=64)
    args = p.parse_args()
    model, t, cfg = restore(args.run)
    mem = from_config(cfg) if args.memory else None
    setting = (
        json.loads((Path(args.run) / "memory.json").read_text())
        if args.memory
        else None
    )
    for s in args.prompt:
        print(
            complete(
                model,
                t,
                s,
                cfg["ctx"],
                args.count,
                args.temp,
                seed=args.seed,
                mem=mem,
                setting=setting,
            )
        )
