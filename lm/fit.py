import argparse
import json
import math
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from net import GPT


def fit(key, seed, steps, batch, ctx, lr, layers, tag):
    run = Path("lm/runs") / f"{tag}-{key}-{seed}"
    run.mkdir(exist_ok=True)
    config = locals().copy()
    config.pop("run")
    stream = np.memmap(f"lm/cache/{key}.bin", dtype=np.uint16, mode="r")
    assert steps * batch * ctx < len(stream)
    mx.random.seed(seed)
    model = GPT(layers=layers)
    config["params"] = model.size()
    print(config, flush=True)
    (run / "config.json").write_text(json.dumps(config, indent=2))
    warm = min(200, max(2, steps // 12))
    sched = optim.join_schedules(
        [
            optim.linear_schedule(lr * 0.08, lr, warm),
            optim.cosine_decay(lr, steps - warm, lr * 0.1),
        ],
        [warm],
    )
    opt = optim.AdamW(learning_rate=sched, betas=[0.9, 0.95], weight_decay=0.1)
    opt.init(model.trainable_parameters())
    state = [model.state, opt.state]
    mx.eval(state)

    def loss_fn(m, data):
        logits = m(data[:, :-1])
        return mx.fast.cross_entropy(logits, data[:, 1:]).astype(mx.float32).mean()

    value_grad = nn.value_and_grad(model, loss_fn)

    @partial(mx.compile, inputs=state, outputs=state)
    def step(data):
        loss, grads = value_grad(model, data)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss, norm

    start = time.monotonic()
    n = ctx * batch
    metrics = []
    with open(run / "log.jsonl", "w") as f:
        for i in range(steps):
            j = i * n
            data = mx.array(np.array(stream[j : j + n + 1], dtype=np.int32))
            data = mx.stack([data[k : k + ctx + 1] for k in range(0, n, ctx)])
            loss, norm = step(data)
            mx.eval(state, loss, norm)
            metrics.append(loss.item())
            if (i + 1) % 50 == 0 or i in (0, 9, steps - 1):
                dt = time.monotonic() - start
                row = dict(
                    step=i + 1,
                    nll=float(np.mean(metrics)),
                    norm=norm.item(),
                    sec=round(dt, 2),
                    tps=round((i + 1) * n / dt),
                )
                assert math.isfinite(row["nll"])
                print(key, row, flush=True)
                print(json.dumps(row), file=f, flush=True)
                metrics = []
            if (i + 1) % 1000 == 0 or i + 1 == steps:
                model.save_weights(str(run / "save.safetensors"))
                (run / "save.safetensors").replace(run / "model.safetensors")
                (run / "step").write_text(str(i + 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key")
    for k, v in dict(
        steps=1500, seed=42, batch=16, ctx=256, lr=0.003, layers=5, tag="pilot"
    ).items():
        p.add_argument("--" + k, type=type(v), default=v)
    fit(**vars(p.parse_args()))
