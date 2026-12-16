"""Single GPU, one pass over globally shuffled 2048-token blocks."""

import fcntl
import hashlib
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
from export import export
from model import T, setup, torch
from shards import Blocks

root = Path("data/orgu-v2/work")
run = Path("data/orgu405")
run.mkdir(exist_ok=True)
lock = (run / "lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
checkpoint = run / "latest.pt"
stop = False


def request_stop(*_):
    global stop
    stop = True


signal.signal(signal.SIGTERM, request_stop)
signal.signal(signal.SIGINT, request_stop)

B = 8
A = 8
N = B * A * T
price = float(os.environ["GPU_PRICE"])
budget = float(os.environ.get("GPU_BUDGET", "100"))
start = float(Path("start").read_text())
deadline = min(float(os.environ["END_EPOCH"]), start + budget / price * 3600 - 300)
sha = hashlib.sha256(Path("models/orgu88-v2.json").read_bytes()).hexdigest()
assert sha == "5f0fee6447d16ba9379afa3c416711742dab283376595cb4f7798a4f69eb4c14"
count = json.loads((root / "packed.json").read_text())["tokens"]
blocks = Blocks([root / f"{i:03d}.bin" for i in range(145)], T)
assert blocks.offsets[-1] == count
order = np.random.default_rng(73).permutation(len(blocks))
steps = len(order) // (A * B)
vb = Blocks([root / f"{i:03d}.val" for i in range(145)], T)
test = (
    torch.from_numpy(vb[np.random.default_rng(81).choice(len(vb), 128, replace=False)])
    .cuda()
    .long()
)
print("targets", steps * N, "steps", steps, "start", start, "deadline", deadline)
m, opt = setup()
done = 0
if checkpoint.exists():
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert (state["tokens"], state["sha"], state["N"]) == (count, sha, N)
    m.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    done = state["step"]
    del state
    print("resumed", done)


@torch.no_grad()
def evaluate():
    with torch.autocast("cuda", torch.bfloat16):
        return (
            torch.stack([m(x[:, :-1], x[:, 1:]) for x in test.split(B)]).mean().item()
        )


def save(step):
    tmp = checkpoint.with_suffix(".tmp")
    torch.save(
        {
            "step": step,
            "model": m.state_dict(),
            "optimizer": opt.state_dict(),
            "tokens": count,
            "sha": sha,
            "N": N,
        },
        tmp,
    )
    if checkpoint.exists():
        prev = run / "previous.pt"
        prev.unlink(missing_ok=True)
        os.link(checkpoint, prev)
    os.replace(tmp, checkpoint)
    print("saved", step)


print("validation", done, evaluate())
schedule = run / "schedule"
if not schedule.exists():
    schedule.write_text(str(time.time()))
origin = float(schedule.read_text())
assert deadline > origin

t = time.monotonic()
since = done
losses = []
for step in range(done + 1, steps + 1):
    if time.time() >= deadline or stop:
        if step - 1 > done:
            print("validation", step - 1, evaluate())
            save(step - 1)
            export(m.state_dict(), step - 1, (step - 1) * N, run / "base")
        print("paused", step - 1)
        break
    warmup = 300
    fraction = max(0.0, (time.time() - origin) / (deadline - origin))
    lr = (
        4e-4
        * min(step / warmup, 1.0)
        * (0.55 + 0.45 * math.cos(math.pi * max(0.0, fraction - 0.35) / 0.65))
    )
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    ids = order[(step - 1) * B * A : step * B * A]
    batch = torch.from_numpy(blocks[ids]).cuda().long()
    for x in batch.split(B):
        with torch.autocast("cuda", torch.bfloat16):
            loss = m(x[:, :-1], x[:, 1:])
        (loss / A).backward()
        losses.append(loss.detach())
    grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    if step == done + 1 or step % 10 == 0 or step == steps:
        avg = torch.stack(losses).mean().item()
        assert math.isfinite(avg)
        rate = (step - since) * N / (time.monotonic() - t)
        print(
            json.dumps(
                {
                    "step": step,
                    "tokens": step * N,
                    "loss": round(avg, 5),
                    "grad": round(grad.item(), 3),
                    "lr": lr,
                    "tok_s": round(rate),
                    "peak_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    "hours_left": round((deadline - time.time()) / 3600, 2),
                    "gpu_usd": round((time.time() - start) * price / 3600, 3),
                }
            )
        )
        losses = []
        t = time.monotonic()
        since = step
    if step in (10, 100, steps) or step % 500 == 0:
        print("validation", step, evaluate())
        save(step)
        export(m.state_dict(), step, step * N, run / "base")
        t = time.monotonic()
else:
    print("completed", steps)
