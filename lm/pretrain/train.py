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
import torch
from export import export
from mix import load_mix, require, runtime_digest, verify_smoke
from model import setup, strip_rope
from profiles import (
    BLOCKS_PER_STEP,
    N,
    ROPE_THETA,
    T,
    YARN,
    decay_rate,
    extra_validation,
    learning_rate,
    selected,
    training_steps,
)
from shards import Blocks
from warm import load_init

root = Path("data/orgu-v2/work")
size, cfg = selected()
target = os.environ.get("TARGET_TOKENS")
legacy = size == "405m" and target is None
run = Path("data/orgu405" if legacy else f"data/orgu-{size}")
mix = os.environ.get("ORGU_MIX")
pin = os.environ.get("ORGU_MIX_SHA256")
if mix or pin:
    require(
        mix and pin and size == "1b",
        "Pinned mixes require ORGU_SIZE=1b and both mix settings",
    )
    require(
        len(pin) == 64 and all(x in "0123456789abcdef" for x in pin), "Invalid mix pin"
    )
    run = Path(f"data/orgu-1b-{pin[:16]}")
run.mkdir(parents=True, exist_ok=True)
lock = (run / "lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
checkpoint = run / "latest.pt"
stop = False


def request_stop(*_):
    global stop
    stop = True


signal.signal(signal.SIGTERM, request_stop)
signal.signal(signal.SIGINT, request_stop)

B = int(os.environ.get("ORGU_MICRO_BATCH", max(1, cfg.micro_batch * 2048 // T)))
require(B > 0 and BLOCKS_PER_STEP % B == 0, f"ORGU_MICRO_BATCH must divide {BLOCKS_PER_STEP}")
init = os.environ.get("ORGU_INIT")
lr_start = os.environ.get("ORGU_LR_START")
lr_start = float(lr_start) if lr_start else None
require(lr_start is None or init, "ORGU_LR_START requires ORGU_INIT")
require(lr_start is None or (math.isfinite(lr_start) and lr_start > 0), "Invalid ORGU_LR_START")
extras = extra_validation(os.environ.get("ORGU_EXTRA_VAL"))
A = BLOCKS_PER_STEP // B
price = float(os.environ["GPU_PRICE"])
budget = float(os.environ.get("GPU_BUDGET", "100"))
if not math.isfinite(price) or price < 0 or not math.isfinite(budget) or budget <= 0:
    raise ValueError("Invalid GPU_PRICE or GPU_BUDGET")
start = float(Path("start").read_text()) if price else time.time()
deadline = float(os.environ["END_EPOCH"])
if price:
    deadline = min(deadline, start + budget / price * 3600 - 300)
if not math.isfinite(deadline) or deadline <= time.time():
    raise ValueError("Training deadline already passed or invalid")
sha = hashlib.sha256(Path("models/orgu88-v2.json").read_bytes()).hexdigest()
assert sha == "5f0fee6447d16ba9379afa3c416711742dab283376595cb4f7798a4f69eb4c14"
if mix:
    result = json.loads(Path(os.environ["ORGU_SMOKE_RECEIPT"]).read_text())
    verify_smoke(
        result,
        pin,
        str(torch.__version__),
        torch.version.cuda,
        torch.cuda.get_device_name(),
    )
    roots = {
        "bilge": Path(os.environ.get("ORGU_BILGE", root)),
        "web": Path("data/blend/web-v1"),
        "extra": Path("data/blend/web-extra-v1"),
    }
    blocks, vb = load_mix(Path(mix), roots, pin)
    count = len(blocks) * T + 1
else:
    count = json.loads((root / "packed.json").read_text())["tokens"]
    blocks = Blocks([root / f"{i:03d}.bin" for i in range(145)], T)
    assert blocks.offsets[-1] == count
    vb = Blocks([root / f"{i:03d}.val" for i in range(145)], T)
steps = training_steps(count, int(target) if target is not None else None)
plan = None if legacy else {"steps": steps, "peak_lr": cfg.peak_lr, "batch": B}
if (T, ROPE_THETA, YARN) != (2048, 10000.0, None):
    require(not legacy, "Long context requires a planned run")
    plan["context"], plan["rope_theta"], plan["yarn"] = T, ROPE_THETA, YARN
require(not (legacy and init), "ORGU_INIT requires a planned run")
if init:
    require(not Path(init).resolve().is_relative_to(run.resolve()), "ORGU_INIT must be another run")
    plan["init"] = str(init)
    if lr_start:
        plan["lr_start"] = lr_start
if mix:
    plan["mix_sha256"] = pin
    plan["runtime_sha256"] = runtime_digest()
    require(time.time() < deadline and not stop, "Deadline reached during input checks")
require(len(vb) >= 128, f"Validation has {len(vb)} blocks of {T}; need 128")
order = np.random.default_rng(73).permutation(len(blocks))
test = (
    torch.from_numpy(vb[np.random.default_rng(81).choice(len(vb), 128, replace=False)])
    .cuda()
    .long()
)
extra_tests = {}
for name, path in extras:
    eb = Blocks([Path(path)], 2048)  # short-range check, comparable across contexts
    pick = np.random.default_rng(81).choice(len(eb), min(64, len(eb)), replace=False)
    extra_tests[name] = torch.from_numpy(eb[np.sort(pick)]).cuda().long()
print(
    "size",
    size,
    "targets",
    steps * N,
    "steps",
    steps,
    "start",
    start,
    "deadline",
    deadline,
)
m, opt = setup()
done = 0
if checkpoint.exists():
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert (state["tokens"], state["sha"], state["N"]) == (count, sha, N)
    if state.get("size", "405m") != size or state.get("plan") != plan:
        raise ValueError("Resume requires the same model and training plan")
    m.load_state_dict(strip_rope(state["model"]))
    opt.load_state_dict(state["optimizer"])
    done = state["step"]
    del state
    print("resumed", done)
elif init:
    print("init", json.dumps(load_init(init, m, opt, size, sha, N)))
require(os.environ.get("ORGU_COMPILE") is None, "ORGU_COMPILE produced non-finite gradients with Liger kernels; removed")


@torch.no_grad()
def loss_on(data):
    with torch.autocast("cuda", torch.bfloat16):
        return torch.stack([m(x[:, :-1], x[:, 1:]) for x in data.split(B)]).mean().item()


def evaluate():
    if extra_tests:
        print("validation_extra", json.dumps({k: round(loss_on(v), 5) for k, v in extra_tests.items()}))
    return loss_on(test)


def save(step):
    tmp = checkpoint.with_suffix(".tmp")
    torch.save(
        {
            "size": size,
            "plan": plan,
            "step": step,
            "model": m.state_dict(),
            "optimizer": opt.state_dict(),
            "tokens": count,
            "sha": sha,
            "N": N,
        },
        tmp,
    )
    with tmp.open("rb") as saved:
        os.fsync(saved.fileno())
    if checkpoint.exists():
        prev = run / "previous.pt"
        prev.unlink(missing_ok=True)
        os.link(checkpoint, prev)
    os.replace(tmp, checkpoint)
    print("saved", step)


print("validation", done, evaluate())
if legacy:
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
            export(m.state_dict(), step - 1, (step - 1) * N, run / "base", cfg)
        print("paused", step - 1)
        break
    if legacy:
        fraction = max(0.0, (time.time() - origin) / (deadline - origin))
        lr = (
            cfg.peak_lr
            * min(step / 300, 1.0)
            * (0.55 + 0.45 * math.cos(math.pi * max(0.0, fraction - 0.35) / 0.65))
        )
    elif lr_start:
        lr = decay_rate(step, steps, lr_start)
    else:
        lr = learning_rate(step, steps, cfg.peak_lr)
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
        export(m.state_dict(), step, step * N, run / "base", cfg)
        t = time.monotonic()
else:
    print("completed", steps)
