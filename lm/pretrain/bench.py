"""Time full optimizer steps on synthetic data with the actual accumulation count."""

import argparse
import math
import time

import torch
from model import setup
from profiles import BLOCKS_PER_STEP, N, T, V, selected

parser = argparse.ArgumentParser()
parser.add_argument("--hours", type=float, help="Net hours allocated to training steps")
args = parser.parse_args()
if args.hours is not None and (not math.isfinite(args.hours) or args.hours <= 0):
    parser.error("--hours must be positive")
name, cfg = selected()
batch = cfg.micro_batch
accum = BLOCKS_PER_STEP // batch
m, opt = setup()
x = torch.randint(V, (BLOCKS_PER_STEP, T + 1), device="cuda")
warmup, timed = 2, 5
for step in range(warmup + timed):
    if step == warmup:
        torch.cuda.synchronize()
        start = time.monotonic()
    opt.zero_grad(set_to_none=True)
    for chunk in x.split(batch):
        with torch.autocast("cuda", torch.bfloat16):
            loss = m(chunk[:, :-1], chunk[:, 1:])
        (loss / accum).backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
    opt.step()
torch.cuda.synchronize()
rate = timed * N / (time.monotonic() - start)
print(
    name,
    "micro_batch",
    batch,
    "accum",
    accum,
    "tok/s",
    round(rate),
    "peak_GB",
    round(torch.cuda.max_memory_allocated() / 1e9, 2),
)
if args.hours is not None:
    limit = int(args.hours * 3600 * rate / N) * N
    print(
        "Estimated token capacity excluding validation, checkpoints and data loading:",
        limit,
    )
