"""Disposable local resume check. Full GPU check requires explicit --cuda and ORGU_SIZE=1b."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from mix import load_mix, runtime_digest, verify_smoke
from model import Model, setup
from profiles import BLOCKS_PER_STEP, ROPE_THETA, YARN, Profile, T, selected
from shards import Blocks


def check(path, scratch, cuda, pin=None):
    if cuda:
        if selected()[0] != "1b" or not torch.cuda.is_bf16_supported():
            raise ValueError("CUDA BF16 and ORGU_SIZE=1b required")
        device, steps, size, width, micro = (
            "cuda",
            10,
            BLOCKS_PER_STEP,
            T,
            int(os.environ.get("ORGU_MICRO_BATCH", max(1, selected()[1].micro_batch * 2048 // T))),
        )
    else:
        torch.set_num_threads(2)
        device, steps, size, width, micro = "cpu", 2, 2, 32, 1
    torch.manual_seed(73)
    vb = None
    if pin:
        roots = {
            "web": Path("data/blend/web-v1"),
            "extra": Path("data/blend/web-extra-v1"),
            "bilge": Path(os.getenv("ORGU_BILGE", "data/orgu-v2/work")),
        }
        blocks, vb = load_mix(path, roots, pin, preview=not cuda)
    else:
        blocks = Blocks([path], T)
    order = np.random.default_rng(73).permutation(len(blocks))
    if len(order) < size * (steps + 1):
        raise ValueError("Insufficient blocks")

    def create():
        if cuda:
            return setup()
        model = Model(Profile(128, 320, 2, 1, 1, 3e-4))
        return model, torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95))

    def advance(model, opt, step):
        batch = (
            torch.from_numpy(
                blocks[order[step * size : (step + 1) * size]][:, : width + 1]
            )
            .to(device)
            .long()
        )
        opt.zero_grad(set_to_none=True)
        losses = []
        for x in batch.split(micro):
            with torch.autocast("cuda", torch.bfloat16) if cuda else nullcontext():
                loss = model(x[:, :-1], x[:, 1:]) / (size // micro)
            loss.backward()
            losses.append(loss.detach())
        grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1, error_if_nonfinite=True
        )
        opt.step()
        return torch.stack([sum(losses), grad]).float().cpu()

    m, opt = create()
    for i in range(steps):
        if i == 1:
            start = time.monotonic()
        advance(m, opt, i)
        if cuda:
            print("smoke step", i + 1, flush=True)
    rate = (steps - 1) * size * width / (time.monotonic() - start)
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        d = Path(d)
        tmp, path = d / "latest.tmp", d / "latest.pt"
        start = time.monotonic()
        with tmp.open("wb") as f:
            torch.save(
                {"model": m.state_dict(), "optimizer": opt.state_dict(), "step": steps},
                f,
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        os.link(path, d / "previous.pt")
        write_s = time.monotonic() - start
        expected = advance(m, opt, steps)
        proof = m.emb.weight[:16].detach().cpu().clone()
        del m, opt
        m, opt = create()
        start = time.monotonic()
        state = torch.load(path, map_location="cpu", weights_only=True)
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        read_s = time.monotonic() - start
        step = state["step"]
        del state
        result = advance(m, opt, step)
        tol = 1e-3 if cuda else 0
        torch.testing.assert_close(result, expected, rtol=tol, atol=tol)
        torch.testing.assert_close(
            m.emb.weight[:16].detach().cpu(), proof, rtol=tol, atol=tol
        )
        validation_loss = None
        if vb is not None:
            ids = np.random.default_rng(81).choice(len(vb), 128, replace=False)[:micro]
            x = torch.from_numpy(vb[ids][:, : width + 1]).to(device).long()
            with (
                torch.no_grad(),
                torch.autocast("cuda", torch.bfloat16) if cuda else nullcontext(),
            ):
                value = m(x[:, :-1], x[:, 1:])
                if not torch.isfinite(value):
                    raise ValueError("Non-finite validation loss")
                validation_loss = value.item()
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        report = {
            "device": device,
            "mix_sha256": pin,
            "validation_loss": validation_loss,
            "parameters": sum(p.numel() for p in m.parameters()),
            "step": step,
            "resumed_loss": result[0].item(),
            "grad": result[1].item(),
            "tolerance": tol,
            "checkpoint_bytes": path.stat().st_size,
            "sha256": sha,
            "write_s": write_s,
            "read_s": read_s,
            "tokens_per_second": rate,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated() if cuda else None,
            "runtime_sha256": runtime_digest(),
            "hardware": torch.cuda.get_device_name() if cuda else "cpu",
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "context": [T, ROPE_THETA, YARN],
        }
        print(json.dumps(report, indent=2, allow_nan=False))
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--pin", help="Use a pinned mix directory as input")
    parser.add_argument("--receipt", type=Path, help="New CUDA smoke result path")
    args = parser.parse_args()
    if args.receipt and (not args.cuda or not args.pin or args.receipt.exists()):
        parser.error("Receipts require a pinned CUDA run and a fresh output path")
    result = check(args.path, args.scratch, args.cuda, args.pin)
    if args.receipt:
        verify_smoke(
            result,
            args.pin,
            str(torch.__version__),
            torch.version.cuda,
            torch.cuda.get_device_name(),
        )
        with args.receipt.open("x") as f:
            f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
