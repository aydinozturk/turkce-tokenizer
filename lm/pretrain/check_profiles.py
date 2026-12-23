"""Offline shape, schedule, CPU loss and Hugging Face export checks."""

import math
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from export import export
from model import Model
from profiles import (
    BLOCKS_PER_STEP,
    PROFILES,
    N,
    Profile,
    learning_rate,
    training_steps,
)
from transformers import AutoModelForCausalLM

from orgu import Orgu88V2


def check_sizes():
    expected = {
        "405m": 405387520,
        "1b": 1082083328,
        "1.5b": 1530906624,
        "3b": 2945946624,
    }
    with torch.device("meta"):
        for name, cfg in PROFILES.items():
            assert cfg.heads % cfg.kv_heads == 0
            assert BLOCKS_PER_STEP % cfg.micro_batch == 0
            count = sum(p.numel() for p in Model(cfg).parameters())
            assert count == cfg.parameters == expected[name]
            print(name, count)


def check_plan():
    count = 9138586365
    assert training_steps(count) == 69721
    assert training_steps(count, 5_000_000_000) == 38146
    assert training_steps(3 * N) == 2
    for invalid in (N - 1, count + 1):
        try:
            training_steps(count, invalid)
        except ValueError:
            continue
        raise AssertionError("Invalid target accepted")
    peak = PROFILES["1b"].peak_lr
    assert learning_rate(300, 10000, peak) == peak
    assert learning_rate(3500, 10000, peak) == peak
    assert math.isclose(learning_rate(10000, 10000, peak), peak * 0.1)


def check_export():
    torch.set_num_threads(4)
    torch.manual_seed(73)
    cfg = Profile(128, 320, 2, 1, 1, 3e-4)
    model = Model(cfg)
    tok = Orgu88V2()
    ids = torch.tensor(
        [[tok.bos, *tok.encode("Türkçe bir model eğitiyoruz."), tok.eos]]
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.peak_lr)
    loss = model(ids[:, :-1], ids[:, 1:])
    with torch.no_grad():
        scores = torch.stack([model(ids[:, :i]) for i in range(1, ids.shape[1])], dim=1)
        torch.testing.assert_close(loss, F.cross_entropy(scores[0], ids[0, 1:]))
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    opt.step()
    with tempfile.TemporaryDirectory() as folder, torch.no_grad():
        export(model.state_dict(), 1, ids.numel() - 1, Path(folder), cfg)
        hf = AutoModelForCausalLM.from_pretrained(
            folder, local_files_only=True, dtype=torch.float32
        )
        assert hf.lm_head.weight is hf.model.embed_tokens.weight
        assert (
            hf.config.vocab_size,
            hf.config.bos_token_id,
            hf.config.eos_token_id,
            hf.config.pad_token_id,
        ) == (tok.vocab_size, tok.bos, tok.eos, tok.pad)
        # Match the exported weights' rounding. The training RoPE table is BF16.
        for p in model.parameters():
            p.copy_(p.bfloat16())
        torch.testing.assert_close(
            model(ids), hf(ids).logits[:, -1], atol=1e-3, rtol=1e-3
        )


if __name__ == "__main__":
    check_sizes()
    check_plan()
    check_export()
    print("Profiles, training plan, causal loss and BF16 export OK")
