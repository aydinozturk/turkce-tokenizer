"""CPU checks for context extension: warm start across context lengths and HF parity past 2048."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from export import export
from model import Model, rope_tables
from profiles import N, Profile
from warm import load_init

SHA = "0" * 64
CFG = Profile(128, 320, 2, 1, 1, 3e-4)


def build(context, theta, yarn=None):
    torch.manual_seed(11)
    model = Model(CFG, context, theta, yarn)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    return model, opt


class Context(unittest.TestCase):
    def test_tables(self):
        cos, sin = rope_tables(4096, 5e5)
        self.assertEqual(cos.shape, (4096, 32))
        a, _ = rope_tables(2048, 1e4)
        b, _ = rope_tables(8192, 1e4)
        torch.testing.assert_close(a, b[:2048], rtol=0, atol=0)

    def test_tables_not_saved(self):
        model, _ = build(256, 1e4)
        self.assertNotIn("cos", model.state_dict())

    def test_old_checkpoint_into_longer_context(self):
        short, opt = build(64, 1e4)
        x = torch.randint(0, 88000, (1, 65))
        short(x[:, :-1], x[:, 1:]).backward()
        opt.step()
        state = dict(short.state_dict())
        # Checkpoints written before this change kept the 2048-long tables.
        state["cos"], state["sin"] = rope_tables(64, 1e4)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "latest.pt"
            torch.save(
                {"size": "1b", "step": 7, "model": state, "optimizer": opt.state_dict(),
                 "sha": SHA, "N": N},
                path,
            )
            long, lopt = build(512, 5e5)
            load_init(path, long, lopt, "1b", SHA, N)
        for (k, p), q in zip(short.named_parameters(), long.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0, msg=k)
        self.assertEqual(long.cos.shape[0], 512)
        y = torch.randint(0, 88000, (1, 400))
        long(y[:, :-1], y[:, 1:]).backward()  # runs past the old length

    def test_export_matches_transformers_past_2048(self):
        for theta, yarn in ((5e5, None), (1e4, 4.0), (1e4, 8.0)):
            with self.subTest(theta=theta, yarn=yarn):
                self.check_export(3072, theta, yarn)

    def check_export(self, context, theta, yarn):
        try:
            from transformers import LlamaForCausalLM
        except ImportError:
            self.skipTest("transformers is not installed")
        torch.set_num_threads(4)
        model, _ = build(context, theta, yarn)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        with tempfile.TemporaryDirectory() as d:
            export(model.state_dict(), 1, N, Path(d), CFG, context, theta, yarn)
            cfg = json.loads((Path(d) / "config.json").read_text())
            self.assertEqual((cfg["max_position_embeddings"], cfg["rope_theta"]), (context, theta))
            self.assertEqual(cfg.get("rope_scaling", {}).get("factor"), yarn)
            hf = LlamaForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
        # Rotation tables decide long-range behaviour; tiny random logits barely show them.
        pos = torch.arange(context)[None]
        hcos, hsin = hf.model.rotary_emb(torch.zeros(1, dtype=torch.float32), pos)
        torch.testing.assert_close(torch.cat([model.cos] * 2, -1).float(), hcos[0], rtol=0, atol=8e-3)
        torch.testing.assert_close(torch.cat([model.sin] * 2, -1).float(), hsin[0], rtol=0, atol=8e-3)
        model = model.float().eval()
        ids = torch.randint(0, 88000, (1, 2600))
        with torch.no_grad():
            ours = model(ids)  # last position only
            theirs = hf(ids).logits[:, -1]
        # Our tables are bfloat16 (as in training); allow for that rounding.
        torch.testing.assert_close(ours, theirs, rtol=0, atol=5e-2)

    def test_yarn_changes_only_low_frequencies(self):
        plain, _ = rope_tables(4096, 1e4)
        cos, _ = rope_tables(4096, 1e4, 8.0)
        scale = 0.1 * math.log(8.0) + 1.0
        # The fastest-rotating dimension is untouched apart from the attention scale.
        torch.testing.assert_close(cos[:, 0].float(), plain[:, 0].float() * scale, rtol=0, atol=1e-2)
        self.assertGreater((cos[:, -1].float() - plain[:, -1].float() * scale).abs().max(), 0.1)


if __name__ == "__main__":
    unittest.main()
