"""CPU checks for continuation: decay schedule, extra validation spec and warm start."""

import math
import tempfile
import unittest
from pathlib import Path

import torch
from model import Model
from profiles import N, Profile, decay_rate, extra_validation
from warm import load_init

SHA = "0" * 64


def tiny():
    torch.manual_seed(73)
    model = Model(Profile(128, 320, 2, 1, 1, 3e-4))
    groups = [
        {"params": [p for p in model.parameters() if p.ndim == d], "weight_decay": w}
        for d, w in ((1, 0.0), (2, 0.1))
    ]
    return model, torch.optim.AdamW(groups, lr=1e-4, betas=(0.9, 0.95))


def step(model, opt, x, lr):
    for g in opt.param_groups:
        g["lr"] = lr
    opt.zero_grad(set_to_none=True)
    loss = model(x[:, :-1], x[:, 1:])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.detach()


class Continue(unittest.TestCase):
    def test_decay(self):
        steps, start = 15259, 3e-5
        rates = [decay_rate(s, steps, start) for s in range(1, steps + 1)]
        self.assertEqual(rates[0], start)
        self.assertTrue(math.isclose(rates[-1], start / steps))
        self.assertTrue(all(a > b for a, b in zip(rates, rates[1:])))
        for bad in ((0, steps, start), (steps + 1, steps, start), (1, steps, 0.0)):
            with self.assertRaises(ValueError):
                decay_rate(*bad)

    def test_extra_spec(self):
        self.assertEqual(extra_validation(None), [])
        self.assertEqual(
            extra_validation("web=a.val,wiki=b.val"), [("web", "a.val"), ("wiki", "b.val")]
        )
        for bad in ("web", "=a", "x-y=a", "web=a,web=b", "web="):
            with self.assertRaises(ValueError):
                extra_validation(bad)

    def test_warm_start_matches_uninterrupted(self):
        torch.set_num_threads(2)
        g = torch.Generator().manual_seed(5)
        xs = [torch.randint(0, 88000, (2, 33), generator=g) for _ in range(3)]
        a, oa = tiny()
        step(a, oa, xs[0], 1e-3)
        step(a, oa, xs[1], 1e-3)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "latest.pt"
            torch.save(
                {
                    "size": "1b",
                    "plan": {"steps": 2},
                    "step": 2,
                    "model": a.state_dict(),
                    "optimizer": oa.state_dict(),
                    "tokens": 123,
                    "sha": SHA,
                    "N": N,
                },
                path,
            )
            b, ob = tiny()
            record = load_init(path, b, ob, "1b", SHA, N)
            self.assertEqual(record["step"], 2)
            self.assertEqual(record["tokens_seen"], 2 * N)
            # AdamW moments came along: the next update is identical.
            expected = step(a, oa, xs[2], 3e-5)
            got = step(b, ob, xs[2], 3e-5)
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
            for p, q in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
            c, oc = tiny()
            for args in (("405m", SHA, N), ("1b", "1" * 64, N), ("1b", SHA, N + 1)):
                with self.assertRaises(ValueError):
                    load_init(path, c, oc, *args)

    def test_pilot_validation_files(self):
        root = Path(__file__).resolve().parents[2] / "data/blend/pilot"
        names = ["Cosmos", "FineWeb2-HQ", "Mogan", "Wiki-Tr-Plus"]
        if not all((root / f"{n}.val").exists() for n in names):
            self.skipTest("pilot validation files are not present")
        from shards import Blocks

        for n in names:
            blocks = Blocks([root / f"{n}.val"], 2048)  # train.py reads these at 2048
            self.assertGreaterEqual(len(blocks), 15, n)


if __name__ == "__main__":
    unittest.main()
