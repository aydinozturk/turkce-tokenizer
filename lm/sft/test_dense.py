"""CPU checks for dense SFT: masking, padding invariance and a tiny overfit run."""

import argparse
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from dense import batches, summed_loss, tensors, train
from export import export
from model import Model
from profiles import N, Profile

CFG = Profile(128, 320, 2, 1, 1, 3e-4)


def rows(n, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        length = 12 + 5 * (i % 4)
        ids = [87997] + torch.randint(0, 500, (length - 1,), generator=g).tolist()
        labels = [-100] * length
        for t in range(length - 4, length):  # last tokens are the "assistant" turn
            labels[t] = ids[t]
        out.append({"input_ids": ids, "labels": labels})
    return out


class Dense(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        torch.set_num_threads(2)
        self.model = Model(CFG, 64, 1e4)

    def test_padding_and_masking(self):
        data = rows(6, 1)
        together, n = summed_loss(self.model, *tensors(data, list(range(6)), "cpu"))
        alone = sum(summed_loss(self.model, *tensors(data, [i], "cpu"))[0] for i in range(6))
        torch.testing.assert_close(together, alone, rtol=1e-4, atol=1e-4)
        self.assertEqual(n, 6 * 4)
        # Reference: next-token loss only where the label is an assistant token.
        ids = torch.tensor([data[0]["input_ids"]])
        logits = torch.nn.functional.linear(
            torch.nn.functional.rms_norm(self.hidden(ids), (128,), self.model.final, 1e-5),
            self.model.emb.weight,
        )[0, :-1]
        lab = torch.tensor(data[0]["labels"][1:])
        keep = lab != -100
        ref = torch.nn.functional.cross_entropy(logits[keep], lab[keep], reduction="sum")
        got, _ = summed_loss(self.model, *tensors(data, [0], "cpu"))
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    def hidden(self, ids):
        x = self.model.emb(ids)
        t = ids.size(1)
        for layer in self.model.layers:
            x = layer(x, self.model.cos[:t], self.model.sin[:t])
        return x

    def test_batches_respect_budget(self):
        data = rows(20, 2)
        groups = batches(data, 64)
        self.assertEqual(sorted(i for g in groups for i in g), list(range(20)))
        for g in groups:
            width = max(len(data[i]["input_ids"]) for i in g)
            self.assertLessEqual(width * len(g), max(64, width))

    def test_tiny_run_learns_and_exports(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            export(self.model.state_dict(), 0, N, d / "init", CFG, 64, 1e4)
            data = rows(16, 4)
            (d / "data").mkdir()
            for split, part in (("train", data), ("validation", data[:4])):
                with (d / "data" / f"sft-64-{split}.jsonl").open("w") as f:
                    for r in part:
                        f.write(json.dumps(r) + "\n")
            args = argparse.Namespace(
                data=d / "data", init=d / "init", out=d / "out", limit=64, yarn=None,
                epochs=15, lr=3e-3, rows_per_step=8, budget=256, eval_every=10, seed=1,
                general=None, general_ratio=1.0, max_steps=None,
            )
            log = train(args, "cpu")
            self.assertLess(log["best_val"], 0.7 * log["history"][0]["val"])
            cfg = json.loads((d / "out/best/config.json").read_text())
            self.assertEqual(cfg["max_position_embeddings"], 64)

    def test_yarn_for_longer_limit(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            export(self.model.state_dict(), 0, N, d / "init", CFG, 64, 1e4)
            data = [r for r in rows(8, 5)]
            long = {"input_ids": [87997] + list(range(1, 100)), "labels": [-100] * 96 + list(range(96, 100))}
            (d / "data").mkdir()
            for split in ("train", "validation"):
                with (d / "data" / f"sft-128-{split}.jsonl").open("w") as f:
                    for r in data + [long]:
                        f.write(json.dumps(r) + "\n")
            args = argparse.Namespace(
                data=d / "data", init=d / "init", out=d / "out", limit=128, yarn=2.0,
                epochs=1, lr=1e-3, rows_per_step=9, budget=512, eval_every=1, seed=1,
                general=None, general_ratio=1.0, max_steps=None,
            )
            log = train(args, "cpu")
            self.assertEqual((log["context"], log["yarn"]), (128, 2.0))
            cfg = json.loads((d / "out/best/config.json").read_text())
            self.assertEqual(cfg["rope_scaling"]["factor"], 2.0)

    def test_general_text_mix(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            export(self.model.state_dict(), 0, N, d / "init", CFG, 64, 1e4)
            np.arange(3 * 2048 + 1, dtype="<i4").__mod__(500).tofile(d / "plain.val")
            data = rows(8, 6)
            (d / "data").mkdir()
            for split in ("train", "validation"):
                with (d / "data" / f"sft-64-{split}.jsonl").open("w") as f:
                    for r in data:
                        f.write(json.dumps(r) + "\n")
            args = argparse.Namespace(
                data=d / "data", init=d / "init", out=d / "out", limit=64, yarn=None,
                epochs=1, lr=1e-3, rows_per_step=8, budget=4096, eval_every=1, seed=1,
                general=str(d / "plain.val"), general_ratio=1.0, max_steps=None,
            )
            log = train(args, "cpu")
            self.assertEqual(log["general"]["blocks"], 3 * 2048 // 64)  # read at the model context
            self.assertTrue(math.isfinite(log["history"][-1]["train"]))


if __name__ == "__main__":
    unittest.main()
