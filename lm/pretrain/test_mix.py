"""Synthetic integration checks, including a 145-shard dummy validation pack."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from make_mix import Guard, select, web_quotas
from mix import TOKENIZER, checksum, dataset_path, load_mix
from shards import Blocks


class TestMix(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_exclusion(self):
        from compare import grams

        guard = Guard(self.root)
        rng = np.random.default_rng(7)
        content = rng.integers(0, 87997, size=10240, dtype=np.uint32)
        doc = np.array([87997, *content, 87998], dtype="<u4")
        guard.add(grams(doc[1:33]), "hashes")
        guard.add(doc[4090:4122])
        guard.add(doc[8200:8206], "phrase")
        keep, stats = guard.scan(doc)
        self.assertEqual(stats["held_windows"], 2)
        self.assertEqual(stats["phrases"], 1)
        self.assertEqual(keep.tolist(), [3])
        self.assertEqual(guard.matches(doc[None, :2049]), 1)
        self.assertEqual(guard.matches(doc[None, 6144:8193]), 0)
        keep, stats = guard.scan(doc)
        self.assertEqual((len(keep), stats["duplicate_docs"]), (0, 1))
        for invalid in [[87997, 87998], [87997, 87999, 87998], [1, 87998], [87997, 1]]:
            with self.assertRaises(ValueError):
                guard.scan(invalid)

    def test_receipt(self):
        from mix import runtime_digest, verify_smoke

        receipt = {
            "device": "cuda",
            "parameters": 1082083328,
            "step": 10,
            "mix_sha256": "pin",
            "runtime_sha256": runtime_digest(),
            "hardware": "H100 NVL",
            "torch": "a",
            "cuda": "b",
            "resumed_loss": 1,
            "validation_loss": 2,
            "grad": 1,
            "tokens_per_second": 1,
            "read_s": 1,
            "write_s": 1,
            "peak_cuda_bytes": 1,
            "checkpoint_bytes": 13_000_000_000,
            "sha256": "1" * 64,
        }
        verify_smoke(receipt, "pin", "a", "b", "H100 NVL")
        for bad in [
            {"context": [16384, 10000.0, 8.0]},
            {"mix_sha256": "bad"},
            {"grad": float("nan")},
            {"validation_loss": None},
            {"device": "cpu"},
            {"step": 1},
        ]:
            with self.assertRaises(ValueError):
                verify_smoke({**receipt, **bad}, "pin", "a", "b", "H100 NVL")

    def test_quota(self):
        self.assertEqual(
            web_quotas({"a": 2, "b": 15, "c": 20}, 15), {"a": 2, "b": 6, "c": 7}
        )
        with self.assertRaises(ValueError):
            web_quotas({"x": 2, "y": 2}, 5)

    def test_target_shortfall(self):
        with self.assertRaises(ValueError):
            select({"bilge": [np.array([[1, 1]])]}, True)

    def test_manifest(self):
        root = self.root
        roots = {"bilge": root}

        def part(i, suffix):
            file = root / f"{i:03d}.{suffix}"
            np.full(2049, i, dtype="<u4").tofile(file)
            return {
                "path": "bilge/" + file.name,
                "tokens": 2049,
                "sha256": checksum(file),
            }

        train = [part(i, "bin") for i in range(148)]
        val = [part(i, "val") for i in range(145)]
        vb = Blocks([dataset_path(roots, e["path"]) for e in val], 2048)
        sample = vb[np.random.default_rng(81).choice(len(vb), 128, replace=False)]
        idx = root / "blocks.u32"
        np.array([[i, 0] for i in range(64)], dtype="<u4").tofile(idx)
        manifest = root / "mix.json"
        meta = {
            "format": 1,
            "mode": "bilge-web",
            "tokenizer": TOKENIZER,
            "context": 2048,
            "targets": 64 * 2048,
            "index_sha256": checksum(idx),
            "train": train,
            "validation": val,
            "validation_sha256": hashlib.sha256(sample).hexdigest(),
        }
        manifest.write_text(json.dumps(meta))
        pin = checksum(manifest)
        blocks, held = load_mix(root, roots, pin)
        self.assertEqual(len(held), 145)
        np.testing.assert_array_equal(blocks[np.array([6, 0, 3])][:, 0], [6, 0, 3])
        with self.assertRaises(ValueError):
            load_mix(root, roots, "0" * 64)
        (root / "003.bin").write_bytes(bytes(2049 * 4))
        with self.assertRaises(ValueError):
            load_mix(root, roots, pin)
        meta["mode"] = "preview"
        manifest.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "preview"):
            load_mix(root, roots, checksum(manifest))
        with self.assertRaises(ValueError):
            dataset_path(roots, "bilge/../bad")


if __name__ == "__main__":
    unittest.main()
