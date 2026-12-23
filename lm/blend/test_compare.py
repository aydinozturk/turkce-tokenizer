import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import compare as C
import mlx.core as mx
import numpy as np

TAGS = {"control": "cmp-control-x", "enriched": "cmp-enriched-x"}


def write(path, a):
    np.asarray(a, dtype="<u4").tofile(path)


def make_pilot(d, vocab=1000):
    rng = np.random.default_rng(0)
    for k in TAGS:
        write(d / f"{k}.bin", rng.integers(0, vocab, C.TRAIN_TOKENS))
    for n in C.NAMES:
        write(
            d / f"{n}.val", rng.integers(0, vocab, C.TARGETS + 6)
        )  # extra tokens must be ignored


def pre(d, **kw):
    return C.preflight(d, d / "runs", 73, TAGS, kw.pop("max_overlap", 0.0), vocab=1000)


class Scoring(unittest.TestCase):
    def test_uniform_and_shapes(self):
        shapes = []

        def model(x):
            shapes.append(tuple(x.shape))
            return mx.zeros((*x.shape, 50))

        v = C.nats(model, np.arange(C.TARGETS + 9) % 50)
        self.assertAlmostEqual(v, np.log(50), places=4)
        self.assertTrue(all(s[1] == C.CTX for s in shapes))
        self.assertEqual(sum(s[0] for s in shapes), C.TARGETS // C.CTX)

    def test_alignment(self):
        def model(x):  # predicts next token = x + 1
            return 50 * (mx.arange(97) == ((x + 1) % 97)[..., None]).astype(mx.float32)

        good = np.arange(C.TARGETS + 1) % 97
        self.assertLess(C.nats(model, good), 1e-3)
        junk = np.concatenate(
            [good, np.full(500, 5)]
        )  # beyond first TARGETS targets: ignored
        self.assertLess(C.nats(model, junk), 1e-3)
        self.assertGreater(C.nats(model, (2 * np.arange(C.TARGETS + 1)) % 97), 40)

    def test_short_input(self):
        with self.assertRaises(ValueError):
            C.nats(lambda x: mx.zeros((*x.shape, 8)), np.zeros(C.TARGETS))

    def test_tiny_gpt_finite(self):
        from net import GPT

        mx.random.seed(0)
        v = C.nats(GPT(vocab=64, d=64, layers=1, e=16), np.arange(C.TARGETS + 1) % 64)
        self.assertTrue(np.isfinite(v) and v > 0)

    def test_summarize(self):
        c = {n: 2.0 for n in C.NAMES}
        e = {n: 1.0 if n in C.GROUPS["web"] else 2.0 for n in C.NAMES}
        s = C.summarize(c, e)
        self.assertAlmostEqual(s["macro"]["web"]["relative"], -0.5)
        self.assertAlmostEqual(s["macro"]["bilge"]["relative"], 0.0)
        self.assertAlmostEqual(s["relative"]["Cosmos"], -0.5)


class Inputs(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(C, "TRAIN_TOKENS", 50000)  # keep tests quick
        p.start()
        self.addCleanup(p.stop)
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)
        make_pilot(self.d)

    def tearDown(self):
        self._t.cleanup()

    def test_ok(self):
        _train, val, checks = pre(self.d)
        self.assertEqual(checks["train_tokens"], {k: C.TRAIN_TOKENS for k in TAGS})
        self.assertTrue(all(len(a) == C.TARGETS + 1 for a in val.values()))
        self.assertEqual(
            sum(sum(v.values()) for v in checks["overlap_windows"].values()), 0
        )

    def test_bad_train_size(self):
        write(self.d / "control.bin", np.zeros(C.TRAIN_TOKENS - 1))
        with self.assertRaises(ValueError):
            pre(self.d)

    def test_short_val(self):
        write(self.d / "Cosmos.val", np.zeros(C.TARGETS))
        with self.assertRaises(ValueError):
            pre(self.d)

    def test_bad_bytes(self):
        (self.d / "Mogan.val").write_bytes(b"\0" * (4 * C.TARGETS + 7))
        with self.assertRaises(ValueError):
            pre(self.d)

    def test_token_out_of_vocab(self):
        a = np.zeros(C.TARGETS + 1)
        a[100] = 1000
        write(self.d / "Mogan.val", a)
        with self.assertRaises(ValueError):
            pre(self.d)

    def test_overlap_detected_and_tolerated(self):
        stolen = np.fromfile(self.d / "enriched.bin", dtype="<u4")[
            5000 : 5000 + C.TARGETS + 1
        ]
        write(self.d / "Cosmos.val", stolen)
        with self.assertRaises(ValueError):
            pre(self.d)
        _, _, checks = pre(self.d, max_overlap=1.0)
        self.assertEqual(
            checks["overlap_windows"]["Cosmos"]["enriched"],
            checks["overlap_windows_per_file"],
        )
        self.assertEqual(checks["overlap_windows"]["Cosmos"]["control"], 0)

    def test_refuse_overwrite(self):
        (self.d / "runs" / f"{TAGS['control']}-{C.KEY}-73").mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            pre(self.d)
        (self.d / "runs" / f"{TAGS['control']}-{C.KEY}-73").rmdir()
        (self.d / "comparison-73.json").write_text("{}")
        with self.assertRaises(FileExistsError):
            pre(self.d)

    def test_snapshot_detects_change(self):
        before = C.snapshot(self.d)
        self.assertEqual(before, C.snapshot(self.d))
        write(self.d / "control.bin", np.zeros(C.TRAIN_TOKENS))
        self.assertNotEqual(before, C.snapshot(self.d))


class Cli(unittest.TestCase):
    def test_help(self):
        r = subprocess.run(
            [sys.executable, C.__file__, "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--seed", r.stdout)

    def test_max_overlap_range(self):
        for bad in ("-0.1", "1.5", "nan"):
            r = subprocess.run(
                [sys.executable, C.__file__, "--max-overlap", bad],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r.returncode, 2, bad)
            self.assertIn("not in [0, 1]", r.stderr)


if __name__ == "__main__":
    unittest.main()
