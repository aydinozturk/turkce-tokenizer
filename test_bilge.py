import random
import unittest

from bench_bilge import Ek144, FILE, load_base


@unittest.skipUnless((FILE.parent / "ek64000.json").exists(), "Run prune_bilge.py first")
class TestCompact(unittest.TestCase):
    def test_subsets_and_roundtrip(self):
        base = load_base()
        rng = random.Random(42)
        samples = ["", "<|im_start|>İstanbul’da\n", "👨‍👨‍👦 I\u0307", "\0", " " * 350]
        for _ in range(100):
            samples.append("".join(chr(n) for n in rng.choices(range(0x110000), k=45)
                                   if not 0xd800 <= n <= 0xdfff))
        for expanded in (False, True):
            if expanded and not (FILE.parent / "ek64000_expanded.json").exists():
                continue
            previous = set()
            sizes = (64000, 80000)
            tag = "_expanded" if expanded else ""
            if (FILE.parent / f"removed{tag}.json").exists():
                sizes = (64000, 72000, 76000, 80000, 81203, 84000, 84628, 84629, 88000)
            for size in sizes:
                model = Ek144(base, size=size, expanded=expanded)
                self.assertLess(previous, set(model.tokens))
                previous = set(model.tokens)
                with self.assertRaises(ValueError):
                    model.decode([model.pad])
                for s in samples:
                    ids = model.encode(s)
                    self.assertTrue(all(256 <= i < model.vocab_size for i in ids))
                    self.assertEqual(model.decode(ids), s)
