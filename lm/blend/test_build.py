import unittest
from collections import Counter

import numpy as np
from build import BASE, BLOCK, RICH, Dedup, domain, mix, quality, validation
from compare import TARGETS, grams


class BlendTests(unittest.TestCase):
    def test_matched_blocks(self):
        sources = list(RICH)
        pools = {
            k: np.full((BASE.get(k, RICH[k]), BLOCK), i, dtype="<u4")
            for i, k in enumerate(sources)
        }
        left, right = [a[1:].reshape(-1, BLOCK) for a in mix(pools, 87997)]
        self.assertEqual(int((left == right).all(axis=1).sum()), 700)
        for data, recipe in [(left, BASE), (right, RICH)]:
            self.assertEqual(Counter(sources[i] for i in data[:, 0]), recipe)

    def test_host_and_exclusions(self):
        self.assertEqual(
            domain("https://www.abc.com.tr/news"), domain("https://test.abc.com.tr/")
        )
        row = {"url": "https://tr.wikipedia.org/"}
        self.assertEqual(quality("ö" * 450, row, domain(row["url"])), "source")
        self.assertEqual(
            quality("ö" * 450 + " a@example.invalid", row, "abc.org"), "contact"
        )

    def test_near_duplicate(self):
        dedup = Dedup()
        article = " ".join(f"sözcük{i}" for i in range(300))
        self.assertFalse(dedup.duplicate(article))
        self.assertTrue(dedup.duplicate(article.upper()))
        self.assertTrue(dedup.duplicate(article + " son"))

    def test_heldout_removes_shared_sequence(self):
        stats = Counter()
        shared = np.arange(32, dtype="<u4")
        clean = np.arange(100, TARGETS + 101, dtype="<u4")
        result = validation([shared, clean], grams(shared), stats)
        np.testing.assert_array_equal(result, clean)
        self.assertEqual(stats["shared_span_docs"], 1)
