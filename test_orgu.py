import unittest

from ek import Ek
from orgu import FILE, Orgu52, Orgu88


class TestOrgu(unittest.TestCase):
    def test_original_ids(self):
        self.assertIs(Ek, Orgu52)
        t = Orgu52()
        self.assertEqual(t.encode(" öğrencilerimizden"), [4481, 18825])
        self.assertEqual(t.vocab_size, 52003)

    @unittest.skipUnless(FILE.exists() and (FILE.parent / "ek88000_expanded.json").exists(),
                         "Örgü-88K requires local selection files")
    def test_expanded_ids(self):
        t = Orgu88()
        self.assertEqual(t.encode(" öğrencilerimizden"), [7155, 25160])
        self.assertEqual(t.vocab_size, 88000)
        for s in ("<|im_start|>", "Örgü 88K", "İğne oyası 👩🏽‍💻", " I\u0307\n"):
            ids = t.encode(s)
            self.assertTrue(all(256 <= i < t.vocab_size for i in ids))
            self.assertEqual(t.decode(ids), s)
