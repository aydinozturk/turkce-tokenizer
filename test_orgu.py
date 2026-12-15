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


class TestIndependent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from orgu import Orgu88V2
        cls.model = Orgu88V2()

    def test_bytes_and_controls(self):
        m = self.model
        self.assertEqual((m.bos, m.eos, m.pad, m.vocab_size), (87997, 87998, 87999, 88000))
        for i in [-1, 87997, 87998, 87999, 88000]:
            with self.assertRaises(ValueError):
                m.decode([i])
        for s in ["", "🐈‍⬛", "I\u0307 İ ı", "\0\r\n\t", "<|im_start|>Örgü", "Ankara’da 2026."]:
            self.assertEqual(m.decode(list(s.encode())), s)
            ids = m.encode(s)
            self.assertTrue(all(0 <= i < m.bos for i in ids))
            self.assertEqual(m.decode(ids), s)

    def test_minimum(self):
        import random
        m = self.model
        vocab = set(m.tokens)
        rng = random.Random(73)
        for _ in range(150):
            text = "".join(rng.choices([" ş", " için", "ler", " ve", "a", ".", "ı", "12", "🌷"], k=8))
            data = text.encode()
            best = [0]
            for j in range(1, len(data)+1):
                best.append(1+min(best[i] for i in range(j) if data[i:j] in vocab))
            ids = m.encode(text)
            self.assertEqual(len(ids), best[-1])
            self.assertEqual(m.decode(ids), text)
