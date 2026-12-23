import tempfile
import unittest
from pathlib import Path

import numpy as np
from preflight import audit, inspect


class TestPreflight(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def file(self, name, ids):
        path = self.root / name
        np.asarray(ids, dtype="<i4").tofile(path)
        return path

    def test_loader_boundaries(self):
        paths = [
            self.file(str(i), [87997] + [i] * length + [87998])
            for i, length in enumerate([140003, 5, 2, 130002])
        ]
        paths.insert(1, self.file("empty", []))
        self.assertEqual(audit(paths, True)["batch"], [64, 2049])
        self.assertEqual(audit(paths, True, True)["batch"], [128, 2049])

    def test_corruption(self):
        for ids in [
            [87997, 87998],
            [87997, -1, 87998],
            [87997, 87999, 87998],
            [87997, 2],
            [87997, 1, 87998, 3, 87997, 1, 87998],
        ]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                inspect([self.file("bad", ids)], True)
        valid = self.file("valid", [87997, 123, 87998])
        with self.assertRaises(ValueError):
            inspect([valid], True, {"valid": "wrong"})
        valid.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            inspect([valid], True)


if __name__ == "__main__":
    unittest.main()
