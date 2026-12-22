"""All public-source checks below are offline, including temporary shard ingestion."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import extend_web
import pyarrow as pa
import pyarrow.parquet as pq
from public_sources import WEB, catalog, verified


class TestPublic(unittest.TestCase):
    def test_catalog(self):
        repos = catalog()
        self.assertEqual(sum(len(r["files"]) for r in repos.values()), 756)
        self.assertEqual(sum(len(repos[k]["files"]) for k in WEB), 611)
        for entry in repos.values():
            self.assertEqual(len(entry["revision"]), 40)
            for f in entry["files"]:
                self.assertEqual(len(f["sha256"]), 64)
                self.assertGreater(f["bytes"], 0)
                self.assertNotIn("..", Path(f["path"]).parts)
                self.assertFalse(Path(f["path"]).is_absolute())

    def test_stream(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            canned = tmp / "input"
            pq.write_table(
                pa.table({"text": ["abcd"], "url": ["https://example.org"]}), canned
            )
            repo = catalog()
            part = repo["Cosmos"]["files"][1]
            part.update(
                sha256=hashlib.sha256(canned.read_bytes()).hexdigest(),
                bytes=canned.stat().st_size,
            )
            self.assertTrue(verified(canned, part))
            pilot = tmp / "pilot"
            pilot.mkdir()
            (pilot / "report.json").write_text('{"inputs":{},"outputs":{}}')

            def mock_fetch(job, dest):
                dest.write_bytes(canned.read_bytes())

            def fake_write(records, f, *args):
                self.assertEqual(
                    list(records), [{"text": "abcd", "url": "https://example.org"}]
                )
                f.write(bytes(4))
                args[-2].update(rows=1, tokens=1)

            with patch.multiple(
                extend_web,
                EXTRA=tmp / "cache",
                PILOT=pilot,
                Encoder=lambda _: None,
                make_filter=lambda _: None,
                heldout=lambda _: None,
                local=lambda *args: tmp / "missing",
                catalog=lambda: repo,
                write_documents=fake_write,
                fetch=mock_fetch,
            ):
                extend_web.extend(2, "Cosmos", stream=True)
                self.assertFalse(list(tmp.rglob("*.parquet")))
                folder = tmp / "cache/Cosmos-00001"
                self.assertEqual(
                    json.loads((folder / "manifest.json").read_text())["stats"][
                        "tokens"
                    ],
                    1,
                )
                extend_web.extend(2, "Cosmos")
                (folder / "train.bin").write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    extend_web.extend(2, "Cosmos")
