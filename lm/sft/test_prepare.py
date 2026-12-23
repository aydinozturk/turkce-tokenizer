"""Boundary cases with synthetic data only."""

import json
import tempfile
import unittest
from collections import Counter

from prepare import Encoder, clean, dump, prefix, split_key


def example():
    call = {"name": "lookup", "arguments": {}}
    messages = [
        ("system", "Araç kullan."),
        ("user", "Bilgi getir."),
        ("assistant", "<think>ara</think>"),
        ("tool_call", dump(call)),
        ("tool_call", dump(call)),
        ("tool_response", dump({"text": "bir\nx@example.org"})),
        ("tool_response", dump({"confirmToken": "fake-code-123"})),
        ("assistant", "Tamam."),
    ]
    return {
        "tools": dump(
            [{"function": {"name": "lookup", "parameters": {"properties": {}}}}]
        ),
        "messages": [{"role": r, "content": c} for r, c in messages],
    }


class PrepareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.encoder = Encoder(tmp.name)

    def test_private_fields_and_newline(self):
        record = clean(example(), Counter())
        results = [
            json.loads(m["content"])
            for m in record["messages"]
            if m["role"] == "tool_response"
        ]
        self.assertEqual(
            results, [{"text": "bir\n[EMAIL]"}, {"confirmToken": "[REDACTED]"}]
        )
        self.assertNotIn("<think>", dump(record))

    def test_parallel_mask_and_short_context(self):
        source = example()
        source["messages"][3]["loss"] = False
        record = clean(source, Counter())
        row = prefix(record, self.encoder, 2048, Counter())
        eos = self.encoder.tok.eos
        end = row["input_ids"].index(eos) + 1
        self.assertEqual(row["labels"][:end], [-100] * end)
        self.assertIsNone(prefix(record, self.encoder, end, Counter()))
        answer = self.encoder.tok.decode(
            [x for x in row["labels"] if x not in (-100, eos)]
        )
        self.assertEqual(json.loads(answer), {"text": "Tamam."})

    def test_exact_turn_boundary(self):
        record = clean(example(), Counter())
        row = prefix(record, self.encoder, 2048, Counter())
        end = row["input_ids"].index(self.encoder.tok.eos) + 1
        short = prefix(record, self.encoder, end, Counter())
        self.assertEqual(short["input_ids"], row["input_ids"][:end])
        self.assertIsNone(prefix(record, self.encoder, end - 1, Counter()))

    def test_unpaired(self):
        record = example()
        del record["messages"][5]
        with self.assertRaisesRegex(ValueError, "unpaired_call"):
            clean(record, Counter())

    def test_group(self):
        self.assertEqual(split_key("Örnek 123"), split_key("  örnek 45  "))


if __name__ == "__main__":
    unittest.main()
