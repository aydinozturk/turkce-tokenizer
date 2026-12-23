"""CPU check for score.py: a model that copies the target scores 1.0, a random one does not."""

import unittest

import torch
from score import score, spans


class Perfect(torch.nn.Module):
    """Returns logits favouring the next target token, looked up from the prefix length."""

    def __init__(self, row):
        super().__init__()
        self.row = row
        self.cos = torch.zeros(4096, 1)

    def forward(self, ids):
        out = torch.zeros(1, 88000)
        out[0, self.row[ids.size(1)]] = 1
        return out


ROW = {
    "input_ids": [87997, 5, 6, 7, 120, 34, 99, 87998, 8, 9, 121, 87998],
    "labels": [-100] * 4 + [120, 34, 99, 87998] + [-100, -100, 121, 87998],
}


def decode(ids):
    table = {120: '{"calls":[{"name":"a","arguments":{}}', 34: "]", 99: "}", 121: '{"text":"ok"}'}
    return "".join(table.get(i, "") for i in ids)


class Score(unittest.TestCase):
    def test_spans(self):
        self.assertEqual(spans(ROW["labels"]), [(4, 8), (10, 12)])

    def test_perfect_and_wrong(self):
        r = score(Perfect(ROW["input_ids"]), [ROW], "cpu", decode)
        self.assertEqual((r["turns"], r["call_turns"], r["exact"], r["names"], r["arguments"]), (2, 1, 1.0, 1.0, 1.0))
        wrong = dict(ROW, input_ids=ROW["input_ids"][:4] + [121, 87998, 0, 0] + ROW["input_ids"][8:])
        model = Perfect(wrong["input_ids"])
        r = score(model, [ROW], "cpu", decode)
        self.assertEqual((r["exact"], r["kind"], r["names"]), (0.5, 0.5, 0.0))


if __name__ == "__main__":
    unittest.main()
