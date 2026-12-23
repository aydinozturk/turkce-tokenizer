"""chat.py builds the same tokens as prepare.prefix and turns model output into OpenAI messages."""

import json
import tempfile
import unittest

from chat import TemplateError, encode, from_swift, prompt, reply
from prepare import Encoder, dump, prefix

TOOLS = [
    {"type": "function", "function": {"name": "sim.stock", "description": "Stok",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "depot": {"type": "string"}},
                    "required": ["code"]}}},
]
RECORD = {
    "tools": dump(TOOLS),
    "messages": [
        {"role": "system", "content": "Yalnız benzetim araçlarını kullan."},
        {"role": "user", "content": "SIM-1 için stok kaç? Ayrıca SIM-2'ye bak."},
        {"role": "assistant", "content": "Bakıyorum."},
        {"role": "tool_call", "content": dump({"name": "sim.stock", "arguments": {"code": "SIM-1"}})},
        {"role": "tool_call", "content": dump({"name": "sim.stock", "arguments": {"code": "SIM-2", "depot": "A"}})},
        {"role": "tool_response", "content": dump({"total": 7})},
        {"role": "tool_response", "content": "kayıt yok"},
        {"role": "assistant", "content": "SIM-1 için 7 adet var; SIM-2 bulunamadı."},
        {"role": "user", "content": "Teşekkürler."},
        {"role": "assistant", "content": "Rica ederim."},
    ],
}


class Chat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.enc = Encoder(cls.tmp.name)
        cls.tok = cls.enc.tok

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_matches_training_rows(self):
        want = prefix(RECORD, self.enc, 4096, {"long_header": 0, "no_target_fits": 0, "call_targets": 0,
                                                "text_targets": 0, "supervised_turns": 0, "complete": 0,
                                                "prefix": 0})
        ids, labels = encode(*from_swift(RECORD), self.tok)
        self.assertEqual((ids, labels), (want["input_ids"], want["labels"]))
        stats = dict.fromkeys(["long_header", "no_target_fits", "call_targets", "text_targets",
                               "supervised_turns", "complete", "prefix"], 0)
        want = prefix(RECORD, self.enc, 4096, stats, version=2)
        self.assertEqual(encode(*from_swift(RECORD), self.tok, 2), (want["input_ids"], want["labels"]))
        header = b"".join(self.tok.tokens[i] for i in want["input_ids"][1:60]).decode(errors="replace")
        self.assertIn('"sim.stock":{"d":"Stok","p":{"code":"string","depot":"string?"}}', header)

    def test_prompt_ends_open_for_the_assistant(self):
        messages, tools = from_swift(RECORD)
        ids = prompt(messages[:-1], tools, self.tok)
        full, _ = encode(messages, tools, self.tok)
        self.assertEqual(full[: len(ids)], ids)
        self.assertTrue(b"".join(self.tok.tokens[i] for i in ids[-8:]).endswith(b"\nassistant\n"))
        with self.assertRaises(TemplateError):
            prompt(messages, tools, self.tok)

    def test_reply_tool_calls_and_text(self):
        out = self.tok.encode(dump({"calls": [{"name": "sim.stock", "arguments": {"code": "SIM-3"}}]}))
        message, finish = reply(list(out) + [self.tok.eos], self.tok)
        self.assertEqual(finish, "tool_calls")
        call = message["tool_calls"][0]
        self.assertEqual((call["function"]["name"], json.loads(call["function"]["arguments"])),
                         ("sim.stock", {"code": "SIM-3"}))
        message, finish = reply(list(self.tok.encode(dump({"text": "Tamam."}))) + [self.tok.eos], self.tok)
        self.assertEqual((message, finish), ({"role": "assistant", "content": "Tamam."}, "stop"))
        message, finish = reply(list(self.tok.encode('{"calls":[{"na')), self.tok)
        self.assertEqual((message["content"], finish), ('{"calls":[{"na', "length"))


if __name__ == "__main__":
    unittest.main()
