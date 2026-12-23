"""HTTP shape of serve_chat.py with a scripted backend: tool calls, tool results, text, streaming."""

import json
import unittest

from fastapi.testclient import TestClient

import serve_chat
from chat import prompt
from orgu import Orgu88V2
from prepare import dump

TOOLS = [{"type": "function", "function": {
    "name": "sim.stock", "description": "Stok adedi",
    "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}]


class Scripted:
    """Answers with fixed JSON and records the prompt it was given."""

    context = 4096

    def __init__(self, tok, answers):
        self.tok, self.answers, self.prompts = tok, list(answers), []

    async def generate(self, ids, limit, options):
        self.prompts.append(ids)
        return list(self.tok.encode(dump(self.answers.pop(0)))) + [self.tok.eos]


class Serve(unittest.TestCase):
    def setUp(self):
        self.tok = Orgu88V2()
        serve_chat.app.state.tok = self.tok
        self.client = TestClient(serve_chat.app)

    def post(self, **body):
        r = self.client.post("/v1/chat/completions", json={"model": serve_chat.NAME, **body})
        return r.status_code, r.json() if not body.get("stream") else r.text

    def test_tool_round_trip(self):
        backend = Scripted(self.tok, [{"calls": [{"name": "sim.stock", "arguments": {"code": "SIM-1"}}]},
                                      {"text": "SIM-1 için 7 adet var."}])
        serve_chat.app.state.backend = backend
        messages = [{"role": "system", "content": "Araçları kullan."},
                    {"role": "user", "content": "SIM-1 kaç adet?"}]
        status, body = self.post(messages=messages, tools=TOOLS)
        self.assertEqual(status, 200)
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        call = choice["message"]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"code": "SIM-1"})
        self.assertEqual(backend.prompts[0], prompt(messages, TOOLS, self.tok, serve_chat.TEMPLATE))

        messages += [choice["message"], {"role": "tool", "tool_call_id": call["id"], "content": '{"total":7}'}]
        status, body = self.post(messages=messages, tools=TOOLS)
        self.assertEqual(body["choices"][0]["message"], {"role": "assistant", "content": "SIM-1 için 7 adet var."})
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["usage"]["prompt_tokens"], len(backend.prompts[1]))

    def test_stream_and_errors(self):
        serve_chat.app.state.backend = Scripted(self.tok, [{"calls": [{"name": "sim.stock", "arguments": {"code": "A"}}]}])
        status, text = self.post(messages=[{"role": "user", "content": "A?"}], tools=TOOLS, stream=True)
        chunks = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]
        self.assertEqual(chunks[0]["choices"][0]["delta"]["tool_calls"][0]["index"], 0)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertTrue(text.rstrip().endswith("data: [DONE]"))
        self.assertEqual(self.post(messages=[{"role": "assistant", "content": "x"}])[0], 400)
        self.assertEqual(self.post(messages=[{"role": "user", "content": "x"}], tool_choice="required")[0], 400)


if __name__ == "__main__":
    unittest.main()
