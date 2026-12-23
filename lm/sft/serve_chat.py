"""OpenAI-compatible chat server with tool calling for an Örgü SFT model.

LangChain (ChatOpenAI(base_url=..., api_key=...).bind_tools(tools)) and other OpenAI clients send
messages + tools; chat.py renders the exact training template, the model answers with
{"text"| "calls"} JSON, and the reply comes back as an OpenAI message with tool_calls.

    ORGU_MODEL=runs/sft/out/best python lm/sft/serve_chat.py                 # vLLM (GPU)
    ORGU_MODEL=runs/sft/out/best ORGU_BACKEND=torch python lm/sft/serve_chat.py   # no vLLM, greedy

Run from the repository root with PYTHONPATH=.:lm/pretrain:lm/sft. Binds to 127.0.0.1 unless
ORGU_HOST is set, which then requires ORGU_API_KEY (32+ characters). Tool calls are only
proposed: the client runs them, so permission, preview and confirmation checks stay there.
"""

import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from chat import TemplateError, prompt, reply
from orgu import Orgu88V2

MODEL_DIR = Path(os.environ.get("ORGU_MODEL", "out/best"))
NAME = os.environ.get("ORGU_MODEL_NAME", "orgu-1b-sft")
BACKEND = os.environ.get("ORGU_BACKEND", "vllm")
# 1: names only (first SFT data); 2: short descriptions and types (prepare_general.py).
TEMPLATE = int(os.environ.get("ORGU_TEMPLATE", "2"))
HOST = os.getenv("ORGU_HOST", "127.0.0.1")
KEY = os.getenv("ORGU_API_KEY", "")
if HOST != "127.0.0.1" and len(KEY) < 32:
    raise RuntimeError("Set ORGU_API_KEY to a random secret of at least 32 characters.")


class TorchBackend:
    """Greedy decoding with the KV cache from score.py; for CPU, Mac and tests."""

    def __init__(self, path):
        import torch
        from eval_torch import load

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = load(path, self.device)
        self.context = self.model.cos.size(0)

    async def generate(self, ids, limit, options):
        from score import greedy

        return greedy(self.model, ids, limit, self.device)


class VllmBackend:
    def __init__(self, path, tok):
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        self.context = json.loads((Path(path) / "config.json").read_text())["max_position_embeddings"]
        self.tok = tok
        self.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
            model=str(path), skip_tokenizer_init=True, dtype="bfloat16", max_model_len=self.context,
            gpu_memory_utilization=float(os.getenv("ORGU_GPU_MEMORY", "0.85")), max_num_seqs=16))

    async def generate(self, ids, limit, options):
        from vllm import SamplingParams

        params = SamplingParams(
            max_tokens=limit, temperature=options.temperature or 0.0, top_p=options.top_p or 1.0,
            seed=options.seed, stop_token_ids=[self.tok.eos], detokenize=False,
            logit_bias={self.tok.pad: -100.0, self.tok.bos: -100.0})
        out = None
        async for result in self.engine.generate({"prompt_token_ids": ids}, params, uuid4().hex):
            out = result
        return list(out.outputs[0].token_ids)


@asynccontextmanager
async def lifespan(app):
    app.state.tok = Orgu88V2()
    app.state.backend = (TorchBackend(MODEL_DIR) if BACKEND == "torch"
                         else VllmBackend(MODEL_DIR, app.state.tok))
    yield


app = FastAPI(title="Örgü SFT chat", lifespan=lifespan)


@app.middleware("http")
async def authenticate(request: Request, call_next):
    if KEY and not secrets.compare_digest(
        request.headers.get("authorization", "").encode(), ("Bearer " + KEY).encode()
    ):
        return JSONResponse({"detail": "Unauthorized"}, status_code=401,
                            headers={"WWW-Authenticate": "Bearer"})
    return await call_next(request)


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": NAME, "object": "model", "owned_by": "local", "created": 0}]}


class ChatRequest(BaseModel):
    model: str = NAME
    messages: list[dict] = Field(min_length=1)
    tools: list[dict] | None = None
    tool_choice: str | dict | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=0.0, ge=0, le=2)
    top_p: float | None = Field(default=1.0, gt=0, le=1)
    seed: int | None = None
    stream: bool = False
    n: Literal[1] = 1


@app.post("/v1/chat/completions")
async def completions(request: ChatRequest):
    if request.tool_choice not in (None, "auto"):
        # The model was not trained to be forced or forbidden; say so instead of ignoring it.
        raise HTTPException(400, "Only tool_choice 'auto' is supported")
    tok, backend = app.state.tok, app.state.backend
    try:
        ids = prompt(request.messages, request.tools, tok, TEMPLATE)
    except (TemplateError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(400, f"Unsupported conversation: {exc}") from exc
    room = backend.context - len(ids)
    limit = min(request.max_completion_tokens or request.max_tokens or 1024, room)
    if limit < 1:
        raise HTTPException(400, f"Conversation is {len(ids)} tokens; the model holds {backend.context}")
    out = await backend.generate(ids, limit, request)
    message, finish = reply(out, tok)
    usage = {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out)}
    meta = {"id": "chatcmpl-" + uuid4().hex, "created": int(time.time()), "model": NAME}
    if not request.stream:
        return {**meta, "object": "chat.completion", "usage": usage,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}]}

    def events():
        # The answer is JSON, so it is parsed whole and sent as one delta.
        delta = {"role": "assistant", "content": message.get("content")}
        if "tool_calls" in message:
            delta["tool_calls"] = [{"index": i, **c} for i, c in enumerate(message["tool_calls"])]
        for choice in ({"index": 0, "delta": delta, "finish_reason": None},
                       {"index": 0, "delta": {}, "finish_reason": finish}):
            yield "data: " + json.dumps({**meta, "object": "chat.completion.chunk", "choices": [choice]},
                                        ensure_ascii=False) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=int(os.getenv("ORGU_PORT", "8000")))
