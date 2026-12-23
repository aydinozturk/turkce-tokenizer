"""OpenAI chat messages <-> the Örgü SFT template used by prepare.py.

The model only ever sees the training layout: BOS, a header line with the system text and a
short tool catalog, one JSON line per user message or tool result, then "assistant\\n" and a
JSON answer {"text": ..., "calls": [{"name", "arguments"}]} closed by EOS. Each piece is
tokenized on its own, exactly as in prepare.prefix, so prompts built here match training.

    ids = prompt(messages, tools, tok)            # ready for generation
    message = reply(generated_ids, tok)           # OpenAI assistant message (tool_calls or content)
"""

import json
import uuid

from prepare import CATALOGS, dump


class TemplateError(ValueError):
    pass


def _system(messages):
    texts, rest = [], list(messages)
    while rest and rest[0]["role"] in ("system", "developer"):
        texts.append(_text(rest.pop(0)["content"]))
    if any(m["role"] in ("system", "developer") for m in rest):
        raise TemplateError("system messages must come first")
    return "\n".join(texts), rest


def _text(content):
    """OpenAI content may be a string or a list of {"type": "text", "text": ...} parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(p.get("type") == "text" for p in content):
        return "".join(p["text"] for p in content)
    raise TemplateError("only text content is supported")


def _answer(message):
    answer = {}
    text = _text(message.get("content"))
    if text:
        answer["text"] = text
    calls = []
    for c in message.get("tool_calls") or []:
        args = c["function"].get("arguments") or "{}"
        calls.append({"name": c["function"]["name"],
                      "arguments": json.loads(args) if isinstance(args, str) else args})
    if calls:
        answer["calls"] = calls
    if not answer:
        raise TemplateError("empty assistant message")
    return answer


def segments(messages, tools, version=1):
    """[(text, is_target)] in training order; the last segment is open for generation
    when the conversation does not end with an assistant message."""
    system, rest = _system(messages)
    if not rest or rest[0]["role"] != "user":
        raise TemplateError("conversation must start with a user message")
    out = [(dump({"system": system, "tools": CATALOGS[version](dump(tools or []))}) + "\n", False)]
    context = ""
    for m in rest:
        role = m["role"]
        if role == "user":
            context += dump({"user": _text(m["content"])}) + "\n"
        elif role == "tool":
            context += dump({"tool_response": _text(m["content"])}) + "\n"
        elif role == "assistant":
            out.append((context + "assistant\n", False))
            out.append((dump(_answer(m)), True))
            context = ""
        else:
            raise TemplateError(f"unsupported role {role}")
    if context:
        out.append((context + "assistant\n", False))
    return out


def encode(messages, tools, tok, version=1):
    """(ids, labels) like prepare.prefix: BOS, pieces encoded separately, EOS after answers."""
    ids, labels = [tok.bos], [-100]
    for text, target in segments(messages, tools, version):
        piece = list(tok.encode(text)) + ([tok.eos] if target else [])
        ids += piece
        labels += piece if target else [-100] * len(piece)
    return ids, labels


def prompt(messages, tools, tok, version=1):
    if messages and messages[-1]["role"] == "assistant":
        raise TemplateError("last message is already an assistant reply")
    return encode(messages, tools, tok, version)[0]


def reply(ids, tok):
    """Generated ids (EOS optional) -> (OpenAI assistant message, finish_reason)."""
    finished = tok.eos in ids
    ids = ids[: ids.index(tok.eos)] if finished else ids
    text = b"".join(tok.tokens[i] for i in ids if i < len(tok.tokens)).decode("utf-8", "replace").strip()
    try:
        answer = json.loads(text)
        assert isinstance(answer, dict) and answer.keys() <= {"text", "calls"} and answer
    except (json.JSONDecodeError, AssertionError):
        # Not the trained format: hand the raw text back rather than invent a call.
        return {"role": "assistant", "content": text}, "stop" if finished else "length"
    message = {"role": "assistant", "content": answer.get("text")}
    calls = answer.get("calls") or []
    if calls:
        message["tool_calls"] = [
            {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
             "function": {"name": c.get("name"),
                          "arguments": json.dumps(c.get("arguments") or {}, ensure_ascii=False)}}
            for c in calls
        ]
        return message, "tool_calls"
    return message, "stop" if finished else "length"


def from_swift(record):
    """ms-swift record (prepare.clean output) -> (OpenAI messages, tools), for tests.

    An assistant text directly followed by tool calls is one turn, as in prepare.turns.
    """
    messages, turn = [], None
    for m in record["messages"]:
        role, content = m["role"], m["content"]
        if role == "tool_call":
            call = json.loads(content)
            if turn is None:
                turn = {"role": "assistant", "content": None}
                messages.append(turn)
            turn.setdefault("tool_calls", []).append({
                "id": f"call_{len(messages)}_{len(turn.get('tool_calls', []))}", "type": "function",
                "function": {"name": call["name"], "arguments": dump(call["arguments"])}})
            continue
        if role == "assistant":
            turn = {"role": "assistant", "content": content}
            messages.append(turn)
            continue
        turn = None
        messages.append({"role": "tool" if role == "tool_response" else role, "content": content})
    return messages, json.loads(record["tools"])
