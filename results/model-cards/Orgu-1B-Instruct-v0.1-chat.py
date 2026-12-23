"""Örgü-1B Instruct ile Türkçe sohbet. Yerel HF klasöründen veya sürüm deposundan okur.

Eğitimdeki chat template'i kurar: BOS, {"system","tools"} başlığı, her kullanıcı mesajı için bir
{"user": ...} satırı, "assistant" satırı ve {"text": ...} JSON cevabı + EOS. Her parça ayrı
tokenize edilir. Argümansız çalıştırılırsa geçmişi tutan interaktif sohbet açar.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from orgu import Orgu88V2

REPO = "aydinozturk/Orgu-1B-Instruct-v0.1"
SYSTEM = "Sen yardımsever bir Türkçe asistansın."
CONTEXT = 2048
here = Path(__file__).resolve().parent


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def build(tok, history, system=SYSTEM):
    """history: [(user, answer_or_None), ...]; the last answer is None and left open."""
    ids = [tok.bos, *tok.encode(dump({"system": system, "tools": {}}) + "\n")]
    for user, answer in history:
        ids += tok.encode(dump({"user": user}) + "\n" + "assistant\n")
        if answer is not None:
            ids += [*tok.encode(dump({"text": answer})), tok.eos]
    return ids


def parse(tok, ids):
    if tok.eos in ids:
        ids = ids[: ids.index(tok.eos)]
    text = b"".join(tok.tokens[i] for i in ids if i < len(tok.tokens)).decode("utf-8", "replace")
    try:
        return json.loads(text)["text"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return text.strip()


class Chat:
    def __init__(self, model, temperature=0.7, tokens=320):
        self.tok = Orgu88V2()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype, use_safetensors=True).eval().to(self.device)
        self.temperature, self.tokens = temperature, tokens

    def answer(self, history):
        seq = build(self.tok, history)
        room = CONTEXT - len(seq)
        if room < 16:
            raise ValueError("Sohbet 2048 token bağlamı doldurdu; yeni bir sohbet başlatın.")
        ids = torch.tensor([seq], device=self.device)
        sample = (
            {"do_sample": True, "temperature": self.temperature, "top_p": 0.9}
            if self.temperature
            else {"do_sample": False}
        )
        with torch.inference_mode():
            out = self.model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=min(self.tokens, room),
                eos_token_id=self.tok.eos,
                pad_token_id=self.tok.pad,
                suppress_tokens=[self.tok.bos, self.tok.pad],
                **sample,
            )
        return parse(self.tok, out[0, len(seq):].tolist())


def main():
    parser = argparse.ArgumentParser(description="Örgü-1B Instruct")
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--model", default=str(here) if (here / "model.safetensors").is_file() else REPO)
    parser.add_argument("--tokens", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()
    if args.tokens < 1 or args.temperature < 0:
        parser.error("--tokens en az 1, --temperature en az 0 olmalı.")
    torch.manual_seed(73)
    chat = Chat(args.model, args.temperature, args.tokens)
    if args.prompt:
        print(chat.answer([(args.prompt, None)]))
        return
    history = []
    while True:
        try:
            user = input("> ").strip()
        except EOFError:
            break
        if not user:
            continue
        history.append((user, None))
        reply = chat.answer(history)
        history[-1] = (user, reply)
        print(reply, "\n")


if __name__ == "__main__":
    main()
