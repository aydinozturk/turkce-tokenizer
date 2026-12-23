"""PyTorch version of test_tr.py for Linux GPUs: natural Turkish bit/byte and contrasts.

Run from repository root with PYTHONPATH=.:lm/pretrain. Reads an exported
LlamaForCausalLM folder (config.json + model.safetensors) written by export.py.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from model import Model
from profiles import Profile
from safetensors.torch import load_file

from orgu import Orgu88V2


def load(folder, device):
    cfg = json.loads((folder / "config.json").read_text())
    D, L = cfg["hidden_size"], cfg["num_hidden_layers"]
    prof = Profile(D, cfg["intermediate_size"], L, cfg["num_key_value_heads"], 1, 0.0)
    w = load_file(str(folder / "model.safetensors"))
    state = {"emb.weight": w["model.embed_tokens.weight"], "final": w["model.norm.weight"]}
    for i in range(L):
        s, d = f"model.layers.{i}.", f"layers.{i}."
        state[d + "qkv.weight"] = torch.cat(
            [w[s + f"self_attn.{x}_proj.weight"] for x in "qkv"]
        )
        state[d + "proj.weight"] = w[s + "self_attn.o_proj.weight"]
        state[d + "up.weight"] = torch.cat(
            [w[s + "mlp.gate_proj.weight"], w[s + "mlp.up_proj.weight"]]
        )
        state[d + "down.weight"] = w[s + "mlp.down_proj.weight"]
        state[d + "attn_norm"] = w[s + "input_layernorm.weight"]
        state[d + "ff_norm"] = w[s + "post_attention_layernorm.weight"]
    yarn = (cfg.get("rope_scaling") or {}).get("factor")
    model = Model(prof, cfg["max_position_embeddings"], cfg["rope_theta"], yarn)
    missing, unexpected = model.load_state_dict(
        {k: v.float() for k, v in state.items()}, strict=False
    )
    assert not missing and not unexpected, (missing, unexpected)
    return model.to(device).eval()


@torch.no_grad()
def score(model, tok, texts, device, budget):
    rows = sorted(((i, tok.encode(s)) for i, s in enumerate(texts)), key=lambda x: len(x[1]))
    out = np.zeros(len(rows))
    while rows:
        n = min(64, max(1, budget // max(1, len(rows[0][1]))))
        batch, rows = rows[:n], rows[n:]
        width = len(batch[-1][1])
        assert width <= model.cos.size(0)
        a = torch.full((len(batch), width + 1), tok.pad, dtype=torch.long)
        a[:, 0] = tok.bos
        for j, (_, ids) in enumerate(batch):
            a[j, 1 : 1 + len(ids)] = torch.tensor(ids)
        a = a.to(device)
        x = model.emb(a[:, :-1])
        if device == "cuda":
            x = x.bfloat16()
        t = x.size(1)
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            for layer in model.layers:
                x = layer(x, model.cos[:t], model.sin[:t])
            from model import norm

            x = norm(x, model.final)
            logits = F.linear(x, model.emb.weight).float()
        ce = F.cross_entropy(logits.transpose(1, 2), a[:, 1:], reduction="none").cpu()
        for (i, ids), row in zip(batch, ce, strict=True):
            out[i] = row[: len(ids)].sum().item() / math.log(2)
    assert np.isfinite(out).all()
    return out


def wilson(k, n, z=1.96):
    c = (k + z * z / 2) / (n + z * z)
    h = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return [round(c - h, 3), round(c + h, 3)]


def contrasts(model, tok, device, budget, rows):
    texts = [x + y for _, p, q, a, b in rows for x in (p, q) for y in (a, b)]
    v = score(model, tok, texts, device, budget).reshape(-1, 2, 2)
    report = {}
    for (tag, *_), s in zip(rows, v, strict=True):
        r = report.setdefault(tag, [])
        r.append((s[0, 1] - s[0, 0] > 0, s[1, 0] - s[1, 1] > 0))
    out = {}
    for tag, r in report.items():
        w = np.array(r)
        k, n = int(w.sum()), w.size
        out[tag] = {"items": f"{k}/{n}", "acc": round(k / n, 3), "ci95": wilson(k, n),
                    "pairs": f"{int(w.all(axis=1).sum())}/{len(r)}"}
        print(tag, out[tag], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-corpus", action="store_true")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    budget = 16384 if device == "cuda" else 768
    model, tok = load(args.folder, device), Orgu88V2()
    from tr_pairs import pairs as small
    from tr_pairs_large import pairs as large

    result = {"folder": str(args.folder), "device": device}
    result["small"] = contrasts(model, tok, device, budget, small())
    result["large"] = contrasts(model, tok, device, budget, large())
    if not args.skip_corpus:
        domains = json.loads(Path("lm/cache/common.json").read_text())
        del domains["dev"]
        bpb = {}
        for name, texts in domains.items():
            bits = score(model, tok, texts, device, budget)
            bpb[name] = float(bits.sum() / sum(len(s.encode()) for s in texts))
            print(name, round(bpb[name], 4), flush=True)
        bpb["macro"] = float(np.mean(list(bpb.values())))
        print("macro", round(bpb["macro"], 4))
        result["bpb"] = bpb
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
