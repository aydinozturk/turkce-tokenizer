"""Local MLX text completion for Örgü 405M Base exported in HF layout."""

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx

here = Path(__file__).resolve().parent
if (here / "orgu.py").is_file():
    default_model = here
else:
    sys.path.insert(0, str(here.parents[1]))
    default_model = here.parents[1] / "data/orgu405/base"
from orgu import Orgu88V2


def load(folder):
    weights, meta = mx.load(str(folder / "model.safetensors"), return_metadata=True)
    cfg = json.loads((folder / "config.json").read_text())
    assert (cfg["num_hidden_layers"], cfg["vocab_size"], cfg["hidden_size"]) == (
        18,
        88000,
        1280,
    )
    assert sum(w.size for w in weights.values()) == 405387520
    assert all(w.dtype == mx.bfloat16 for w in weights.values())
    mx.eval(weights)
    return weights, meta


def batch_logits(w, ids, last=False):
    batch, t = ids.shape
    emb = w["model.embed_tokens.weight"]
    x = emb[ids]
    for i in range(18):
        prefix = f"model.layers.{i}."

        def weight(name, prefix=prefix):
            return w[prefix + name + ".weight"]

        a = mx.fast.rms_norm(x, weight("input_layernorm"), 1e-5)

        def project(name, a=a):
            return (
                (a @ weight("self_attn." + name + "_proj").T)
                .reshape(batch, t, -1, 64)
                .transpose(0, 2, 1, 3)
            )

        def rotate(z):
            return mx.fast.rope(
                z, 64, traditional=False, base=10000.0, scale=1.0, offset=0
            )

        y = mx.fast.scaled_dot_product_attention(
            rotate(project("q")),
            rotate(project("k")),
            project("v"),
            scale=0.125,
            mask="causal",
        )
        x = (
            x
            + y.transpose(0, 2, 1, 3).reshape(batch, t, -1)
            @ weight("self_attn.o_proj").T
        )
        a = mx.fast.rms_norm(x, weight("post_attention_layernorm"), 1e-5)
        gate = a @ weight("mlp.gate_proj").T
        x = (
            x
            + (gate * mx.sigmoid(gate) * (a @ weight("mlp.up_proj").T))
            @ weight("mlp.down_proj").T
        )
    if last:
        x = x[:, -1]
    return (mx.fast.rms_norm(x, w["model.norm.weight"], 1e-5) @ emb.T).astype(
        mx.float32
    )


def logits(w, ids):
    return batch_logits(w, mx.array([ids]), last=True)[0]


def complete(w, tok, prompt, n, temp):
    ids = [tok.bos, *tok.encode(prompt)]
    if len(ids) > 2048:
        raise ValueError("Girdi 2048 tokenı aşıyor.")
    for _ in range(min(n, 2048 - len(ids))):
        scores = logits(w, ids)
        scores[tok.bos] = scores[tok.pad] = -mx.inf
        if temp > 0:
            top = mx.argpartition(-scores, 39)[:40]
            token = top[mx.random.categorical(scores[top] / temp)].item()
        else:
            token = mx.argmax(scores).item()
        if token == tok.eos:
            break
        ids.append(token)
    return tok.decode(ids[1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument(
        "--folder",
        type=Path,
        default=default_model,
    )
    parser.add_argument("--tokens", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()
    mx.random.seed(73)
    weights, meta = load(args.folder)
    print(complete(weights, Orgu88V2(), args.prompt, args.tokens, args.temperature))
