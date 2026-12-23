"""Write LlamaForCausalLM-compatible tied BF16 weights. Tokenization uses orgu.py."""

import json
import os
from pathlib import Path

import torch
from profiles import PROFILES, ROPE_THETA, T, V, YARN, rope_scaling
from safetensors.torch import save_file


def export(state, step, tokens, dest, cfg, context=T, theta=ROPE_THETA, yarn=YARN):
    D, L, FF = cfg.width, cfg.layers, cfg.ff
    dest.mkdir(parents=True, exist_ok=True)
    weights = {
        "model.embed_tokens.weight": state["emb.weight"],
        "model.norm.weight": state["final"],
    }
    for i in range(L):
        src = f"layers.{i}."
        dst = f"model.layers.{i}."
        q, k, v = state[src + "qkv.weight"].split([D, cfg.kv_width, cfg.kv_width])
        gate, up = state[src + "up.weight"].chunk(2)
        for name, w in {
            "self_attn.q_proj": q,
            "self_attn.k_proj": k,
            "self_attn.v_proj": v,
            "self_attn.o_proj": state[src + "proj.weight"],
            "mlp.gate_proj": gate,
            "mlp.up_proj": up,
            "mlp.down_proj": state[src + "down.weight"],
            "input_layernorm": state[src + "attn_norm"],
            "post_attention_layernorm": state[src + "ff_norm"],
        }.items():
            weights[dst + name + ".weight"] = w
    assert sum(x.numel() for x in weights.values()) == cfg.parameters
    data = {
        k: v.detach().to(device="cpu", dtype=torch.bfloat16, copy=True).contiguous()
        for k, v in weights.items()
    }
    config = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": D,
        "intermediate_size": FF,
        "num_hidden_layers": L,
        "num_attention_heads": cfg.heads,
        "num_key_value_heads": cfg.kv_heads,
        "max_position_embeddings": context,
        "rms_norm_eps": 1e-5,
        "rope_theta": theta,
        "vocab_size": V,
        "tie_word_embeddings": True,
        "hidden_act": "silu",
        "bos_token_id": 87997,
        "eos_token_id": 87998,
        "pad_token_id": 87999,
        "torch_dtype": "bfloat16",
    }
    if yarn is not None:
        config["rope_scaling"] = rope_scaling(yarn)
    (dest / "config.json").write_text(json.dumps(config, indent=2))
    save_file(
        data,
        dest / "model.tmp",
        metadata={"format": "pt", "step": str(step), "tokens": str(tokens)},
    )
    os.replace(dest / "model.tmp", dest / "model.safetensors")
    print("exported", step, tokens)


if __name__ == "__main__":
    import sys

    p = Path(sys.argv[1])
    ckpt = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
    export(
        ckpt["model"],
        ckpt["step"],
        ckpt["step"] * ckpt["N"],
        Path(sys.argv[2]),
        PROFILES[ckpt.get("size", "405m")],
        *(
            (ckpt.get("plan") or {}).get(k, d)
            for k, d in (("context", 2048), ("rope_theta", 10000.0), ("yarn", None))
        ),
    )
