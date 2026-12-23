"""Offline Örgü MoE sizing, routing and gradient checks. No pretrained weights."""

import argparse
import sys
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from orgu import Orgu88V2


def check_size(cfg):
    with torch.device("meta"):
        model = Qwen2MoeForCausalLM(cfg)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    total = sum(p.numel() for p in model.parameters())
    routed = sum(
        p.numel() for name, p in model.named_parameters() if ".experts." in name
    )
    assert (
        routed
        == cfg.num_hidden_layers
        * cfg.num_experts
        * 3
        * cfg.hidden_size
        * cfg.moe_intermediate_size
    )
    # Full output projection is evaluated, so count the tied vocabulary table once.
    active = total - routed + routed // cfg.num_experts * cfg.num_experts_per_tok
    print(f"total={total:,} active={active:,} always_on={total - routed:,}")
    print(
        f"BF16={total * 2 / 2**30:.2f} GiB, FP32 AdamW + gradients + weights={total * 16 / 2**30:.2f} GiB"
    )
    assert (total, active) == (2230642688, 1003808768)


def check_routing(cfg, ids, full):
    cfg = deepcopy(cfg)
    if not full:
        cfg.hidden_size = 128
        cfg.num_hidden_layers = 2
        cfg.num_attention_heads = 2
        cfg.num_key_value_heads = 1
        cfg.moe_intermediate_size = cfg.shared_expert_intermediate_size = 64
    model = Qwen2MoeForCausalLM(cfg)
    model.train(not full)
    with torch.set_grad_enabled(not full):
        out = model(ids, labels=ids)
        ce = F.cross_entropy(out.logits[0, :-1], ids[0, 1:])
        torch.testing.assert_close(
            out.loss, ce + cfg.router_aux_loss_coef * out.aux_loss
        )
        assert torch.isfinite(out.loss)
        assert len(out.router_logits) == cfg.num_hidden_layers
        for logits in out.router_logits:
            assert logits.shape == (ids.numel(), cfg.num_experts)
            assert torch.isfinite(logits).all()
        print(
            f"layers={len(out.router_logits)} tokens={ids.numel()} CE={ce.item():.4f} aux={out.aux_loss.item():.4f}"
        )
    if full:
        return

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    out.loss.backward()
    for layer, logits in zip(model.model.layers, out.router_logits, strict=True):
        mlp = layer.mlp
        chosen = set(
            logits.detach().topk(cfg.num_experts_per_tok).indices.flatten().tolist()
        )
        for i, expert in enumerate(mlp.experts):
            grad = expert.down_proj.weight.grad
            assert (grad is not None and bool(grad.abs().sum() > 0)) == (i in chosen)
        for p in (mlp.gate.weight, mlp.shared_expert.down_proj.weight):
            assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    print("Miniature CPU optimizer step and routed/shared gradients OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full", action="store_true", help="Also run one full-size CPU forward pass"
    )
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.manual_seed(73)
    cfg = Qwen2MoeConfig.from_json_file(here / "config.json")
    tok = Orgu88V2()
    assert (cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id) == (
        tok.vocab_size,
        tok.bos,
        tok.eos,
        tok.pad,
    )
    ids = torch.tensor(
        [
            [
                tok.bos,
                *tok.encode("İzmir'den Ankara'ya giden tren saat kaçta kalkıyor?"),
                tok.eos,
            ]
        ]
    )
    check_size(cfg)
    check_routing(cfg, ids, full=False)
    if args.full:
        check_routing(cfg, ids, full=True)
