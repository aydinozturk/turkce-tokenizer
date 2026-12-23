"""Örgü MoE SFT adapter and offline wiring test. Never executes calls or saves weights."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM


def loss_for_row(model, row):
    """One unpadded dialogue. Only project states preceding supervised tokens."""
    cfg = model.config
    if len(row["input_ids"]) > cfg.max_position_embeddings:
        raise ValueError("Row exceeds model context")
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=device)
    labels = torch.tensor(row["labels"], dtype=torch.long, device=device)
    pos = torch.where(labels != -100)[0]
    if not len(pos) or pos[0] == 0 or not torch.equal(labels[pos], ids[0, pos]):
        raise ValueError("Invalid assistant labels")
    out = model(ids, logits_to_keep=pos - 1, use_cache=False, output_router_logits=True)
    ce = F.cross_entropy(out.logits[0].float(), labels[pos])
    return ce, out.aux_loss


def smoke(folder, full):
    limit = json.loads((folder / "report.json").read_text())["limit"]
    cfg = Qwen2MoeConfig.from_json_file(
        Path(__file__).resolve().parents[1] / "plan_moe/config.json"
    )
    if limit > cfg.max_position_embeddings:
        raise ValueError("Use the short export with the current MoE configuration")
    with (folder / f"sft-{limit}-train.jsonl").open() as f:
        row = next(
            r for r in map(json.loads, f) if r["labels"].count(cfg.eos_token_id) >= 2
        )
    print(
        "train example length",
        len(row["input_ids"]),
        "targets",
        sum(x != -100 for x in row["labels"]),
    )
    if not full:
        cfg.hidden_size = 128
        cfg.num_hidden_layers = 2
        cfg.num_attention_heads = 2
        cfg.num_key_value_heads = 1
        cfg.moe_intermediate_size = cfg.shared_expert_intermediate_size = 64
    torch.manual_seed(73)
    torch.set_num_threads(6)
    model = Qwen2MoeForCausalLM(cfg)
    model.train(not full)
    with torch.set_grad_enabled(not full):
        ce, aux = loss_for_row(model, row)
        loss = ce + cfg.router_aux_loss_coef * aux
        assert torch.isfinite(loss)
        print("layers", cfg.num_hidden_layers, "CE", ce.item(), "aux", aux.item())
    if not full:
        with torch.no_grad():
            baseline = model(
                torch.tensor([row["input_ids"]]), labels=torch.tensor([row["labels"]])
            ).loss
            torch.testing.assert_close(loss, baseline)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        print("Reference loss and miniature SFT step OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--full", action="store_true", help="Full-size forward pass only"
    )
    args = parser.parse_args()
    smoke(args.folder, args.full)
