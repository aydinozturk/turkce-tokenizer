"""Load a strictly local HF export on CPU and compare top predictions with local.py."""

import argparse
import sys
from pathlib import Path

import torch
from profiles import PROFILES
from transformers import AutoModelForCausalLM

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from orgu import Orgu88V2

parser = argparse.ArgumentParser()
parser.add_argument("--folder", type=Path, default=root / "data/orgu405/base")
args = parser.parse_args()
torch.set_num_threads(4)
tok = Orgu88V2()
model, info = AutoModelForCausalLM.from_pretrained(
    args.folder, local_files_only=True, output_loading_info=True, dtype=torch.float32
)
assert not any(
    info.get(key)
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
), info
assert sum(p.numel() for p in model.parameters()) in {
    p.parameters for p in PROFILES.values()
}
assert all(torch.isfinite(p).all() for p in model.parameters())
assert model.lm_head.weight is model.model.embed_tokens.weight
prompts = [
    "Türkiye’nin başkenti",
    "Bir zamanlar küçük bir kasabada",
    "İstanbul Boğazı,",
]
with torch.inference_mode():
    for prompt in prompts:
        ids = [tok.bos, *tok.encode(prompt)]
        scores = model(torch.tensor([ids])).logits[0, -1]
        print(prompt, scores.topk(5).indices.tolist(), float(scores.max()))
        assert torch.isfinite(scores).all()
