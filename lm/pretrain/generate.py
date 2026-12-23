"""Sample a trusted training checkpoint or BF16 export. Requires CUDA."""

import argparse

import torch
from model import Model, strip_rope
from profiles import PROFILES

from orgu import Orgu88V2

parser = argparse.ArgumentParser()
parser.add_argument("path")
parser.add_argument("prompt")
parser.add_argument("--tokens", type=int, default=80)
args = parser.parse_args()
tok = Orgu88V2()
state = torch.load(args.path, weights_only=True, mmap=True, map_location="cpu")
plan = state.get("plan") or {}
m = Model(
    PROFILES[state.get("size", "405m")],
    plan.get("context", 2048),
    plan.get("rope_theta", 10000.0),
    plan.get("yarn"),
)
m.load_state_dict(strip_rope(state.get("model", state)))
m.cuda().eval()
torch.manual_seed(73)
ids = [tok.bos, *tok.encode(args.prompt)]
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    for _ in range(args.tokens):
        logits = m(torch.tensor([ids[-m.cos.size(0):]], device="cuda"))[0].float()
        logits[[tok.pad, tok.bos]] = -torch.inf
        values, idx = logits.topk(40)
        next_id = idx[torch.multinomial((values / 0.8).softmax(0), 1)].item()
        if next_id == tok.eos:
            break
        ids.append(next_id)
print(tok.decode(ids[1:]))
