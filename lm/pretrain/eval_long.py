"""Per-position loss of an exported Örgü model at long context under several RoPE settings.

Usage: eval_long.py MODEL_DIR TOKENS.jsonl OUT.json LENGTH '[["name", theta, rope_scaling|null], ...]'
TOKENS.jsonl holds {"input_ids": [...]} rows (for example data/sem-mcp/final-16384/*.jsonl);
the first 12 rows at least LENGTH long are scored. Uses MPS, CUDA or CPU.
"""
import json, sys, time, torch, numpy as np
from transformers import LlamaConfig, LlamaForCausalLM
H, SFT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
L = int(sys.argv[4]) if len(sys.argv) > 4 else 8192
seqs = []
for line in open(SFT):
    ids = json.loads(line)["input_ids"]
    if len(ids) >= L: seqs.append(ids[:L])
    if len(seqs) == 12: break
print("seqs", len(seqs), flush=True)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
B = [0, 1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384]
res = {}
VARIANTS = json.loads(sys.argv[5]) if len(sys.argv) > 5 else [["base10k", 1e4, None], ["base500k", 5e5, None]]
for name, theta, scaling in VARIANTS:
    cfg = LlamaConfig.from_pretrained(H)
    cfg.rope_theta, cfg.max_position_embeddings, cfg.rope_scaling = theta, L, scaling
    cfg._attn_implementation = "sdpa"
    m = LlamaForCausalLM.from_pretrained(H, config=cfg, torch_dtype=torch.bfloat16).to(dev).eval()
    tot = np.zeros(L - 1); t0 = time.time()
    with torch.no_grad():
        for s in seqs:
            x = torch.tensor([s], device=dev)
            logits = m(x).logits[0, :-1].float()
            tot += torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="none").cpu().numpy()
    tot /= len(seqs)
    res[name] = {f"{a}-{b}": round(float(tot[a:b].mean()), 4) for a, b in zip(B, B[1:]) if b <= L}
    print(name, res[name], f"{time.time()-t0:.0f}s", flush=True)
    del m
json.dump({"L": L, "n": len(seqs), "loss": res}, open(OUT, "w"), indent=1)
