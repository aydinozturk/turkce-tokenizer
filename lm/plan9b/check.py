"""Shape-only 9B validation, followed by one optimizer step on a miniature network."""
from pathlib import Path
import sys
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from orgu import Orgu88V2

tokenizer = Orgu88V2()
cfg = LlamaConfig.from_json_file(str(Path(__file__).with_name("config.json")))
assert cfg.vocab_size == tokenizer.vocab_size
assert (cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id) == (tokenizer.bos, tokenizer.eos, tokenizer.pad)
with torch.device("meta"):
    model = LlamaForCausalLM(cfg)
assert model.lm_head.weight is model.model.embed_tokens.weight
n = sum(p.numel() for p in model.parameters())
assert n == 9084932096
print("9B meta parameters:", n)
del model

torch.manual_seed(73)
small = cfg.to_dict()
small.update(hidden_size=64, head_dim=16, num_attention_heads=4,
             num_key_value_heads=2, intermediate_size=160, num_hidden_layers=2)
tiny = LlamaForCausalLM(LlamaConfig.from_dict(small))
opt = torch.optim.AdamW(tiny.parameters(), lr=0.0003)
ids = torch.tensor([[tokenizer.bos, *tokenizer.encode("Örgü ile Türkçe bir dil modeli eğitiyoruz."), tokenizer.eos]])
loss = tiny(input_ids=ids, labels=ids).loss
loss.backward()
assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in tiny.parameters())
opt.step()
print("Miniature CPU smoke test passed. Loss:", loss.item())
