"""Print planning scenarios. No remote jobs, model downloads or training."""
import argparse
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--hourly", type=float, default=5.29)
parser.add_argument("--gpus", type=int, default=8)
args = parser.parse_args()
assert args.gpus > 0 and args.hourly >= 0
cfg = json.loads(Path(__file__).with_name("config.json").read_text())
d = cfg["hidden_size"]
kv = d * cfg["num_key_value_heads"] // cfg["num_attention_heads"]
layer = 2*d*(d+kv) + 3*d*cfg["intermediate_size"] + 2*d
n = d*cfg["vocab_size"] + layer*cfg["num_hidden_layers"] + d
print("Parameters", n)
sample = root/"data/orgu-v2/work/holdout.json"
if sample.exists():
    texts = json.loads(sample.read_text())
    sources = json.loads((root/"results/orgu88-v2-data.json").read_text())
    tokens = json.loads((root/"results/orgu88-v2.json").read_text())["results"]["orgu88_v2"]["tokens"]
    for key, docs in texts.items():
        print(key, round(tokens[key]*sources[key]["bytes"]/sum(len(s.encode()) for s in docs)))
for total in (9_057_742_428, 180_000_000_000):
    for effective_tflops in (400, 250):
        gpu_hours = 6*n*total/(effective_tflops*1e12*3600)
        print(f"{total/1e9:.3f}B tokens, {effective_tflops} TFLOP/s/GPU, "
              f"{gpu_hours:.0f} GPU-hours, {gpu_hours/args.gpus/24:.2f} days, "
              f"USD {args.hourly*gpu_hours:,.0f}")
