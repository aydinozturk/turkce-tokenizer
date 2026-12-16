set -eu
export PYTHONPATH=.:v2:deps
while [ ! -s data/orgu-v2/work/counts.json ]; do sleep 5; done
python -u lm/pretrain/pack.py
