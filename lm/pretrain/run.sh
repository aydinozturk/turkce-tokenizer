set -eu
export PYTHONPATH=.:deps
export PYTORCH_ALLOC_CONF=expandable_segments:True
while [ ! -s data/orgu-v2/work/packed.json ]; do sleep 4; done
exec python -u lm/pretrain/train.py
