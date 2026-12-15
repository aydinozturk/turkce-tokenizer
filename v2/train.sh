#!/usr/bin/env bash
set -euo pipefail
python v2/download.py
python v2/prepare.py
python v2/count.py
python v2/holdout.py
python v2/merge.py
g++ -O3 -std=c++17 v2/bpe.cpp -o data/orgu-v2/work/bpe
(cd data/orgu-v2/work && ./bpe)
python v2/select_vocab.py
