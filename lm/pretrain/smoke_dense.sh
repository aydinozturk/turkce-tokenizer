#!/usr/bin/env bash
# Inside a dedicated, externally supervised smoke pod. No deployment or downloads.
set -euo pipefail
umask 077
: "${ORGU_MIX:?}" "${ORGU_MIX_SHA256:?}" "${ORGU_SMOKE_RECEIPT:?}" "${ORGU_SCRATCH:?}"
export ORGU_SIZE=1b PYTHONPATH=.:lm/pretrain PYTHONUNBUFFERED=1
python - <<'PY'
import os,shutil,torch
from pathlib import Path
from mix import checksum,require,TOKENIZER
require(torch.cuda.device_count()==1 and any(x in torch.cuda.get_device_name() for x in ("H100","A100")),"single H100 or A100 required")
require(torch.cuda.is_bf16_supported(),"BF16 unavailable")
require(checksum(Path("models/orgu88-v2.json"))==TOKENIZER,"wrong tokenizer")
require(shutil.disk_usage(os.environ["ORGU_SCRATCH"]).free>=35_000_000_000,"scratch space")
require(not Path(os.environ["ORGU_SMOKE_RECEIPT"]).exists(),"choose a new receipt")
PY
python lm/pretrain/check.py
python lm/pretrain/check_resume.py "$ORGU_MIX" "$ORGU_SCRATCH" --pin "$ORGU_MIX_SHA256" --cuda --receipt "$ORGU_SMOKE_RECEIPT"
