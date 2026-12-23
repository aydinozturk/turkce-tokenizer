set -euo pipefail
umask 077
trap 'rc=$?; echo "$rc" > cpu.exit; if [ "$rc" = 0 ]; then touch /tmp/ready_completed; fi' EXIT
export JOB="$PWD" PYTHONPATH="$PWD:$PWD/lm/blend:$PWD/lm/pretrain:/tmp/readylibs" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=../.venv/bin/python
$py -u fetch_public.py
(cd /tmp/orgu-ref; "$JOB/$py" -u "$JOB/superset.py")
$py -u pilot_rebuild.py
$py -u reference.py >/tmp/orgu-validation.fps
$py -u dense.py
