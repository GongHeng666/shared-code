#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ ! -f .env ]] || source .env
upi="${R5_OPENPI:-$PWD/openpi-base}"
[[ $(git -C "$upi" rev-parse HEAD) == 3c2cfa2a20287bebed1278ceb5ec7f4f9e463f8f && -z $(git -C "$upi" status --porcelain) ]] || {
  echo 'Check openpi-base revision and changes' >&2; exit 1;
}
export PYTHONPATH="$upi/src:$upi:$upi/packages/openpi-client/src"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ${1:-} == check ]]; then export JAX_PLATFORMS=cpu; fi
exec "${R1_PYTHON:-$upi/.venv/bin/python}" -u train_r5.py "$@"
