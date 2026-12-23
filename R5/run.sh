#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
set -a
[[ ! -f .env ]] || source .env
set +a
upi="${R5_OPENPI:-$PWD/openpi-base}"
py="${R5_PYTHON:-$upi/.venv/bin/python}"
rev=3c2cfa2a20287bebed1278ceb5ec7f4f9e463f8f
if [[ ${1:-} == setup ]]; then
  if [[ ! -e "$upi" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/limxdynamics/tron2_openpi.git "$upi"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$upi" checkout --detach "$rev"
  fi
  [[ $(git -C "$upi" rev-parse HEAD) == "$rev" ]] || { echo "Expected OpenPI $rev" >&2; exit 1; }
  (cd "$upi" && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11)
  exec "$py" src/base_assets.py
fi
[[ $(git -C "$upi" rev-parse HEAD) == "$rev" ]] || { echo "Expected OpenPI $rev" >&2; exit 1; }
overlay=$(mktemp -d)
trap 'rm -rf -- "$overlay"' EXIT
git -C "$upi" archive "$rev" src/openpi scripts packages/openpi-client/src | tar -x -C "$overlay"
patch -s -F 0 -d "$overlay" -p1 < src/stage4.patch
export PYTHONPATH="$PWD/src:$overlay/src:$overlay:$overlay/packages/openpi-client/src"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:-}" in
  check|test) export JAX_PLATFORMS=cpu ;;
  train) ;;
  *) echo 'Usage: ./run.sh check|train --data /data/R5_1223_94 [--to 100] | setup | test' >&2; exit 2 ;;
esac
if [[ $1 == test ]]; then
  "$py" -m unittest test_r5 test_stage4
else
  "$py" -u src/train_r5.py "$@"
fi
