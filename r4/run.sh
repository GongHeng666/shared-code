#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ ! -f .env ]] || source .env
export R1_RUNS="${R1_RUNS:-$PWD/runs}"
export R1_BASE="${R1_BASE:-$PWD/.models/pi05_base/params}"
upi="${R4_OPENPI:-$PWD/openpi-base}"
py="${R1_PYTHON:-$upi/.venv/bin/python}"
export PYTHONPATH="$PWD/r4:$PWD:$upi/src:$upi:$upi/packages/openpi-client/src"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 WANDB_MODE=offline
export PYTHONUNBUFFERED=1
folder="$R1_RUNS/R4-B-Mix-42"
cmd="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$cmd" in
  status|plot|verify)
    case "$cmd" in
      status) exec "$py" r4/status.py "$@" ;;
      plot) exec "$py" r4/loss_plot.py "$@" ;;
      verify) exec "$py" r4/verify_saved.py "$@" ;;
    esac ;;
  check|train|serve|test) ;;
  *) echo 'Usage: ./r4/run.sh {check|train [--to STEP]|test|status|plot [--watch]|verify STEP|serve CHECKPOINT [--smoke-test]}' >&2; exit 2 ;;
esac
[[ $(git -C "$upi" rev-parse HEAD) == 3c2cfa2a20287bebed1278ceb5ec7f4f9e463f8f && -z $(git -C "$upi" status --porcelain) ]] || { echo "Check openpi-base revision and changes" >&2; exit 1; }
if [[ "$cmd" == test ]]; then
  export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
  "$py" r4/check.py
  "$py" r4/check_guard.py
  for n in 4 8; do
    XLA_FLAGS="--xla_force_host_platform_device_count=$n" "$py" r4/check_mesh.py "$n"
  done
  exit 0
fi
export CUDA_VISIBLE_DEVICES="${R4_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.88}"
if [[ "$cmd" == serve ]]; then exec "$py" r4/serve.py "$@"; fi
: "${HF_LEROBOT_HOME:?set HF_LEROBOT_HOME}" "${R1_WINDOWS:?set R1_WINDOWS}"
IFS=, read -r -a ids <<< "$CUDA_VISIBLE_DEVICES"
case "${#ids[@]}" in 2|4|8) ;; *) echo 'Set R4_GPUS to 2, 4 or 8 assigned GPU IDs' >&2; exit 2 ;; esac
export R4_DEVICE_COUNT="${#ids[@]}"
if [[ "$cmd" == check ]]; then
  "$py" base_assets.py --verify-only
  exec "$py" r4/check_mix.py
fi
mkdir -p "$folder"
exec 9>"$folder/job.lock"
flock -n 9 || { echo "Training directory is locked"; exit 1; }
exec >>"$folder/train.log" 2>&1
echo "launch $(date -Is) commit=$(git rev-parse HEAD) devices=$CUDA_VISIBLE_DEVICES"
trap 'echo "exit $? $(date -Is)"' EXIT
"$py" r4/train_b.py "$@"
