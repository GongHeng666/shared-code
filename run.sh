#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ ! -f .env ]] || source .env
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTHONPATH="$PWD/openpi-base/src:$PWD/openpi-base:$PWD/openpi-base/packages/openpi-client/src"
[[ $(git -C openpi-base rev-parse HEAD) == 3c2cfa2a20287bebed1278ceb5ec7f4f9e463f8f && -z $(git -C openpi-base status --porcelain) ]] || { echo 'Check openpi-base revision and changes' >&2; exit 1; }
exec "${R1_PYTHON:-openpi-base/.venv/bin/python}" -u r1.py "$@"
