#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -d openpi-base ]]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/limxdynamics/tron2_openpi.git openpi-base
fi
cd openpi-base
GIT_LFS_SKIP_SMUDGE=1 git checkout --detach 3c2cfa2a20287bebed1278ceb5ec7f4f9e463f8f
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11
