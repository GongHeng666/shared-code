#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "请安装 uv 后重试 https://docs.astral.sh/uv/" >&2; exit 1; }
if [[ ! -e .env ]]; then cp env.example .env; fi
if [[ ! -d openpi-base ]]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/limxdynamics/tron2_openpi.git openpi-base
fi
cd openpi-base
GIT_LFS_SKIP_SMUDGE=1 git checkout --detach 3c2cfa2a20287bebed1278ceb5ec7f4f9e463f8f
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11
