#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ ! -f .env ]] || source .env
exec "${R1_PYTHON:-openpi-base/.venv/bin/python}" -u base_assets.py "$@"
