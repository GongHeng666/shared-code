#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ ! -f .env ]] || source .env
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python_bin="${R1_PYTHON:-openpi-base/.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
  echo '找不到 Python 环境，请先运行 ./setup.sh' >&2
  exit 1
fi
"$python_bin" - <<'PY'
from pathlib import Path
import os
import sys
import jax

root = Path(os.environ.get('HF_LEROBOT_HOME', '/data/seal1215'))
base = Path(os.environ.get('R1_BASE', '../tron2_models/base/pi05_base/params'))
windows = Path(os.environ.get('R1_WINDOWS', '../00_R1_windows.csv'))
paths = [windows, base / '_METADATA']
for split in ('train','val'):
    folder = root / f'seal1215_{split}_lerobotv2_1'
    paths.extend(folder / name for name in ('meta/info.json','meta/tasks.jsonl','data','videos'))
errors = []
if not os.environ.get('HF_LEROBOT_HOME'):
    errors.append('请在 .env 中设置 HF_LEROBOT_HOME')
for path in paths:
    if not path.exists():
        errors.append(f'找不到 {path}')
devices = jax.devices()
print('JAX', jax.__version__, 'CUDA_VISIBLE_DEVICES', os.environ['CUDA_VISIBLE_DEVICES'])
print('设备', [d.device_kind for d in devices])
if len(devices) != 2 or any(d.platform != 'gpu' for d in devices):
    errors.append('JAX 需要识别两张 GPU，请检查驱动及 CUDA_VISIBLE_DEVICES')
if errors:
    sys.exit('\n'.join(errors))
PY
exec ./run.sh inspect
