#!/usr/bin/env bash
set -euo pipefail
SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
source "$SOTR_ROOT/sotr_wla_finetune/env.sh"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CUDA_VISIBLE_DEVICES=${SOTR_INFERENCE_GPU:-0}
ADAPTER_PATH=${SOTR_ADAPTER:-}
if [ -z "$ADAPTER_PATH" ]; then
  ADAPTER_PATH=$(env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -c \
    'import json,sys; from pathlib import Path; print(json.loads(Path(sys.argv[1]).read_text())["path"])' \
    "$SOTR_ROOT/runs/wheel_lora_v2/latest.json")
fi
cd "$SOTR_ROOT/unifolm-wla"
exec env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -u \
  "$SCRIPT_DIR/wbt_server.py" --root "$SOTR_ROOT" --adapter "$ADAPTER_PATH" "$@"
