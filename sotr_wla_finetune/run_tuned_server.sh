#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
export CUDA_VISIBLE_DEVICES=${SOTR_INFERENCE_GPU:-0}
ADAPTER_PATH=${SOTR_ADAPTER:-}
if [ -z "$ADAPTER_PATH" ]; then
  ADAPTER_PATH=$(env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -c \
    'import json,sys; from pathlib import Path; print(json.loads(Path(sys.argv[1]).read_text())["path"])' \
    "$SOTR_ROOT/runs/wheel_lora_v1/latest.json")
fi
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" \
  "$SCRIPT_DIR/make_runtime.py" --root "$SOTR_ROOT"
cd "$SOTR_ROOT/unifolm-wla"
exec env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -u \
  "$SCRIPT_DIR/wbt_server_finetuned.py" --root "$SOTR_ROOT" --adapter "$ADAPTER_PATH" "$@"
