#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" \
  "$SCRIPT_DIR/make_runtime.py" --root "$SOTR_ROOT"
DATA_DIR=${SOTR_WHEEL_DATA:-$SOTR_ROOT/datasets/wheel_v1}
if ! env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -c \
  'import json,sys; from pathlib import Path; p=Path(sys.argv[1])/"metadata.json"; sys.exit(0 if p.is_file() and json.loads(p.read_text()).get("complete") else 1)' "$DATA_DIR"; then
  env -u PYTHONPATH -u LD_LIBRARY_PATH -u CUDA_VISIBLE_DEVICES "$SIM_PYTHON" -u \
    "$SCRIPT_DIR/capture_teacher.py" --root "$SOTR_ROOT" --data "$DATA_DIR" \
    --gpu 1 --end-time 32 --hold-seconds 2 "$@"
fi
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -u \
  "$SCRIPT_DIR/dataset.py" --root "$SOTR_ROOT" --data "$DATA_DIR"
