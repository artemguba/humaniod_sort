#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
export CUDA_VISIBLE_DEVICES=${SOTR_TRAIN_GPU:-0}
DATA_DIR=${SOTR_WHEEL_DATA:-$SOTR_ROOT/datasets/wheel_v1}
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -u \
  "$SCRIPT_DIR/dataset.py" --root "$SOTR_ROOT" --data "$DATA_DIR"
cd "$SOTR_ROOT/unifolm-wla"
exec env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -u \
  "$SCRIPT_DIR/train.py" --root "$SOTR_ROOT" --data "$DATA_DIR" "$@"
