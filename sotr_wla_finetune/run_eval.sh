#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" \
  "$SCRIPT_DIR/make_runtime.py" --root "$SOTR_ROOT"
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" \
  "$SCRIPT_DIR/request_actions.py" --root "$SOTR_ROOT" --check
exec env -u PYTHONPATH -u LD_LIBRARY_PATH -u CUDA_VISIBLE_DEVICES "$SIM_PYTHON" -u \
  "$SCRIPT_DIR/controller_finetuned.py" --root "$SOTR_ROOT" --gui \
  --chunks 240 --chunk-steps 5 "$@"
