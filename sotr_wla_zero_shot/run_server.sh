#!/usr/bin/env bash
set -euo pipefail
SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
source "$SOTR_ROOT/sotr_wla_finetune/env.sh"
PACKAGE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CUDA_VISIBLE_DEVICES=${SOTR_INFERENCE_GPU:-0}
cd "$SOTR_ROOT/unifolm-wla"
exec env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -u \
  "$PACKAGE_DIR/wbt_server.py" --root "$SOTR_ROOT" "$@"
