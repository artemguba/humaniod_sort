#!/usr/bin/env bash
set -euo pipefail
SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
source "$SOTR_ROOT/sotr_wla_finetune/env.sh"
PACKAGE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -u \
  "$PACKAGE_DIR/run_batch.py" --root "$SOTR_ROOT" "$@"
