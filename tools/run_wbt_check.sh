#!/usr/bin/env bash
set -euo pipefail
SOTR_ROOT=${SOTR_ROOT:-/mnt/data/home/guba_av/sotr_humanoid}
REPO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
WLA_PYTHON="$SOTR_ROOT/envs/unifolm_wla/bin/python"
if [ ! -x "$WLA_PYTHON" ]; then
    printf 'Missing WLA interpreter: %s\n' "$WLA_PYTHON" >&2
    exit 1
fi
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" \
  "$REPO_DIR/tools/check_source.py" --bash bash
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" \
  "$REPO_DIR/tools/deploy_server.py" --root "$SOTR_ROOT"
mkdir -p "$SOTR_ROOT/logs"
env -u PYTHONPATH -u LD_LIBRARY_PATH -u CUDA_VISIBLE_DEVICES \
  "$WLA_PYTHON" -u "$REPO_DIR/tools/wbt_parity.py" \
  --root "$SOTR_ROOT" --gpu 0 --physics-gpu 1 --samples 12 \
  --with-physics --physics-duration 60 "$@" \
  2>&1 | tee "$SOTR_ROOT/logs/wbt_parity.log"
