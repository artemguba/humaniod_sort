#!/usr/bin/env bash
set -euo pipefail
SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OMNI_KIT_ACCEPT_EULA=YES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export XDG_CACHE_HOME="$SOTR_ROOT/cache"
export CUDA_CACHE_PATH="$SOTR_ROOT/cache/cuda"
export TMPDIR="$SOTR_ROOT/tmp"
export MPLBACKEND=Agg
mkdir -p "$SOTR_ROOT/logs/wla_control" "$CUDA_CACHE_PATH" "$TMPDIR"
env -u PYTHONPATH -u LD_LIBRARY_PATH "$SOTR_ROOT/envs/unifolm_wla/bin/python" \
    "$SCRIPT_DIR/request_actions.py" --root "$SOTR_ROOT" --check
exec env -u PYTHONPATH -u LD_LIBRARY_PATH -u CUDA_VISIBLE_DEVICES \
    "$SOTR_ROOT/envs/sotr_humanoid/bin/python" -u \
    "$SCRIPT_DIR/controller.py" --root "$SOTR_ROOT" "$@"
