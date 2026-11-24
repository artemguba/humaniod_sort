#!/usr/bin/env bash
set -euo pipefail

SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SIM_PY="$SOTR_ROOT/envs/sotr_humanoid/bin/python"
WLA_PY="$SOTR_ROOT/envs/unifolm_wla/bin/python"

export OMNI_KIT_ACCEPT_EULA=YES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export XDG_CACHE_HOME="$SOTR_ROOT/cache"
export CUDA_CACHE_PATH="$SOTR_ROOT/cache/cuda"
export TMPDIR="$SOTR_ROOT/tmp"
export MPLBACKEND=Agg
mkdir -p "$SOTR_ROOT/logs/wla_probe" "$CUDA_CACHE_PATH" "$TMPDIR"

# The existing model server stays in its original terminal.
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PY" \
    "$SCRIPT_DIR/infer_once.py" --root "$SOTR_ROOT" --check

env -u DISPLAY -u PYTHONPATH -u LD_LIBRARY_PATH -u CUDA_VISIBLE_DEVICES \
    "$SIM_PY" -u "$SCRIPT_DIR/capture_obs.py" --root "$SOTR_ROOT" --gpu 1

env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PY" -u \
    "$SCRIPT_DIR/infer_once.py" --root "$SOTR_ROOT"
