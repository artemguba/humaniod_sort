#!/usr/bin/env bash
set -euo pipefail
SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$SOTR_ROOT/cache/huggingface"
export TORCH_HOME="$SOTR_ROOT/cache/torch"
export TRITON_CACHE_DIR="$SOTR_ROOT/cache/triton"
export XDG_CACHE_HOME="$SOTR_ROOT/cache"
export TMPDIR="$SOTR_ROOT/tmp"
export MPLBACKEND=Agg
cd "$SOTR_ROOT/unifolm-wla"
exec env -u PYTHONPATH -u LD_LIBRARY_PATH "$SOTR_ROOT/envs/unifolm_wla/bin/python" -u \
    "$SCRIPT_DIR/wbt_server.py" --root "$SOTR_ROOT" "$@"
