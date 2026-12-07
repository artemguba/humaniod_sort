#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
SOTR_ROOT=${SOTR_ROOT:-$(dirname -- "$REPO_ROOT")}
test -f "$SOTR_ROOT/ftp_project.json" || { echo "Run tools/create_ftp_copy.py first"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
export OMNI_KIT_ACCEPT_EULA=YES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${SOTR_SIM_GPU:-1}
export XDG_CACHE_HOME="$SOTR_ROOT/cache"
export HF_HOME="$SOTR_ROOT/cache/huggingface"
export TORCH_HOME="$SOTR_ROOT/cache/torch"
export TRITON_CACHE_DIR="$SOTR_ROOT/cache/triton"
export CUDA_CACHE_PATH="$SOTR_ROOT/cache/cuda"
export TMPDIR="$SOTR_ROOT/tmp"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$SOTR_ROOT/logs" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
PY="$SOTR_ROOT/envs/sotr_humanoid/bin/python"
"$PY" -B "$SCRIPT_DIR/fetch_assets.py" --root "$SOTR_ROOT"
"$PY" -B -u "$SCRIPT_DIR/run_check.py" --root "$SOTR_ROOT" "$@" \
    2>&1 | tee "$SOTR_ROOT/logs/g1_ftp_latest.log"
