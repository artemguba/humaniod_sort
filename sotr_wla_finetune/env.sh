#!/usr/bin/env bash
SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMNI_KIT_ACCEPT_EULA=YES
export HF_HOME="$SOTR_ROOT/cache/huggingface"
export TORCH_HOME="$SOTR_ROOT/cache/torch"
export TRITON_CACHE_DIR="$SOTR_ROOT/cache/triton"
export XDG_CACHE_HOME="$SOTR_ROOT/cache"
export CUDA_CACHE_PATH="$SOTR_ROOT/cache/cuda"
export TMPDIR="$SOTR_ROOT/tmp"
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
mkdir -p "$SOTR_ROOT/logs/finetune" "$SOTR_ROOT/datasets" "$SOTR_ROOT/runs" \
  "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
WLA_PYTHON="$SOTR_ROOT/envs/unifolm_wla/bin/python"
SIM_PYTHON="$SOTR_ROOT/envs/sotr_humanoid/bin/python"
