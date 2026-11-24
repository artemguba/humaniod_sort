#!/usr/bin/env bash
set -euo pipefail
SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
source "$SOTR_ROOT/sotr_wla_finetune/env.sh"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DATA_ROOT="$SOTR_ROOT/datasets/wheel_recovery_v2"
mkdir -p "$DATA_ROOT"
collect_preview() {
  env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" \
    "$SCRIPT_DIR/collect_result.py" --root "$SOTR_ROOT" --preview-only
}
trap collect_preview EXIT
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" \
  "$SCRIPT_DIR/make_runtime.py" --root "$SOTR_ROOT"
for SPEC in 11:0.03 22:0.06 33:0.09 44:0.06; do
  SEED=${SPEC%%:*}
  AMPLITUDE=${SPEC#*:}
  EPISODE_DIR="$DATA_ROOT/seed_$SEED"
  mkdir -p "$EPISODE_DIR"
  EPISODE_STATUS=$(env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -c \
    'import json,sys; from pathlib import Path; p=Path(sys.argv[1])/"metadata.json"; d=json.loads(p.read_text()) if p.exists() else {}; ok=d.get("complete",False); assert not ok or (d["recovery"]["seed"]==int(sys.argv[2]) and abs(d["recovery"]["amplitude_rad"]-float(sys.argv[3]))<1e-8), "Existing episode uses different perturbations"; print("complete" if ok else "incomplete")' \
    "$EPISODE_DIR" "$SEED" "$AMPLITUDE")
  if [ "$EPISODE_STATUS" != complete ]; then
    if [ -f "$EPISODE_DIR/metadata.json" ]; then
      mv -- "$EPISODE_DIR" "$DATA_ROOT/incomplete_seed_${SEED}_$(date +%Y%m%d_%H%M%S)"
      mkdir -p "$EPISODE_DIR"
    fi
    env -u PYTHONPATH -u LD_LIBRARY_PATH -u CUDA_VISIBLE_DEVICES "$SIM_PYTHON" -u \
      "$SCRIPT_DIR/capture_recovery.py" --root "$SOTR_ROOT" --data "$EPISODE_DIR" \
      --gpu 1 --end-time 32 --hold-seconds 2 --seed "$SEED" --amplitude "$AMPLITUDE" \
      2>&1 | tee "$EPISODE_DIR/capture.log"
  else
    printf 'REUSING_COMPLETE_EPISODE %s\n' "$EPISODE_DIR"
  fi
  env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -u \
    "$SCRIPT_DIR/dataset.py" --root "$SOTR_ROOT" --data "$EPISODE_DIR"
done
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" \
  "$SCRIPT_DIR/write_manifest.py" --root "$SOTR_ROOT"
printf 'RECOVERY_DATA_COMPLETE %s\n' "$DATA_ROOT"
