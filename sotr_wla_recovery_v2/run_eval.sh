#!/usr/bin/env bash
set -euo pipefail
SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
source "$SOTR_ROOT/sotr_wla_finetune/env.sh"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" \
  "$SCRIPT_DIR/request_actions.py" --root "$SOTR_ROOT" --check
if [ -d "$SOTR_ROOT/logs/wla_recovery_control" ]; then
  mv -- "$SOTR_ROOT/logs/wla_recovery_control" \
    "$SOTR_ROOT/logs/wla_recovery_control_$(date +%Y%m%d_%H%M%S)"
fi
env -u PYTHONPATH -u LD_LIBRARY_PATH -u CUDA_VISIBLE_DEVICES "$SIM_PYTHON" -u \
  "$SCRIPT_DIR/controller.py" --root "$SOTR_ROOT" --gui --chunks 240 --chunk-steps 5 "$@"
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -c \
  'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); assert p.exists() and json.loads(p.read_text()).get("complete"), "Policy evaluation incomplete; inspect error.txt"' \
  "$SOTR_ROOT/logs/wla_recovery_control/completion.json"
