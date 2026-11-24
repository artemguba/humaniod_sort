#!/usr/bin/env bash
set -euo pipefail
SOTR_ROOT=/mnt/data/home/guba_av/sotr_humanoid
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SOTR_ROOT/sotr_wla_finetune/env.sh"
# env.sh sets SCRIPT_DIR to its own directory; restore this package's directory.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RUN_DIR=${SOTR_DIAG_DIR:-$SOTR_ROOT/logs/wla_diagnose_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$RUN_DIR"
collect_result() {
  env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" \
    "$SCRIPT_DIR/collect_result.py" --root "$SOTR_ROOT" --run "$RUN_DIR"
}
trap collect_result EXIT
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" \
  "$SCRIPT_DIR/make_runtime.py" --root "$SOTR_ROOT"
for MODE in joint ee; do
  env -u PYTHONPATH -u LD_LIBRARY_PATH -u CUDA_VISIBLE_DEVICES "$SIM_PYTHON" -u \
    "$SCRIPT_DIR/oracle_runtime.py" --root "$SOTR_ROOT" --mode "$MODE" \
    --gpu 1 --chunk-steps 5 --output "$RUN_DIR/$MODE" \
    2>&1 | tee "$RUN_DIR/$MODE.log"
  env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -c \
    'import json,sys; from pathlib import Path; p=Path(sys.argv[1])/"report.json"; assert p.is_file() and json.loads(p.read_text()).get("complete"), "Oracle incomplete; inspect log / diagnostic_error.txt"' \
    "$RUN_DIR/$MODE"
done
env -u PYTHONPATH -u LD_LIBRARY_PATH "$WLA_PYTHON" -u \
  "$SCRIPT_DIR/check_policy_fit.py" --root "$SOTR_ROOT" --output "$RUN_DIR" \
  2>&1 | tee "$RUN_DIR/policy_fit.log"
printf 'DIAGNOSTICS_COMPLETE %s\n' "$RUN_DIR"
