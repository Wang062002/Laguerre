#!/usr/bin/env bash
set -euo pipefail

cd /home/Jiali_Wang/workspace/cells-laguerre
source configs/paths.server.env

RUN_ROOT=/media/Jiali_Wang/Data/cells-laguerre/runs/puma/split_v2_70_10_20/final_test_v1
mkdir -p "$RUN_ROOT"

case "${1:-}" in
  "")
    python -u scripts/lock_puma_split_v2_p3_final_test.py \
      2>&1 | tee "$RUN_ROOT/protocol_lock.log"
    python -u scripts/evaluate_puma_split_v2_final_test.py \
      --mode frozen-final \
      2>&1 | tee "$RUN_ROOT/frozen_final.log"
    ;;
  --resume)
    python -u scripts/evaluate_puma_split_v2_final_test.py \
      --mode frozen-final --resume \
      2>&1 | tee -a "$RUN_ROOT/frozen_final.log"
    ;;
  *)
    echo "Usage: bash scripts/run_puma_split_v2_final_test.sh [--resume]" >&2
    echo "Exploratory tuning must call evaluate_puma_split_v2_final_test.py explicitly." >&2
    exit 2
    ;;
esac
