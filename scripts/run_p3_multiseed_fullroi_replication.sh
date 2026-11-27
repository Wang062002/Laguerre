#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/home/Jiali_Wang/workspace/cells-laguerre
RUN_ROOT=/media/Jiali_Wang/Data/cells-laguerre/runs/puma/split_v2_70_10_20
P3_ROOT="$RUN_ROOT/p3"
REPLICATION_ROOT="$P3_ROOT/multiseed_full_roi_laguerre_locked_v1"

cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

for SEED in 20261107 20261108; do
  CHECKPOINT="$RUN_ROOT/formal_v1/seed${SEED}/best.pt"
  case "$SEED" in
    20261107) EXPECTED_HASH=83a14d42b0aa17e13f575c08a6591f4fb06e9dae6b2e51a38454a40ef2400b51 ;;
    20261108) EXPECTED_HASH=db64486cd6d2c858d456658c1518551a3fb131b08f22de640726c1ccbb07e65a ;;
    *) echo "Unexpected seed: $SEED" >&2; exit 2 ;;
  esac
  ACTUAL_HASH=$(sha256sum "$CHECKPOINT" | awk '{print $1}')
  if [[ "$ACTUAL_HASH" != "$EXPECTED_HASH" ]]; then
    echo "Checkpoint SHA-256 mismatch for seed $SEED: $ACTUAL_HASH" >&2
    exit 2
  fi
  OUTPUT_DIR="$REPLICATION_ROOT/seed${SEED}"
  mkdir -p "$OUTPUT_DIR"
  python -u scripts/evaluate_p3_full_roi_laguerre.py \
    --checkpoint "$CHECKPOINT" \
    --expected-checkpoint-sha256 "$EXPECTED_HASH" \
    --expected-seed "$SEED" \
    --bootstrap-seed "$((20261118 + SEED - 20261106))" \
    --output-dir "$OUTPUT_DIR" \
    2>&1 | tee "$OUTPUT_DIR/console.log"
done

OUTPUT_DIR="$P3_ROOT/multiseed_full_roi_laguerre_replication_v1"
mkdir -p "$OUTPUT_DIR"
python -u scripts/report_p3_multiseed_fullroi_laguerre.py \
  --output-dir "$OUTPUT_DIR" \
  2>&1 | tee "$OUTPUT_DIR/console.log"

echo "P3 MULTISEED FULL-ROI REPLICATION WORKFLOW COMPLETED"
