#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/home/Jiali_Wang/workspace/cells-laguerre
RUN_ROOT=/media/Jiali_Wang/Data/cells-laguerre/runs/puma/split_v2_70_10_20
REPLICATION_ROOT="$RUN_ROOT/multiseed_laguerre_locked_evaluation_v1"

cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES=1

mkdir -p "$RUN_ROOT/multiseed_training_stability_v1"
python -u scripts/report_puma_split_v2_multiseed_training.py \
  2>&1 | tee "$RUN_ROOT/multiseed_training_stability_v1/console.log"

SEED=20261107
CHECKPOINT="$RUN_ROOT/formal_v1/seed${SEED}/best.pt"
EXPECTED_HASH=$(sha256sum "$CHECKPOINT" | awk '{print $1}')
OUTPUT_DIR="$REPLICATION_ROOT/seed${SEED}"
mkdir -p "$OUTPUT_DIR"
python -u scripts/evaluate_puma_split_v2_optimized_laguerre.py \
  --checkpoint "$CHECKPOINT" \
  --expected-checkpoint-sha256 "$EXPECTED_HASH" \
  --expected-seed "$SEED" \
  --no-require-primary-superiority \
  --bootstrap-seed 20261113 \
  --output-dir "$OUTPUT_DIR" \
  2>&1 | tee "$OUTPUT_DIR/console.log"

SEED=20261108
CHECKPOINT="$RUN_ROOT/formal_v1/seed${SEED}/best.pt"
EXPECTED_HASH=$(sha256sum "$CHECKPOINT" | awk '{print $1}')
OUTPUT_DIR="$REPLICATION_ROOT/seed${SEED}"
mkdir -p "$OUTPUT_DIR"
python -u scripts/evaluate_puma_split_v2_optimized_laguerre.py \
  --checkpoint "$CHECKPOINT" \
  --expected-checkpoint-sha256 "$EXPECTED_HASH" \
  --expected-seed "$SEED" \
  --no-require-primary-superiority \
  --bootstrap-seed 20261114 \
  --output-dir "$OUTPUT_DIR" \
  2>&1 | tee "$OUTPUT_DIR/console.log"

mkdir -p "$RUN_ROOT/multiseed_laguerre_replication_v1"
python -u scripts/report_puma_split_v2_multiseed_laguerre.py \
  2>&1 | tee "$RUN_ROOT/multiseed_laguerre_replication_v1/console.log"

echo "PUMA SPLIT-V2 MULTISEED REPLICATION WORKFLOW COMPLETED"
