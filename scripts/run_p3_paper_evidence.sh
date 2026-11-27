#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/home/Jiali_Wang/workspace/cells-laguerre
RUN_ROOT=/media/Jiali_Wang/Data/cells-laguerre/runs/puma/split_v2_70_10_20
OUTPUT_DIR="$RUN_ROOT/p3/paper_evidence_v1"

cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "$OUTPUT_DIR"

python -u scripts/render_p3_paper_evidence.py \
  --output-dir "$OUTPUT_DIR" \
  2>&1 | tee "$OUTPUT_DIR/console.log"

echo "P3 PAPER EVIDENCE WORKFLOW COMPLETED"
