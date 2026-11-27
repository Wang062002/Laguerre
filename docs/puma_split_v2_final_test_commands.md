# PUMA split-v2 final-test deployment commands

## 1. Install and verify the patch

```bash
cd /home/Jiali_Wang/workspace/cells-laguerre
unzip -o /home/Jiali_Wang/puma_split_v2_final_test_patch_2026-11-19.zip -d .

conda activate cells-laguerre
source configs/paths.server.env

python -m py_compile \
  scripts/lock_puma_split_v2_p3_final_test.py \
  scripts/evaluate_puma_split_v2_final_test.py
bash -n scripts/run_puma_split_v2_final_test.sh
```

## 2. Recommended: run the unbiased frozen final test first

```bash
RUN_ROOT=/media/Jiali_Wang/Data/cells-laguerre/runs/puma/split_v2_70_10_20/final_test_v1
mkdir -p "$RUN_ROOT"

CUDA_VISIBLE_DEVICES=1 nohup bash scripts/run_puma_split_v2_final_test.sh \
  > "$RUN_ROOT/workflow.log" 2>&1 &
echo $! | tee "$RUN_ROOT/workflow.pid"
tail -f "$RUN_ROOT/workflow.log"
```

Pressing `Ctrl+C` only exits `tail`; it does not stop the background job.

The frozen result is written to:

```text
/media/Jiali_Wang/Data/cells-laguerre/runs/puma/split_v2_70_10_20/final_test_v1/frozen_final
```

## 3. Resume an interrupted frozen run

```bash
RUN_ROOT=/media/Jiali_Wang/Data/cells-laguerre/runs/puma/split_v2_70_10_20/final_test_v1

CUDA_VISIBLE_DEVICES=1 nohup bash scripts/run_puma_split_v2_final_test.sh --resume \
  > "$RUN_ROOT/frozen_resume_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
echo $! | tee "$RUN_ROOT/frozen_resume.pid"
```

Resume accepts only the identical configuration hash and skips complete
seed-ROI units.  It is a technical restart, not parameter tuning.

## 4. Test-adaptive exploratory tuning

Run this only after the frozen result if an unbiased final result is required.
Each parameter combination must have a new run name.

```bash
RUN_ROOT=/media/Jiali_Wang/Data/cells-laguerre/runs/puma/split_v2_70_10_20/final_test_v1
RUN_NAME=center018_nms5_penalty3

CUDA_VISIBLE_DEVICES=1 nohup python -u \
  scripts/evaluate_puma_split_v2_final_test.py \
  --mode exploratory-tuning \
  --run-name "$RUN_NAME" \
  --acknowledge-test-adaptation \
  --foreground-threshold 0.5 \
  --center-threshold 0.18 \
  --nms-radius 5 \
  --capacity-penalty 3 \
  --dual-scale 1 \
  --transport-stride 8 \
  --transport-epsilon 4 \
  --transport-iterations 5 \
  > "$RUN_ROOT/exploratory_${RUN_NAME}.log" 2>&1 &
echo $! | tee "$RUN_ROOT/exploratory_${RUN_NAME}.pid"
tail -f "$RUN_ROOT/exploratory_${RUN_NAME}.log"
```

Exploratory results are written to:

```text
final_test_v1/exploratory_tuning/<run-name>
```

and permanently labelled `test_adaptive_exploratory_not_final`.  Their
configuration history is appended to
`final_test_v1/exploratory_tuning_registry.jsonl`.

To resume an exploratory run, repeat the exact same command with `--resume`.
Changing any override requires a new run name.

If exploratory tuning is started before the frozen run, the program refuses to
create a later result labelled as an unbiased frozen final test.
