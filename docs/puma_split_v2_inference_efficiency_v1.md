# PUMA split-v2 inference efficiency v1

This update contains two development-validation actions:

1. Correct the public calibration table labels from `epoch_1` / `formal_best`
   to `non_overlap` / `calibrated_overlap`. Both configurations use the same
   frozen epoch-30 checkpoint; only inference differs.
2. Benchmark the locked non-overlap and calibrated-overlap inference paths on
   the 11 validation ROIs held out from post-processing calibration.

The timed scope includes patch normalization, CUDA transfer, model forward
passes, tiling, and weighted fusion. TIFF decoding and metric post-processing
are excluded. Each configuration is measured three times per ROI after warm-up,
with alternating execution order. CUDA synchronization surrounds each timed
region. The hidden 41-ROI test split is counted from the manifest but no test
image or label is opened.

Expected completion markers:

```text
PUMA SPLIT-V2 INFERENCE CALIBRATION PASSED
PUMA SPLIT-V2 INFERENCE EFFICIENCY PASSED
```
