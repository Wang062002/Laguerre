# PUMA split-v2 final protocol lock v1

> **Superseded for final execution.** This document records the earlier
> overlap-inference lock.  After P3 selected full-ROI FP32 inference, the active
> final-test protocol became `puma_split_v2_p3_final_test_v1.md`.  Do not launch
> the final test from the threshold values below.

This stage freezes the proposed method before any final-test image or label is
read.  It validates the canonical 144/21/41 split, verifies that the patch
index contains train and validation rows only, records hashes of the training
code and manifests, and freezes the following settings:

- independent training seeds: `20261106`, `20261107`, and `20261108`;
- at most 45 epochs, patience 6, minimum improvement 0.001;
- inference: stride 128, foreground threshold 0.5, centre threshold 0.3,
  NMS radius 4;
- Laguerre reconstruction: capacity penalty 3, dual scale 1, transport stride
  8, epsilon 4, and 5 transport iterations.

The three seeds are reported without retrospective best-seed selection.  The
41 test ROIs remain sealed until both new training runs finish and the complete
protocol lock passes.
