# PUMA split-v2 locked Laguerre evaluation v1

## Frozen inputs

- Dataset commit: `1e66208425f8fd45d0a0ade383ef072fd9e02362`.
- Epoch-30 checkpoint SHA-256:
  `615bd223ce50683fbd47df2be89416ecb6cc336660a0687b074622010f128b47`.
- Inference: stride 128, foreground 0.5, centre 0.3, NMS radius 4.
- Laguerre: capacity penalty 3, dual scale 1, transport stride 8,
  epsilon 4, 200 reference iterations.

## Evaluation set

The eleven validation ROIs that were not used for Laguerre geometry calibration
are evaluated once. The forty-one test ROIs remain sealed. These eleven ROIs
were not held out from checkpoint or inference selection, so the output is
development evidence rather than the final test result.

## Comparison

The proposed predicted Laguerre reconstruction is compared with its internal
no-capacity ablation, predicted Voronoi. The prespecified primary metric is
AJI+. Secondary metrics are PQ, Dice, detection quality and segmentation
quality. Effects use paired ROI bootstrap confidence intervals and an
exploratory two-sided Wilcoxon signed-rank test.

## Timing and visualization

Three synchronized repeats are used for inference, candidate extraction and
each geometry method after warm-up. Reported compute time includes image TIFF
decode, neural inference, candidate extraction and reconstruction, but excludes
label I/O and metric computation. Qualitative instance-only panels use a white
background for non-nuclear pixels.
