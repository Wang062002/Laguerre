# PUMA split-v2 transport iteration optimization v1

This stage optimizes only the numerical iteration count of the already locked
Laguerre solver. The epoch-30 model, inference configuration, capacity penalty
3, dual scale 1, transport stride 8 and epsilon 4 remain frozen.

The candidates are 5, 10, 25, 50, 100 and the 200-iteration reference. The
same ten calibration ROIs used for geometry selection are used here. The eleven
geometry-evaluation ROIs and all forty-one test ROIs remain unopened.

The selected count is the smallest candidate satisfying all of the following
against the 200-iteration reference:

- mean AJI+, PQ and SQ loss no greater than 0.0001;
- minimum foreground-pixel hard-assignment agreement at least 0.9999;
- relaxed source-row error below 1e-4;
- mean capacity-relative-L1 residual excess no greater than 0.005.

Five synchronized repetitions are used for solver and hard-assignment timing.
The selected count is an engineering acceleration setting, not a new model or
statistical quality hypothesis.
