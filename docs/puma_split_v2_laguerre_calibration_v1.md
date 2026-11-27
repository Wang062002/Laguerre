# PUMA split-v2 Laguerre calibration v1

## Purpose

Select the capacity penalty and dual-strength scale for the proposed Laguerre
reconstruction under the canonical 144/21/41 PUMA split.

## Data isolation

- The same cohort-stratified ten validation ROIs used for inference calibration
  are used for geometry calibration.
- The remaining eleven validation ROIs are not opened and are reserved for the
  next locked paired evaluation.
- The forty-one test ROIs remain sealed.
- The frozen epoch-30 checkpoint and locked `128 / 0.5 / 0.3 / 4` inference
  configuration are verified before processing.

## Grid and selection

- Capacity penalties: 1, 3, 10, 30.
- Dual scales: 0.25, 0.5, 0.75, 1.0.
- Voronoi (`alpha=0`) is the internal no-capacity ablation.
- Select the positive Laguerre setting with the highest mean calibration AJI+
  among settings whose mean PQ is not below the Voronoi mean. PQ,
  segmentation quality, smaller alpha, and smaller penalty are tie-breakers.
- If no positive setting is feasible, retain Voronoi and report that the
  capacity mechanism was not supported.

This is an internal ablation of the proposed method, not reproduction of an
external baseline.
