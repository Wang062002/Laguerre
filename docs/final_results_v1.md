# Frozen PUMA Final-Test Results (v1)

## Status

- Protocol: `puma_split_v2_final_test_v1`
- Scientific status: `unbiased_frozen_final_test`
- Completed: 2026-11-19
- Dataset commit: `1e66208425f8fd45d0a0ade383ef072fd9e02362`
- Test set: 41 ROIs
- Seeds: 20261106, 20261107, 20261108
- Evaluation units: 123 seed–ROI pairs
- Configuration SHA-256: `ab73f6f167bcffe00c95606c9be2abf1b3fb33f8cf2dda2d3ffb0036e4f9e8a5`

The test labels were accessed only after model, inference, geometry, and statistical settings were frozen. Test access is therefore irreversible from a scientific-design perspective even though the code can technically be rerun.

## Frozen configuration

| Component | Setting |
|---|---|
| Overlap inference | stride 128, foreground 0.5, centre 0.3, NMS radius 4 |
| Full-ROI inference | foreground 0.5, centre 0.2, NMS radius 5 |
| Laguerre | capacity penalty 3.0, dual scale 1.0 |
| Transport | stride 8, epsilon 4.0, 5 iterations |
| Timing | 5 synchronized repetitions |
| Bootstrap | 10,000 paired ROI resamples, seed 20261120 |
| Noninferiority margin | 0.002 |

## Method means

| Method | Dice | AJI+ | PQ | DQ | SQ | Mean latency (ms/ROI) | p95 latency (ms/ROI) | Peak memory (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full ROI + Laguerre-5 | 0.904627 | 0.745871 | 0.706939 | 0.852377 | 0.828702 | 50.898 | 62.142 | 952.13 |
| Full ROI + Voronoi | 0.904627 | 0.742228 | 0.707206 | 0.855941 | 0.825564 | 46.803 | 54.488 | 926.09 |
| Overlap + Laguerre-5 | 0.904498 | 0.736410 | 0.699681 | 0.846466 | 0.825829 | 73.503 | 83.668 | 939.84 |
| Overlap + Voronoi | 0.904498 | 0.733451 | 0.700210 | 0.850307 | 0.822737 | 69.474 | 76.866 | 914.09 |

## End-to-end result

Compared with overlap + Voronoi, Full ROI + Laguerre-5 achieved:

- 50.898 versus 69.474 ms/ROI: 1.365× faster and 26.7% lower latency;
- 38.04 MiB additional peak GPU memory;
- AJI+ +0.012420, PQ +0.006729, DQ +0.002070, and SQ +0.005966.

This supports the engineering objective of improving speed and instance-boundary quality together while explicitly spending more GPU memory.

## Prespecified statistical contrasts

### Full-ROI pipeline minus overlap pipeline

Both arms use Laguerre-5, isolating the inference-pipeline change.

| Metric | Paired difference | 95% bootstrap CI | Wilcoxon p |
|---|---:|---:|---:|
| Dice | +0.000129 | [0.000020, 0.000243] | 0.0529 |
| AJI+ | +0.009460 | [0.007746, 0.011263] | 9.09e-12 |
| PQ | +0.007258 | [0.005636, 0.008925] | 4.07e-10 |
| DQ | +0.005911 | [0.004169, 0.007730] | 7.32e-8 |
| SQ | +0.002873 | [0.002273, 0.003504] | 6.37e-12 |

Mean per-seed speedup was 1.444× (minimum 1.439×).

### Laguerre-5 minus Voronoi at matched Full-ROI output

This contrast isolates the geometry component.

| Metric | Paired difference | 95% bootstrap CI | Wilcoxon p | Interpretation |
|---|---:|---:|---:|---|
| Dice | 0 | [0, 0] | n/a | Same foreground mask |
| AJI+ | +0.003642 | [0.002230, 0.005229] | 2.97e-6 | Supported gain |
| PQ | -0.000267 | [-0.001754, 0.001273] | 0.546 | No supported difference |
| DQ | -0.003564 | [-0.004994, -0.002150] | 2.83e-5 | Detection trade-off |
| SQ | +0.003138 | [0.002247, 0.004075] | 2.92e-9 | Supported boundary gain |

Laguerre-5 adds about 4.10 ms/ROI over matched Full-ROI Voronoi. The claim is therefore not that Laguerre alone is faster; speed comes from Full-ROI neural inference, while Laguerre improves reconstruction boundary quality.

## Integrity and limitations

- All three independently trained checkpoints were included; no retrospective best-seed selection was performed.
- The final protocol was frozen before the 41 test labels were read.
- The final run completed with `integrity_passed=true` and `passed=true`.
- Results are currently specific to the PUMA split and hardware/runtime used for the timing experiment.
- External published-method baselines are outside this repository's assigned scope and should be reported separately by the collaborating student.
