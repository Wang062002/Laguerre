# Cells as Laguerre Cells

An experimental nuclei instance-segmentation pipeline that combines a compact multitask neural network with capacity-aware Laguerre reconstruction. The project asks a practical question: can we improve instance-boundary quality without giving up fast full-ROI inference?

The current primary dataset is **PUMA**. All reported final results use a fixed **70/10/20 split** (144 training, 21 validation, and 41 test ROIs) and three independently trained random seeds.

> 中文概述：本项目面向病理图像细胞核实例分割，神经网络预测前景、中心与面积，随后用带容量约束的 Laguerre 几何完成实例重建。当前正式结果全部基于 PUMA 固定 7:1:2 划分，测试集仅在配置冻结后使用。

## Final result

The frozen final test evaluated 41 PUMA test ROIs with three seeds (123 seed–ROI units). The proposed end-to-end configuration is `fullroi_laguerre`.

| Method | Latency, mean (ms/ROI) | Peak GPU memory (MiB) | Dice | AJI+ | PQ | DQ | SQ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full ROI + Laguerre-5** | **50.90** | 952.13 | **0.90463** | **0.74587** | 0.70694 | 0.85238 | **0.82870** |
| Full ROI + Voronoi | 46.80 | 926.09 | **0.90463** | 0.74223 | **0.70721** | **0.85594** | 0.82556 |
| Overlap + Laguerre-5 | 73.50 | 939.84 | 0.90450 | 0.73641 | 0.69968 | 0.84647 | 0.82583 |
| Overlap + Voronoi | 69.47 | 914.09 | 0.90450 | 0.73345 | 0.70021 | 0.85031 | 0.82274 |

Compared with the conventional overlap + Voronoi pipeline, Full ROI + Laguerre-5 is **1.365× faster** (26.7% lower latency) while improving AJI+ by **0.01242**, PQ by **0.00673**, DQ by **0.00207**, and SQ by **0.00597**. It uses about 38 MiB more peak GPU memory.

The component-level comparison must be interpreted separately. At the same Full ROI neural output, Laguerre-5 adds 4.10 ms relative to Voronoi but improves:

- AJI+ by **0.00364** (95% CI 0.00223–0.00523, paired Wilcoxon p=2.97e-6).
- SQ by **0.00314** (95% CI 0.00225–0.00408, p=2.92e-9).
- PQ changes by -0.00027 and is not statistically significant (p=0.546).
- DQ changes by -0.00356; the gain is therefore boundary/segmentation quality, not detection quality.

![Frozen final-test summary](docs/assets/final_test_summary.png)

See [docs/final_results_v1.md](docs/final_results_v1.md) for the protocol, uncertainty estimates, hashes, and interpretation boundaries.

## Method

The model predicts four complementary representations from a histology image:

1. foreground probability;
2. nucleus-centre heatmap;
3. per-instance capacity (area);
4. discriminative embeddings.

Candidate centres define cells. Voronoi reconstruction assigns each foreground location to the nearest centre. Laguerre reconstruction adds learned capacity information, shifting boundaries so that unequal-sized neighbouring nuclei are represented more faithfully. The final geometry uses five transport iterations (`Laguerre-5`); a prior equivalence experiment found pixel agreement of 0.999957 with the 200-iteration reference and a maximum mean metric difference of 5.9e-6.

The frozen final configuration is:

```text
neural inference: full 1024 x 1024 ROI, FP32
foreground threshold: 0.5
centre threshold: 0.2
NMS radius: 5
capacity penalty: 3.0
dual scale: 1.0
transport stride: 8
transport epsilon: 4.0
transport iterations: 5
```

## Data protocol

- Dataset: PUMA, 206 released 1024×1024 ROIs.
- Fixed split: 144 train / 21 validation / 41 test.
- Dataset/split commit: `1e66208425f8fd45d0a0ade383ef072fd9e02362`.
- Training seeds: `20261106`, `20261107`, and `20261108`.
- Model selection and post-processing calibration used validation data only.
- The 41 test ROIs were read only after the protocol was frozen.
- Final scientific status: `unbiased_frozen_final_test`.

The three training runs were stable: validation foreground IoU was 0.82436 ± 0.00063 and centre F1 was 0.86958 ± 0.00632 (mean ± sample SD). Best epochs were 30, 21, and 31.

Raw PUMA imagery, annotations, checkpoints, and run directories are intentionally not committed. Obtain the dataset separately and preserve the fixed split manifest before reproducing the experiments.

## Repository layout

```text
configs/       experiment and path configuration
docs/          protocols, result notes, and frozen-test documentation
environment/   dependency lists and server setup helper
scripts/       data preparation, training, calibration, evaluation, and reporting
src/           reusable data, model, inference, geometry, and metric modules
tests/         unit tests for geometry, transport, targets, data, and metrics
```

## Environment

The reference server used Python 3.10 and CUDA-enabled PyTorch. Create a local path file first:

```bash
cp configs/paths.server.env.example configs/paths.server.env
# edit configs/paths.server.env for your machine
```

Install PyTorch for the CUDA version available on your system, then install the remaining dependencies:

```bash
python -m pip install -r environment/requirements-server.txt
export PYTHONPATH="$PWD/src"
python -m pytest -q
```

Many historical experiment scripts preserve the original server defaults for provenance. Prefer explicit `--run-dir`, `--output-dir`, and dataset/index arguments, or adapt the path constants/configuration before running on another machine.

## Reproduction path

The principal PUMA split-v2 workflow is documented in chronological order:

1. [Shared split protocol](docs/puma_split_v2_protocol_v1.md)
2. [One-epoch integration pilot](docs/puma_split_v2_pilot_v1.md)
3. [Formal multitask training](docs/puma_split_v2_formal_v1.md)
4. [Inference calibration](docs/puma_split_v2_inference_calibration_v1.md)
5. [Inference efficiency](docs/puma_split_v2_inference_efficiency_v1.md)
6. [Laguerre calibration](docs/puma_split_v2_laguerre_calibration_v1.md)
7. [Transport-iteration optimization](docs/puma_split_v2_transport_iteration_optimization_v1.md)
8. [Multi-seed stability](docs/puma_split_v2_multiseed_stability_v1.md)
9. [Final protocol lock and frozen test](docs/puma_split_v2_p3_final_test_v1.md)

The final test entry point is `scripts/run_puma_split_v2_final_test.sh`. It supports an identical-configuration `--resume`; test-adaptive threshold changes are deliberately labelled exploratory and must not be reported as the unbiased final result.

## Project scope

This repository contains the proposed model, its internal ablations, and the evidence needed to support the Laguerre reconstruction claim. Reproduction of unrelated external baseline models is handled separately by the collaborating student and is not the focus of this repository.

No license has been selected yet. Until one is added, the default copyright restrictions apply.
