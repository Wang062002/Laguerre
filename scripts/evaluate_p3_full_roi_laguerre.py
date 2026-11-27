"""Locked P3.1 end-to-end comparison of overlap and full-ROI Laguerre.

The full-ROI neural configuration was selected on ten calibration ROIs by
``run_p3_full_roi_inference.py``.  This script uses only the eleven held-out
validation ROIs and the already locked five-iteration Laguerre solver.  Hidden
test images and labels are never opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
import tifffile  # noqa: E402
import torch  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from calibrate_puma_split_v2_inference import (  # noqa: E402
    CHECKPOINT_SHA256,
    DATASET_COMMIT,
)
from calibrate_puma_split_v2_laguerre import prepare_geometry  # noqa: E402
from cells_laguerre.evaluation import evaluate_instances  # noqa: E402
from cells_laguerre.inference import InferenceSpec, infer_roi  # noqa: E402
from evaluate_puma_full_roi import load_model, save_figure  # noqa: E402
from evaluate_puma_split_v2_laguerre import (  # noqa: E402
    reconstruct_laguerre,
    reconstruct_voronoi,
    synchronized_repeats,
)


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
PROTOCOL = "puma_p3_full_roi_laguerre_locked_v1"
METHODS = [
    "overlap_voronoi", "overlap_laguerre5",
    "fullroi_voronoi", "fullroi_laguerre5",
]
METRICS = ["dice", "aji_plus", "pq", "detection_quality", "segmentation_quality"]


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    manifest = storage / "datasets/manifests/puma"
    run_root = storage / "runs/puma/split_v2_70_10_20"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits", type=Path,
        default=manifest / "split_v2_70_10_20/splits_v2.csv",
    )
    parser.add_argument(
        "--evidence-split", type=Path,
        default=run_root / "inference_calibration_v1/evidence_split.csv",
    )
    parser.add_argument(
        "--overlap-inference", type=Path,
        default=run_root / "inference_calibration_v1/selected_configuration.json",
    )
    parser.add_argument(
        "--p3-selection", type=Path,
        default=run_root / "p3/full_roi_inference_v1/selected_configuration.json",
    )
    parser.add_argument(
        "--p3-summary", type=Path,
        default=run_root / "p3/full_roi_inference_v1/summary.json",
    )
    parser.add_argument(
        "--optimized-laguerre", type=Path,
        default=run_root / "transport_iteration_optimization_v1/selected_optimized_laguerre_configuration.json",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=run_root / "formal_v1/seed20261106/best.pt",
    )
    parser.add_argument(
        "--expected-checkpoint-sha256", default=CHECKPOINT_SHA256,
        help="Required hash of the explicitly selected seed checkpoint.",
    )
    parser.add_argument("--expected-seed", type=int, default=20261106)
    parser.add_argument("--assignment-chunk-size", type=int, default=65536)
    parser.add_argument("--timing-repetitions", type=int, default=5)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261118)
    parser.add_argument("--quality-noninferiority-margin", type=float, default=0.002)
    parser.add_argument(
        "--output-dir", type=Path,
        default=run_root / "p3/full_roi_laguerre_locked_v1",
    )
    return parser.parse_args()


def bootstrap_effect(values: np.ndarray, repetitions: int, seed: int):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(repetitions, len(values)))
    draws = values[indices].mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def summarize_effects(metrics: pd.DataFrame, repetitions: int, seed: int) -> pd.DataFrame:
    contrasts = [
        ("FullROI Laguerre-5 minus overlap Laguerre-5", "overlap_laguerre5", "fullroi_laguerre5"),
        ("FullROI Laguerre-5 minus FullROI Voronoi", "fullroi_voronoi", "fullroi_laguerre5"),
        ("Overlap Laguerre-5 minus overlap Voronoi", "overlap_voronoi", "overlap_laguerre5"),
    ]
    rows = []
    for metric_index, metric in enumerate(METRICS):
        pivot = metrics.pivot(index="image_id", columns="method", values=metric).dropna()
        for contrast_index, (name, before_name, after_name) in enumerate(contrasts):
            before = pivot[before_name].to_numpy(float)
            after = pivot[after_name].to_numpy(float)
            difference = after - before
            mean, low, high = bootstrap_effect(
                difference, repetitions, seed + 101 * metric_index + contrast_index
            )
            p_value = None if np.all(difference == 0) else float(wilcoxon(after, before).pvalue)
            rows.append({
                "metric": metric, "contrast": name, "n_rois": len(pivot),
                "paired_difference": mean, "ci_low": low, "ci_high": high,
                "wilcoxon_p_value": p_value,
            })
    return pd.DataFrame(rows)


def plot_results(metrics: pd.DataFrame, timing: pd.DataFrame, path: Path) -> Path:
    metric_means = metrics.groupby("method")[METRICS].mean().reindex(METHODS)
    timing_means = timing.groupby("method").end_to_end_compute_ms.mean().reindex(METHODS)
    labels = ["Overlap\nVoronoi", "Overlap\nLaguerre-5", "Full ROI\nVoronoi", "Full ROI\nLaguerre-5"]
    colors = ["#9AA5B1", "#4C78A8", "#F2A541", "#009E73"]
    figure, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    bars = axes[0].bar(labels, timing_means, color=colors)
    axes[0].bar_label(bars, fmt="%.1f ms", padding=3, fontsize=8)
    axes[0].set_ylabel("Mean end-to-end compute / ROI")
    axes[0].set_title("Complete inference latency")
    x = np.arange(len(METHODS))
    width = 0.35
    axes[1].bar(x - width/2, metric_means.aji_plus, width, color="#0072B2", label="AJI+")
    axes[1].bar(x + width/2, metric_means.pq, width, color="#E69F00", label="PQ")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0.65, 0.77)
    axes[1].set_title("Instance quality")
    axes[1].legend(fontsize=8)
    axes[2].bar(x - width/2, metric_means.detection_quality, width, color="#CC79A7", label="DQ")
    axes[2].bar(x + width/2, metric_means.segmentation_quality, width, color="#009E73", label="SQ")
    axes[2].set_xticks(x, labels)
    axes[2].set_ylim(0.78, 0.88)
    axes[2].set_title("Detection versus boundary quality")
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.grid(axis="y", alpha=0.22)
    figure.suptitle("PUMA P3.1 locked full-ROI Laguerre integration")
    figure.tight_layout()
    return save_figure(figure, path)


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("P3 full-ROI Laguerre evaluation requires CUDA")
    if args.timing_repetitions != 5 or args.bootstrap_repetitions < 1000:
        raise ValueError("Locked timing/bootstrap protocol changed")
    required = [
        args.splits, args.evidence_split, args.overlap_inference,
        args.p3_selection, args.p3_summary, args.optimized_laguerre,
        args.checkpoint,
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest != args.expected_checkpoint_sha256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {digest}")
    checkpoint_metadata = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False
    )
    if checkpoint_metadata.get("protocol") != "puma_multitask_formal_training_split_v2_v1":
        raise ValueError("Checkpoint training protocol mismatch")
    if checkpoint_metadata.get("dataset_commit") != DATASET_COMMIT:
        raise ValueError("Checkpoint dataset commit mismatch")
    if int(checkpoint_metadata.get("seed", -1)) != args.expected_seed:
        raise ValueError("Checkpoint seed mismatch")

    overlap_config = json.loads(args.overlap_inference.read_text(encoding="utf-8"))
    p3_selection = json.loads(args.p3_selection.read_text(encoding="utf-8"))
    p3_summary = json.loads(args.p3_summary.read_text(encoding="utf-8"))
    laguerre = json.loads(args.optimized_laguerre.read_text(encoding="utf-8"))
    if (
        p3_selection.get("selected_mode") != "full_roi_fp32"
        or not p3_summary.get("simultaneous_speed_quality_supported")
        or p3_summary.get("selection_used_evaluation_metrics")
    ):
        raise ValueError("P3.1 must select full_roi_fp32 without evaluation leakage")
    expected_laguerre = {
        "capacity_penalty": 3.0, "dual_scale": 1.0,
        "transport_stride": 8, "transport_epsilon": 4.0,
        "transport_iterations": 5,
    }
    for key, value in expected_laguerre.items():
        if laguerre.get(key) != value:
            raise ValueError(f"Laguerre configuration mismatch for {key}")

    splits = pd.read_csv(args.splits)
    split_counts = splits.groupby("role").size().to_dict()
    if split_counts != {"test": 41, "train": 144, "val": 21}:
        raise ValueError(f"Unexpected split-v2 counts: {split_counts}")
    evidence = pd.read_csv(args.evidence_split)
    evaluation_ids = set(
        evidence.loc[evidence.evidence_role == "evaluation", "id"].astype(str)
    )
    evaluation = splits[
        (splits.role == "val") & splits.id.astype(str).isin(evaluation_ids)
    ].sort_values("id").reset_index(drop=True)
    if len(evaluation) != 11:
        raise ValueError("Expected exactly 11 held-out validation ROIs")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    model = load_model(args.checkpoint, device)
    overlap_spec = InferenceSpec("overlap_preloaded_b8", 256, 128, batch_size=8)
    fullroi_spec = InferenceSpec("full_roi_fp32", None, None)
    fullroi_config = p3_selection["postprocessing"]

    warm_image = tifffile.imread(evaluation.iloc[0].image_path)[..., :3]
    warm_overlap = infer_roi(model, warm_image, overlap_spec, device)
    warm_full = infer_roi(model, warm_image, fullroi_spec, device)
    warm_geometry = prepare_geometry(warm_full, fullroi_config)
    _ = reconstruct_laguerre(*warm_geometry, laguerre, args.assignment_chunk_size)
    del warm_overlap, warm_full, warm_geometry
    torch.cuda.synchronize(device)

    metric_rows, timing_rows, diagnostic_rows = [], [], []
    for roi_index, sample in enumerate(evaluation.itertuples()):
        image = tifffile.imread(sample.image_path)[..., :3]
        truth = tifffile.imread(sample.label_path).astype(np.int32, copy=False)
        outputs, inference_timings, inference_peaks = {}, {}, {}
        for family, spec in [("overlap", overlap_spec), ("fullroi", fullroi_spec)]:
            output, seconds, peak, _ = synchronized_repeats(
                lambda spec=spec: infer_roi(model, image, spec, device),
                args.timing_repetitions, device,
            )
            outputs[family] = output
            inference_timings[family] = seconds
            inference_peaks[family] = peak

        geometries, candidate_timings, candidate_peaks = {}, {}, {}
        for family, config in [("overlap", overlap_config), ("fullroi", fullroi_config)]:
            geometry, seconds, peak, _ = synchronized_repeats(
                lambda family=family, config=config: prepare_geometry(outputs[family], config),
                args.timing_repetitions, device,
            )
            geometries[family] = geometry
            candidate_timings[family] = seconds
            candidate_peaks[family] = peak

        functions = {
            "overlap_voronoi": lambda: reconstruct_voronoi(
                geometries["overlap"][0], geometries["overlap"][1], args.assignment_chunk_size
            ),
            "overlap_laguerre5": lambda: reconstruct_laguerre(
                *geometries["overlap"], laguerre, args.assignment_chunk_size
            ),
            "fullroi_voronoi": lambda: reconstruct_voronoi(
                geometries["fullroi"][0], geometries["fullroi"][1], args.assignment_chunk_size
            ),
            "fullroi_laguerre5": lambda: reconstruct_laguerre(
                *geometries["fullroi"], laguerre, args.assignment_chunk_size
            ),
        }
        rotation = roi_index % len(METHODS)
        order = METHODS[rotation:] + METHODS[:rotation]
        for method in order:
            family = "fullroi" if method.startswith("fullroi") else "overlap"
            result, geometry_seconds, geometry_peak, repeats = synchronized_repeats(
                functions[method], args.timing_repetitions, device
            )
            if method.endswith("laguerre5"):
                labels, diagnostics = result
                diagnostic_rows.append({
                    "image_id": sample.id, "cohort": sample.cohort,
                    "method": method, **diagnostics,
                })
            else:
                labels = result
            metric_rows.append({
                "image_id": sample.id, "cohort": sample.cohort,
                "method": method, **evaluate_instances(truth, labels),
            })
            compute_ms = 1000.0 * (
                inference_timings[family]
                + candidate_timings[family]
                + geometry_seconds
            )
            timing_rows.append({
                "image_id": sample.id, "cohort": sample.cohort,
                "method": method, "timing_order": order.index(method) + 1,
                "inference_ms": 1000.0 * inference_timings[family],
                "candidate_ms": 1000.0 * candidate_timings[family],
                "geometry_ms": 1000.0 * geometry_seconds,
                "end_to_end_compute_ms": compute_ms,
                "peak_allocated_mib": max(
                    inference_peaks[family], candidate_peaks[family], geometry_peak
                ),
                "geometry_repeat_seconds": json.dumps(repeats),
            })
        del outputs, geometries
        print(f"[p3-fullroi-laguerre] {roi_index + 1:02d}/11 {sample.id}", flush=True)

    metrics = pd.DataFrame(metric_rows)
    timing = pd.DataFrame(timing_rows)
    diagnostics = pd.DataFrame(diagnostic_rows)
    effects = summarize_effects(metrics, args.bootstrap_repetitions, args.bootstrap_seed)
    method_summary = metrics.groupby("method", as_index=False)[METRICS].mean()
    timing_summary = timing.groupby("method", as_index=False).agg(
        rois=("image_id", "count"),
        inference_ms_mean=("inference_ms", "mean"),
        candidate_ms_mean=("candidate_ms", "mean"),
        geometry_ms_mean=("geometry_ms", "mean"),
        end_to_end_compute_ms_mean=("end_to_end_compute_ms", "mean"),
        end_to_end_compute_ms_median=("end_to_end_compute_ms", "median"),
        end_to_end_compute_ms_p95=("end_to_end_compute_ms", lambda x: x.quantile(0.95)),
        peak_allocated_mib_max=("peak_allocated_mib", "max"),
    )
    metrics.to_csv(args.output_dir / "per_roi_metrics.csv", index=False)
    timing.to_csv(args.output_dir / "per_roi_timing.csv", index=False)
    diagnostics.to_csv(args.output_dir / "transport_diagnostics.csv", index=False)
    effects.to_csv(args.output_dir / "paired_effects.csv", index=False)
    method_summary.to_csv(args.output_dir / "method_summary.csv", index=False)
    timing_summary.to_csv(args.output_dir / "timing_summary.csv", index=False)
    figure = args.output_dir / "full_roi_laguerre_tradeoff.png"
    figure_pdf = plot_results(metrics, timing, figure)

    effect_lookup = effects.set_index(["contrast", "metric"])
    pipeline_contrast = "FullROI Laguerre-5 minus overlap Laguerre-5"
    laguerre_contrast = "FullROI Laguerre-5 minus FullROI Voronoi"
    pipeline_aji = effect_lookup.loc[(pipeline_contrast, "aji_plus")]
    pipeline_sq = effect_lookup.loc[(pipeline_contrast, "segmentation_quality")]
    laguerre_aji = effect_lookup.loc[(laguerre_contrast, "aji_plus")]
    laguerre_sq = effect_lookup.loc[(laguerre_contrast, "segmentation_quality")]
    table = timing_summary.set_index("method")
    full_time = float(table.loc["fullroi_laguerre5", "end_to_end_compute_ms_mean"])
    overlap_time = float(table.loc["overlap_laguerre5", "end_to_end_compute_ms_mean"])
    quality_noninferior = bool(
        pipeline_aji.ci_low >= -args.quality_noninferiority_margin
        and pipeline_sq.ci_low >= -args.quality_noninferiority_margin
    )
    laguerre_boundary_supported = bool(
        laguerre_aji.ci_low > 0 and laguerre_sq.ci_low > 0
    )
    finite = all(
        np.isfinite(frame.select_dtypes(include=[np.number]).dropna().to_numpy()).all()
        for frame in [metrics, timing, diagnostics, effects, method_summary, timing_summary]
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "dataset_commit": DATASET_COMMIT,
        "seed": args.expected_seed,
        "checkpoint_sha256": digest,
        "evaluation_rois": 11,
        "full_roi_selected_on_calibration_only": True,
        "full_roi_configuration": p3_selection,
        "laguerre_configuration": laguerre,
        "assignment_chunk_size": args.assignment_chunk_size,
        "method_summary": method_summary.to_dict("records"),
        "timing_summary": timing_summary.to_dict("records"),
        "fullroi_laguerre_speedup_vs_overlap_laguerre": overlap_time / full_time,
        "fullroi_pipeline_aji_plus_effect": {
            key: float(pipeline_aji[key]) for key in [
                "paired_difference", "ci_low", "ci_high", "wilcoxon_p_value"
            ]
        },
        "fullroi_pipeline_sq_effect": {
            key: float(pipeline_sq[key]) for key in [
                "paired_difference", "ci_low", "ci_high", "wilcoxon_p_value"
            ]
        },
        "laguerre_effect_with_fullroi_aji_plus": {
            key: float(laguerre_aji[key]) for key in [
                "paired_difference", "ci_low", "ci_high", "wilcoxon_p_value"
            ]
        },
        "laguerre_effect_with_fullroi_sq": {
            key: float(laguerre_sq[key]) for key in [
                "paired_difference", "ci_low", "ci_high", "wilcoxon_p_value"
            ]
        },
        "fullroi_pipeline_quality_noninferior": quality_noninferior,
        "laguerre_boundary_gain_with_fullroi_supported": laguerre_boundary_supported,
        "simultaneous_end_to_end_speed_quality_supported": bool(
            full_time < overlap_time and quality_noninferior and laguerre_boundary_supported
        ),
        "sealed_test_rois": 41,
        "test_pixels_or_labels_read": False,
        "artifacts": {
            "metrics": str(args.output_dir / "per_roi_metrics.csv"),
            "timing": str(args.output_dir / "per_roi_timing.csv"),
            "effects": str(args.output_dir / "paired_effects.csv"),
            "method_summary": str(args.output_dir / "method_summary.csv"),
            "timing_summary": str(args.output_dir / "timing_summary.csv"),
            "figure": str(figure), "figure_pdf": str(figure_pdf),
        },
        "passed": bool(
            len(metrics) == 44 and len(timing) == 44 and len(diagnostics) == 22
            and finite and full_time < overlap_time and quality_noninferior
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print(
        "P3 FULL-ROI LAGUERRE LOCKED EVALUATION PASSED"
        if report["passed"] else "P3 FULL-ROI LAGUERRE LOCKED EVALUATION FAILED"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
