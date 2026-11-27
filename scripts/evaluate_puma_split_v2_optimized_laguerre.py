"""Locked evaluation of the five-iteration PUMA split-v2 Laguerre solver."""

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
    infer_full_roi,
)
from calibrate_puma_split_v2_laguerre import prepare_geometry  # noqa: E402
from cells_laguerre.evaluation import evaluate_instances  # noqa: E402
from evaluate_puma_full_roi import load_model, save_figure  # noqa: E402
from evaluate_puma_split_v2_laguerre import (  # noqa: E402
    reconstruct_laguerre,
    reconstruct_voronoi,
    synchronized_repeats,
)


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
PROTOCOL = "puma_split_v2_optimized_laguerre_locked_evaluation_v1"
METHODS = ["voronoi", "laguerre_5", "laguerre_200"]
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
        "--selected-inference", type=Path,
        default=run_root / "inference_calibration_v1/selected_configuration.json",
    )
    parser.add_argument(
        "--optimized-laguerre", type=Path,
        default=run_root / "transport_iteration_optimization_v1/selected_optimized_laguerre_configuration.json",
    )
    parser.add_argument(
        "--iteration-optimization-summary", type=Path,
        default=run_root / "transport_iteration_optimization_v1/summary.json",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=run_root / "formal_v1/seed20261106/best.pt",
    )
    parser.add_argument(
        "--expected-checkpoint-sha256",
        default=CHECKPOINT_SHA256,
        help="Required SHA-256 of the explicitly selected seed checkpoint.",
    )
    parser.add_argument("--expected-seed", type=int, default=20261106)
    parser.add_argument(
        "--require-primary-superiority",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Require this single seed's AJI+ confidence interval and Wilcoxon test "
            "to support Laguerre. Disable only for prespecified replication seeds; "
            "their effects are assessed jointly afterwards."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--assignment-chunk-size", type=int, default=8192)
    parser.add_argument("--timing-repetitions", type=int, default=5)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261112)
    parser.add_argument(
        "--output-dir", type=Path,
        default=run_root / "optimized_laguerre_locked_evaluation_v1",
    )
    return parser.parse_args()


def bootstrap_effect(
    values: np.ndarray, repetitions: int, seed: int
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(repetitions, len(values)))
    draws = values[indices].mean(axis=1)
    return float(values.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def summarize_effects(
    metrics: pd.DataFrame, repetitions: int, seed: int
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for metric in METRICS:
        pivot = metrics.pivot(index="image_id", columns="method", values=metric).dropna()
        for contrast, before_name, after_name in [
            ("Laguerre-5 minus Voronoi", "voronoi", "laguerre_5"),
            ("Laguerre-5 minus Laguerre-200", "laguerre_200", "laguerre_5"),
        ]:
            before = pivot[before_name].to_numpy(float)
            after = pivot[after_name].to_numpy(float)
            difference = after - before
            mean, low, high = bootstrap_effect(difference, repetitions, seed)
            p_value = None if np.all(difference == 0) else float(wilcoxon(after, before).pvalue)
            rows.append({
                "metric": metric,
                "contrast": contrast,
                "n_rois": len(pivot),
                "paired_difference": mean,
                "ci_low": low,
                "ci_high": high,
                "wilcoxon_p_value": p_value,
            })
    return pd.DataFrame(rows)


def plot_tradeoff(
    timing: pd.DataFrame,
    metrics: pd.DataFrame,
    equivalence: pd.DataFrame,
    path: Path,
) -> Path:
    timing_summary = timing.groupby("method", sort=False).end_to_end_compute_ms.mean().reindex(METHODS)
    metric_summary = metrics.groupby("method", sort=False)[["aji_plus", "pq"]].mean().reindex(METHODS)
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    labels = ["Voronoi", "Laguerre\n5 iterations", "Laguerre\n200 iterations"]
    colors = ["#7A8793", "#0072B2", "#D55E00"]
    bars = axes[0].bar(labels, timing_summary.to_numpy(), color=colors)
    axes[0].bar_label(bars, fmt="%.1f ms", padding=3)
    axes[0].set_ylabel("Mean end-to-end compute time / ROI")
    axes[0].set_title("Runtime")
    x = np.arange(len(METHODS))
    width = 0.35
    axes[1].bar(x - width / 2, metric_summary.aji_plus, width, label="AJI+", color="#009E73")
    axes[1].bar(x + width / 2, metric_summary.pq, width, label="PQ", color="#E69F00")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0.65, 0.77)
    axes[1].set_title("Instance quality")
    axes[1].legend(fontsize=8)
    ordered = equivalence.sort_values("image_id")
    axes[2].bar(
        np.arange(len(ordered)),
        (1.0 - ordered.pixel_agreement_5_vs_200) * 1e6,
        color="#0072B2",
    )
    axes[2].set_xlabel("Evaluation ROI")
    axes[2].set_ylabel("Disagreeing pixels per million foreground pixels")
    axes[2].set_title("5 versus 200 equivalence")
    for axis in axes:
        axis.grid(axis="y", alpha=0.22)
    figure.suptitle("PUMA split-v2 optimized Laguerre: locked evaluation")
    figure.tight_layout()
    return save_figure(figure, path)


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Optimized Laguerre locked evaluation requires CUDA")
    if args.timing_repetitions != 5 or args.bootstrap_repetitions < 1000:
        raise ValueError("Frozen timing/bootstrap protocol changed")
    required = [
        args.splits, args.evidence_split, args.selected_inference,
        args.optimized_laguerre, args.iteration_optimization_summary,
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
    inference = json.loads(args.selected_inference.read_text(encoding="utf-8"))
    optimized = json.loads(args.optimized_laguerre.read_text(encoding="utf-8"))
    optimization = json.loads(
        args.iteration_optimization_summary.read_text(encoding="utf-8")
    )
    if not optimization.get("passed") or optimization["selection"]["selected_iterations"] != 5:
        raise ValueError("Calibration optimization must pass and select five iterations")
    expected = {
        "capacity_penalty": 3.0, "dual_scale": 1.0,
        "transport_stride": 8, "transport_epsilon": 4.0,
        "transport_iterations": 5,
    }
    for key, value in expected.items():
        if optimized.get(key) != value:
            raise ValueError(f"Optimized Laguerre mismatch for {key}")

    splits = pd.read_csv(args.splits)
    split_counts = splits.groupby("role").size().to_dict()
    if split_counts != {"test": 41, "train": 144, "val": 21}:
        raise ValueError(f"Unexpected split-v2 counts: {split_counts}")
    evidence = pd.read_csv(args.evidence_split)
    calibration_ids = set(evidence.loc[evidence.evidence_role == "calibration", "id"].astype(str))
    evaluation_ids = set(evidence.loc[evidence.evidence_role == "evaluation", "id"].astype(str))
    evaluation = splits.loc[
        (splits.role == "val") & splits.id.astype(str).isin(evaluation_ids)
    ].sort_values("id").reset_index(drop=True)
    if len(evaluation) != 11 or set(evaluation.id.astype(str)) & calibration_ids:
        raise RuntimeError("Expected 11 calibration-held-out evaluation ROIs")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    model = load_model(args.checkpoint, device)
    reference = {**optimized, "transport_iterations": 200}

    warm_image = tifffile.imread(evaluation.iloc[0].image_path)[..., :3]
    warm_output = infer_full_roi(model, warm_image, int(inference["stride"]), args.batch_size, device)
    warm_geometry = prepare_geometry(warm_output, inference)
    _ = reconstruct_laguerre(*warm_geometry, optimized, args.assignment_chunk_size)
    torch.cuda.synchronize(device)

    metric_rows: list[dict[str, object]] = []
    timing_rows: list[dict[str, object]] = []
    equivalence_rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []
    for index, sample in enumerate(evaluation.itertuples()):
        decode_started = time.perf_counter()
        image = tifffile.imread(sample.image_path)[..., :3]
        decode_seconds = time.perf_counter() - decode_started
        truth = tifffile.imread(sample.label_path).astype(np.int32, copy=False)
        output, inference_seconds, inference_peak, _ = synchronized_repeats(
            lambda: infer_full_roi(
                model, image, int(inference["stride"]), args.batch_size, device
            ), args.timing_repetitions, device,
        )
        geometry, candidate_seconds, candidate_peak, _ = synchronized_repeats(
            lambda: prepare_geometry(output, inference), args.timing_repetitions, device,
        )
        foreground, centers, areas = geometry
        functions = {
            "voronoi": lambda: reconstruct_voronoi(
                foreground, centers, args.assignment_chunk_size
            ),
            "laguerre_5": lambda: reconstruct_laguerre(
                foreground, centers, areas, optimized, args.assignment_chunk_size
            ),
            "laguerre_200": lambda: reconstruct_laguerre(
                foreground, centers, areas, reference, args.assignment_chunk_size
            ),
        }
        rotation = index % len(METHODS)
        order = METHODS[rotation:] + METHODS[:rotation]
        results: dict[str, np.ndarray] = {}
        for method in order:
            result, method_seconds, method_peak, repeats = synchronized_repeats(
                functions[method], args.timing_repetitions, device
            )
            if method.startswith("laguerre"):
                labels, diagnostics = result
                diagnostic_rows.append({
                    "image_id": sample.id, "cohort": sample.cohort,
                    "method": method, **diagnostics,
                })
            else:
                labels = result
            results[method] = labels
            metric_rows.append({
                "image_id": sample.id, "cohort": sample.cohort,
                "method": method, **evaluate_instances(truth, labels),
            })
            timing_rows.append({
                "image_id": sample.id, "cohort": sample.cohort,
                "method": method, "timing_order": order.index(method) + 1,
                "image_decode_ms": decode_seconds * 1000.0,
                "inference_ms": inference_seconds * 1000.0,
                "candidate_ms": candidate_seconds * 1000.0,
                "geometry_ms": method_seconds * 1000.0,
                "end_to_end_compute_ms": (
                    decode_seconds + inference_seconds + candidate_seconds + method_seconds
                ) * 1000.0,
                "peak_allocated_mib": max(inference_peak, candidate_peak, method_peak),
                "geometry_repeat_seconds": json.dumps(repeats),
            })
        mask = foreground.cpu().numpy()
        difference = results["laguerre_5"][mask] != results["laguerre_200"][mask]
        equivalence_rows.append({
            "image_id": sample.id, "cohort": sample.cohort,
            "foreground_pixels": int(mask.sum()),
            "differing_pixels_5_vs_200": int(difference.sum()),
            "pixel_agreement_5_vs_200": float(1.0 - difference.mean()),
        })
        print(f"[optimized-locked] {index + 1:02d}/11 {sample.id}", flush=True)

    metrics = pd.DataFrame(metric_rows)
    timing = pd.DataFrame(timing_rows)
    equivalence = pd.DataFrame(equivalence_rows)
    diagnostics = pd.DataFrame(diagnostic_rows)
    effects = summarize_effects(metrics, args.bootstrap_repetitions, args.bootstrap_seed)
    metric_summary = metrics.groupby("method", as_index=False)[METRICS].mean()
    timing_summary = timing.groupby("method", as_index=False).agg(
        rois=("image_id", "count"),
        end_to_end_compute_ms_mean=("end_to_end_compute_ms", "mean"),
        end_to_end_compute_ms_median=("end_to_end_compute_ms", "median"),
        end_to_end_compute_ms_p95=("end_to_end_compute_ms", lambda values: values.quantile(0.95)),
        geometry_ms_mean=("geometry_ms", "mean"),
        peak_allocated_mib_max=("peak_allocated_mib", "max"),
    )
    metrics.to_csv(args.output_dir / "per_roi_metrics.csv", index=False)
    timing.to_csv(args.output_dir / "per_roi_timing.csv", index=False)
    equivalence.to_csv(args.output_dir / "per_roi_equivalence.csv", index=False)
    diagnostics.to_csv(args.output_dir / "transport_diagnostics.csv", index=False)
    effects.to_csv(args.output_dir / "paired_effects.csv", index=False)
    metric_summary.to_csv(args.output_dir / "method_summary.csv", index=False)
    timing_summary.to_csv(args.output_dir / "timing_summary.csv", index=False)
    figure = args.output_dir / "optimized_laguerre_tradeoff.png"
    figure_pdf = plot_tradeoff(timing, metrics, equivalence, figure)

    equivalence_effects = effects.loc[
        effects.contrast == "Laguerre-5 minus Laguerre-200"
    ].set_index("metric")
    maximum_metric_difference = float(
        equivalence_effects.paired_difference.abs().max()
    )
    minimum_agreement = float(equivalence.pixel_agreement_5_vs_200.min())
    primary = effects.loc[
        (effects.contrast == "Laguerre-5 minus Voronoi")
        & (effects.metric == "aji_plus")
    ].iloc[0]
    primary_supported = bool(
        primary.ci_low > 0
        and not pd.isna(primary.wilcoxon_p_value)
        and primary.wilcoxon_p_value < 0.05
    )
    optimization_supported = bool(
        maximum_metric_difference <= 0.0001
        and minimum_agreement >= 0.9999
    )
    table = timing_summary.set_index("method")
    finite = all(
        np.isfinite(frame.select_dtypes(include=[np.number]).dropna().to_numpy()).all()
        for frame in [metrics, timing, equivalence, diagnostics, effects, timing_summary]
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "dataset_commit": DATASET_COMMIT,
        "training_seed": args.expected_seed,
        "checkpoint_sha256": digest,
        "evaluation_rois": len(evaluation),
        "held_out_from_iteration_selection": True,
        "optimized_configuration": optimized,
        "reference_iterations": 200,
        "minimum_pixel_agreement_5_vs_200": minimum_agreement,
        "maximum_mean_metric_abs_difference_5_vs_200": maximum_metric_difference,
        "optimization_supported": optimization_supported,
        "primary_metric": "AJI+",
        "optimized_laguerre_superiority_vs_voronoi_supported": primary_supported,
        "single_seed_primary_superiority_required": args.require_primary_superiority,
        "primary_effect_optimized_laguerre_minus_voronoi": {
            "paired_difference": float(primary.paired_difference),
            "ci_low": float(primary.ci_low),
            "ci_high": float(primary.ci_high),
            "wilcoxon_p_value": float(primary.wilcoxon_p_value),
        },
        "timing_summary": json.loads(timing_summary.to_json(orient="records")),
        "optimized_speedup_vs_200": float(
            table.loc["laguerre_200", "end_to_end_compute_ms_mean"]
            / table.loc["laguerre_5", "end_to_end_compute_ms_mean"]
        ),
        "optimized_speedup_vs_voronoi": float(
            table.loc["voronoi", "end_to_end_compute_ms_mean"]
            / table.loc["laguerre_5", "end_to_end_compute_ms_mean"]
        ),
        "sealed_test_rois": 41,
        "test_pixels_or_labels_read": False,
        "artifacts": {
            "metrics": str(args.output_dir / "per_roi_metrics.csv"),
            "timing": str(args.output_dir / "per_roi_timing.csv"),
            "equivalence": str(args.output_dir / "per_roi_equivalence.csv"),
            "effects": str(args.output_dir / "paired_effects.csv"),
            "method_summary": str(args.output_dir / "method_summary.csv"),
            "timing_summary": str(args.output_dir / "timing_summary.csv"),
            "figure": str(figure),
            "figure_pdf": str(figure_pdf),
        },
        "passed": bool(
            len(metrics) == 33 and len(timing) == 33
            and len(equivalence) == 11 and len(diagnostics) == 22
            and optimization_supported
            and (primary_supported or not args.require_primary_superiority)
            and finite and digest == args.expected_checkpoint_sha256
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print(
        "PUMA SPLIT-V2 OPTIMIZED LAGUERRE LOCKED EVALUATION PASSED"
        if report["passed"]
        else "PUMA SPLIT-V2 OPTIMIZED LAGUERRE LOCKED EVALUATION FAILED"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
