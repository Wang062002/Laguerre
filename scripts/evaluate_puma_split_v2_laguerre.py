"""Locked Laguerre evaluation on split-v2 PUMA development-validation ROIs."""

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
from run_p2_puma_reconstruction_pilot import assign_foreground  # noqa: E402
from run_p2_puma_relaxed_reconstruction_pilot import relaxed_dual  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
PROTOCOL = "puma_split_v2_locked_laguerre_evaluation_v1"
METHODS = ["voronoi", "laguerre"]
METHOD_LABELS = {"voronoi": "Predicted Voronoi", "laguerre": "Predicted Laguerre"}
METRICS = [
    ("dice", "Dice", "higher"),
    ("aji_plus", "AJI+", "higher"),
    ("pq", "PQ", "higher"),
    ("detection_quality", "Detection quality", "higher"),
    ("segmentation_quality", "Segmentation quality", "higher"),
]
MIB = 1024.0 ** 2


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    manifest = storage / "datasets/manifests/puma"
    run_root = storage / "runs/puma/split_v2_70_10_20"
    inference = run_root / "inference_calibration_v1"
    geometry = run_root / "laguerre_calibration_v1"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits", type=Path,
        default=manifest / "split_v2_70_10_20/splits_v2.csv",
    )
    parser.add_argument(
        "--evidence-split", type=Path,
        default=inference / "evidence_split.csv",
    )
    parser.add_argument(
        "--selected-inference", type=Path,
        default=inference / "selected_configuration.json",
    )
    parser.add_argument(
        "--selected-laguerre", type=Path,
        default=geometry / "selected_laguerre_configuration.json",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=run_root / "formal_v1/seed20261106/best.pt",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--assignment-chunk-size", type=int, default=8192)
    parser.add_argument("--timing-repetitions", type=int, default=3)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261111)
    parser.add_argument(
        "--output-dir", type=Path,
        default=run_root / "locked_laguerre_evaluation_v1",
    )
    return parser.parse_args()


def synchronized_repeats(function, repeats: int, device: torch.device):
    result = None
    times: list[float] = []
    peaks: list[float] = []
    for _ in range(repeats):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        result = function()
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - started)
        peaks.append(torch.cuda.max_memory_allocated(device) / MIB)
    return result, float(np.median(times)), float(max(peaks)), times


def reconstruct_voronoi(
    foreground: torch.Tensor,
    centers: torch.Tensor,
    chunk_size: int,
) -> np.ndarray:
    return assign_foreground(
        foreground, centers, coordinate_scale=1.0,
        additive_score=None, chunk_size=chunk_size,
    )


def reconstruct_laguerre(
    foreground: torch.Tensor,
    centers: torch.Tensor,
    areas: torch.Tensor,
    config: dict[str, object],
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, float]]:
    stride = int(config["transport_stride"])
    epsilon = float(config["transport_epsilon"])
    points = torch.nonzero(foreground[::stride, ::stride], as_tuple=False).float()
    cost = torch.cdist(points, centers / stride).square()
    capacities = (areas / (stride ** 2)).clamp_min(0.05)
    log_v, diagnostics = relaxed_dual(
        cost, capacities, epsilon,
        float(config["capacity_penalty"]),
        int(config["transport_iterations"]),
    )
    labels = assign_foreground(
        foreground, centers, coordinate_scale=float(stride),
        additive_score=epsilon * log_v * float(config["dual_scale"]),
        chunk_size=chunk_size,
    )
    diagnostics.update({
        "predicted_centers": int(len(centers)),
        "foreground_pixels": int(foreground.sum()),
        "transport_points": int(len(points)),
        "raw_capacity_sum_ratio": float(areas.sum() / foreground.sum()),
    })
    return labels, diagnostics


def bootstrap_mean(
    values: np.ndarray, repetitions: int, rng: np.random.Generator
) -> tuple[float, float, float]:
    indices = rng.integers(0, len(values), size=(repetitions, len(values)))
    draws = values[indices].mean(axis=1)
    return float(values.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def summarize(
    metrics: pd.DataFrame, repetitions: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    method_rows: list[dict[str, object]] = []
    effect_rows: list[dict[str, object]] = []
    groups = [("overall", metrics)] + [
        (cohort, metrics.loc[metrics.cohort == cohort])
        for cohort in ["metastatic", "primary"]
    ]
    for group_name, group in groups:
        for metric, label, direction in METRICS:
            pivot = group.pivot(index="image_id", columns="method", values=metric).dropna()
            for method in METHODS:
                mean, low, high = bootstrap_mean(
                    pivot[method].to_numpy(float), repetitions, rng
                )
                method_rows.append({
                    "group": group_name,
                    "metric": metric,
                    "metric_label": label,
                    "direction": direction,
                    "method": method,
                    "n_rois": len(pivot),
                    "mean": mean,
                    "ci_low": low,
                    "ci_high": high,
                })
            before = pivot["voronoi"].to_numpy(float)
            after = pivot["laguerre"].to_numpy(float)
            difference = after - before
            difference_mean, difference_low, difference_high = bootstrap_mean(
                difference, repetitions, rng
            )
            if np.all(difference == 0):
                p_value = None
            else:
                p_value = float(wilcoxon(after, before).pvalue)
            effect_rows.append({
                "group": group_name,
                "metric": metric,
                "metric_label": label,
                "direction": direction,
                "contrast": "Laguerre minus Voronoi",
                "n_rois": len(pivot),
                "paired_difference": difference_mean,
                "ci_low": difference_low,
                "ci_high": difference_high,
                "wilcoxon_p_value": p_value,
            })
    return pd.DataFrame(method_rows), pd.DataFrame(effect_rows)


def instance_rgb(labels: np.ndarray) -> np.ndarray:
    """Render instance-only segmentation with an explicitly white background."""
    maximum = int(labels.max())
    rng = np.random.default_rng(20261109)
    palette = rng.uniform(0.20, 0.88, size=(maximum + 1, 3))
    palette[0] = 1.0
    rgb = palette[labels]
    foreground = labels > 0
    boundary = np.zeros_like(foreground)
    boundary[1:] |= foreground[1:] & (labels[1:] != labels[:-1])
    boundary[:-1] |= foreground[:-1] & (labels[:-1] != labels[1:])
    boundary[:, 1:] |= foreground[:, 1:] & (labels[:, 1:] != labels[:, :-1])
    boundary[:, :-1] |= foreground[:, :-1] & (labels[:, :-1] != labels[:, 1:])
    rgb[boundary] *= 0.45
    return rgb


def boundary_overlay(image: np.ndarray, labels: np.ndarray) -> np.ndarray:
    result = image.astype(np.float32) / 255.0
    foreground = labels > 0
    boundary = np.zeros_like(foreground)
    boundary[1:] |= foreground[1:] & (labels[1:] != labels[:-1])
    boundary[:-1] |= foreground[:-1] & (labels[:-1] != labels[1:])
    boundary[:, 1:] |= foreground[:, 1:] & (labels[:, 1:] != labels[:, :-1])
    boundary[:, :-1] |= foreground[:, :-1] & (labels[:, :-1] != labels[:, 1:])
    result[boundary] = (0.05, 0.85, 0.25)
    return result


def plot_paired(metrics: pd.DataFrame, path: Path) -> Path:
    figure, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    for axis, (metric, label, direction) in zip(axes.flat, METRICS):
        pivot = metrics.pivot(index="image_id", columns="method", values=metric).dropna()
        for _, row in pivot.iterrows():
            axis.plot([0, 1], [row.voronoi, row.laguerre], color="0.72", alpha=0.55)
        axis.scatter(np.zeros(len(pivot)), pivot.voronoi, s=18, color="#7A8793")
        axis.scatter(np.ones(len(pivot)), pivot.laguerre, s=18, color="#0072B2")
        axis.plot(
            [0, 1], [pivot.voronoi.mean(), pivot.laguerre.mean()],
            color="black", marker="D", linewidth=2,
        )
        axis.set_xticks([0, 1], ["Voronoi", "Laguerre"])
        axis.set_title(f"{label}\n({direction} is better)")
        axis.grid(axis="y", alpha=0.25)
    axes.flat[-1].axis("off")
    figure.suptitle("Locked PUMA split-v2 reconstruction | 11 evaluation ROIs")
    figure.tight_layout()
    return save_figure(figure, path)


def plot_qualitative(cases: list[dict[str, object]], path: Path) -> Path:
    figure, axes = plt.subplots(len(cases), 5, figsize=(16, 3.2 * len(cases)))
    for row, case in enumerate(cases):
        axes[row, 0].imshow(case["image"])
        axes[row, 0].set_title(f"{case['cohort']}\n{case['image_id']}", fontsize=8)
        axes[row, 1].imshow(instance_rgb(case["truth"]))
        axes[row, 1].set_title(f"GT instances: {int(case['truth'].max())}", fontsize=8)
        axes[row, 2].imshow(instance_rgb(case["voronoi"]))
        axes[row, 2].set_title(
            f"Voronoi\nAJI+={case['metrics']['voronoi']['aji_plus']:.3f}, "
            f"PQ={case['metrics']['voronoi']['pq']:.3f}", fontsize=8,
        )
        axes[row, 3].imshow(instance_rgb(case["laguerre"]))
        axes[row, 3].set_title(
            f"Laguerre\nAJI+={case['metrics']['laguerre']['aji_plus']:.3f}, "
            f"PQ={case['metrics']['laguerre']['pq']:.3f}", fontsize=8,
        )
        axes[row, 4].imshow(boundary_overlay(case["image"], case["laguerre"]))
        axes[row, 4].set_title("Laguerre boundaries", fontsize=8)
        for axis in axes[row]:
            axis.axis("off")
    figure.suptitle("PUMA nuclei instance segmentation (white background = non-nuclear)")
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    return save_figure(figure, path)


def write_table(effects: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    overall = effects.loc[effects.group == "overall"]
    markdown = output_dir / "paired_effects.md"
    latex = output_dir / "paired_effects.tex"
    md = [
        "| Metric | Laguerre - Voronoi [ROI-bootstrap 95% CI] | Wilcoxon p |",
        "|---|---:|---:|",
    ]
    tex = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Locked predicted Laguerre reconstruction versus the internal Voronoi ablation on 11 PUMA validation ROIs.}",
        r"\label{tab:split-v2-laguerre}", r"\begin{tabular}{lrr}", r"\toprule",
        r"Metric & Paired difference (95\% CI) & $p$ \\", r"\midrule",
    ]
    for row in overall.itertuples():
        effect = f"{row.paired_difference:+.4f} [{row.ci_low:+.4f}, {row.ci_high:+.4f}]"
        p_value = "NA" if pd.isna(row.wilcoxon_p_value) else f"{row.wilcoxon_p_value:.4g}"
        md.append(f"| {row.metric_label} | {effect} | {p_value} |")
        tex.append(f"{row.metric_label} & {effect} & {p_value} \\\\")
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    markdown.write_text("\n".join(md) + "\n", encoding="utf-8")
    latex.write_text("\n".join(tex) + "\n", encoding="utf-8")
    return markdown, latex


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Locked PUMA Laguerre evaluation requires CUDA")
    if args.timing_repetitions < 2 or args.bootstrap_repetitions < 1000:
        raise ValueError("Use >=2 timing and >=1000 bootstrap repetitions")
    required = [
        args.splits, args.evidence_split, args.selected_inference,
        args.selected_laguerre, args.checkpoint,
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {digest}")
    inference = json.loads(args.selected_inference.read_text(encoding="utf-8"))
    laguerre = json.loads(args.selected_laguerre.read_text(encoding="utf-8"))
    expected_inference = {"stride": 128, "foreground_threshold": 0.5, "center_threshold": 0.3, "nms_radius": 4}
    for key, value in expected_inference.items():
        if inference.get(key) != value:
            raise ValueError(f"Frozen inference mismatch for {key}")
    expected_laguerre = {
        "capacity_penalty": 3.0, "dual_scale": 1.0,
        "transport_stride": 8, "transport_epsilon": 4.0,
        "transport_iterations": 200,
    }
    for key, value in expected_laguerre.items():
        if laguerre.get(key) != value:
            raise ValueError(f"Frozen Laguerre mismatch for {key}: {laguerre.get(key)}")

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
        raise RuntimeError("Expected 11 geometry-calibration-held-out validation ROIs")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    model = load_model(args.checkpoint, device)
    first_image = tifffile.imread(evaluation.iloc[0].image_path)[..., :3]
    warm_output = infer_full_roi(model, first_image, int(inference["stride"]), args.batch_size, device)
    warm_geometry = prepare_geometry(warm_output, inference)
    _ = reconstruct_voronoi(warm_geometry[0], warm_geometry[1], args.assignment_chunk_size)
    _ = reconstruct_laguerre(*warm_geometry, laguerre, args.assignment_chunk_size)
    torch.cuda.synchronize(device)

    metric_rows: list[dict[str, object]] = []
    timing_rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []
    cases: list[dict[str, object]] = []
    case_indices = {0, len(evaluation) // 3, 2 * len(evaluation) // 3, len(evaluation) - 1}
    for index, sample in enumerate(evaluation.itertuples()):
        decode_started = time.perf_counter()
        image = tifffile.imread(sample.image_path)[..., :3]
        image_decode_seconds = time.perf_counter() - decode_started
        truth = tifffile.imread(sample.label_path).astype(np.int32, copy=False)
        output, inference_seconds, inference_peak, _ = synchronized_repeats(
            lambda: infer_full_roi(
                model, image, int(inference["stride"]), args.batch_size, device
            ),
            args.timing_repetitions, device,
        )
        geometry, candidate_seconds, candidate_peak, _ = synchronized_repeats(
            lambda: prepare_geometry(output, inference),
            args.timing_repetitions, device,
        )
        foreground, centers, areas = geometry

        functions = {
            "voronoi": lambda: reconstruct_voronoi(
                foreground, centers, args.assignment_chunk_size
            ),
            "laguerre": lambda: reconstruct_laguerre(
                foreground, centers, areas, laguerre, args.assignment_chunk_size
            ),
        }
        order = METHODS if index % 2 == 0 else list(reversed(METHODS))
        results: dict[str, np.ndarray] = {}
        case_metrics: dict[str, dict[str, float]] = {}
        for method in order:
            result, geometry_seconds, geometry_peak, repeats = synchronized_repeats(
                functions[method], args.timing_repetitions, device
            )
            if method == "laguerre":
                labels, diagnostics = result
                diagnostic_rows.append({
                    "image_id": sample.id, "cohort": sample.cohort, **diagnostics,
                })
            else:
                labels = result
            results[method] = labels
            values = evaluate_instances(truth, labels)
            case_metrics[method] = values
            metric_rows.append({
                "image_id": sample.id, "cohort": sample.cohort,
                "method": method, **values,
            })
            timing_rows.append({
                "image_id": sample.id,
                "cohort": sample.cohort,
                "method": method,
                "timing_order": order.index(method) + 1,
                "image_decode_ms": image_decode_seconds * 1000.0,
                "inference_ms": inference_seconds * 1000.0,
                "candidate_ms": candidate_seconds * 1000.0,
                "geometry_ms": geometry_seconds * 1000.0,
                "end_to_end_compute_ms": (
                    image_decode_seconds + inference_seconds
                    + candidate_seconds + geometry_seconds
                ) * 1000.0,
                "peak_allocated_mib": max(inference_peak, candidate_peak, geometry_peak),
                "geometry_repeat_seconds": json.dumps(repeats),
            })
        if index in case_indices:
            cases.append({
                "image_id": sample.id, "cohort": sample.cohort, "image": image,
                "truth": truth, "voronoi": results["voronoi"],
                "laguerre": results["laguerre"], "metrics": case_metrics,
            })
        print(f"[locked-laguerre] {index + 1:02d}/11 {sample.id}", flush=True)

    metrics = pd.DataFrame(metric_rows)
    timing = pd.DataFrame(timing_rows)
    diagnostics = pd.DataFrame(diagnostic_rows)
    method_summary, effects = summarize(
        metrics, args.bootstrap_repetitions, args.bootstrap_seed
    )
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
    timing_summary.to_csv(args.output_dir / "timing_summary.csv", index=False)
    diagnostics.to_csv(args.output_dir / "transport_diagnostics.csv", index=False)
    method_summary.to_csv(args.output_dir / "method_summary.csv", index=False)
    effects.to_csv(args.output_dir / "paired_effects.csv", index=False)
    md_path, tex_path = write_table(effects, args.output_dir)
    paired_path = args.output_dir / "paired_reconstruction_metrics.png"
    paired_pdf = plot_paired(metrics, paired_path)
    qualitative_path = args.output_dir / "white_background_instance_examples.png"
    qualitative_pdf = plot_qualitative(cases, qualitative_path)

    overall = effects.loc[effects.group == "overall"].set_index("metric")
    primary = overall.loc["aji_plus"]
    primary_supported = bool(
        primary.ci_low > 0
        and not pd.isna(primary.wilcoxon_p_value)
        and primary.wilcoxon_p_value < 0.05
    )
    numeric_finite = all(
        np.isfinite(frame.select_dtypes(include=[np.number]).dropna().to_numpy()).all()
        for frame in [metrics, timing, diagnostics, method_summary, effects]
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "dataset_commit": DATASET_COMMIT,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": digest,
        "evaluation_unit": "complete 1024x1024 ROI",
        "evaluation_rois": len(evaluation),
        "evaluation_cohort_counts": evaluation.groupby("cohort").size().to_dict(),
        "held_out_from_geometry_calibration": True,
        "inference_configuration": inference,
        "laguerre_configuration": laguerre,
        "primary_metric": "AJI+",
        "primary_superiority_supported": primary_supported,
        "primary_effect": {
            "paired_difference": float(primary.paired_difference),
            "ci_low": float(primary.ci_low),
            "ci_high": float(primary.ci_high),
            "wilcoxon_p_value": (
                None if pd.isna(primary.wilcoxon_p_value)
                else float(primary.wilcoxon_p_value)
            ),
        },
        "bootstrap": {
            "unit": "ROI", "paired": True,
            "repetitions": args.bootstrap_repetitions, "seed": args.bootstrap_seed,
        },
        "timing_scope": (
            "image TIFF decode plus median synchronized inference, candidate extraction, "
            "and method-specific geometry; label I/O and metric computation excluded"
        ),
        "timing_summary": json.loads(timing_summary.to_json(orient="records")),
        "development_evidence_limitation": (
            "Held out from geometry calibration, but the checkpoint and inference "
            "configuration used all or part of the 21 validation ROIs. This is not the final test."
        ),
        "sealed_test_rois": 41,
        "test_pixels_or_labels_read": False,
        "artifacts": {
            "per_roi_metrics": str(args.output_dir / "per_roi_metrics.csv"),
            "method_summary": str(args.output_dir / "method_summary.csv"),
            "paired_effects": str(args.output_dir / "paired_effects.csv"),
            "timing": str(args.output_dir / "per_roi_timing.csv"),
            "timing_summary": str(args.output_dir / "timing_summary.csv"),
            "transport_diagnostics": str(args.output_dir / "transport_diagnostics.csv"),
            "paper_table_markdown": str(md_path),
            "paper_table_latex": str(tex_path),
            "paired_figure": str(paired_path),
            "paired_figure_pdf": str(paired_pdf),
            "white_background_figure": str(qualitative_path),
            "white_background_figure_pdf": str(qualitative_pdf),
        },
        "passed": bool(
            len(metrics) == 22 and len(timing) == 22
            and len(diagnostics) == 11 and len(cases) == 4
            and numeric_finite
            and (diagnostics.row_max_abs_error < 1e-4).all()
            and digest == CHECKPOINT_SHA256
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print(
        "PUMA SPLIT-V2 LOCKED LAGUERRE EVALUATION PASSED"
        if report["passed"]
        else "PUMA SPLIT-V2 LOCKED LAGUERRE EVALUATION FAILED"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
