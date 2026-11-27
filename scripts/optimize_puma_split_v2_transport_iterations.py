"""Optimize relaxed-dual iteration count on split-v2 calibration ROIs."""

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
from skimage.segmentation import relabel_sequential  # noqa: E402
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
from run_p2_puma_relaxed_reconstruction_pilot import relaxed_dual  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
PROTOCOL = "puma_split_v2_transport_iteration_optimization_v1"
ITERATIONS = [5, 10, 25, 50, 100, 200]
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
        "--selected-laguerre", type=Path,
        default=run_root / "laguerre_calibration_v1/selected_laguerre_configuration.json",
    )
    parser.add_argument(
        "--locked-evaluation-summary", type=Path,
        default=run_root / "locked_laguerre_evaluation_v1/summary.json",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=run_root / "formal_v1/seed20261106/best.pt",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--assignment-chunk-size", type=int, default=8192)
    parser.add_argument("--timing-repetitions", type=int, default=5)
    parser.add_argument("--quality-margin", type=float, default=0.0001)
    parser.add_argument("--minimum-pixel-agreement", type=float, default=0.9999)
    parser.add_argument("--capacity-residual-margin", type=float, default=0.005)
    parser.add_argument(
        "--output-dir", type=Path,
        default=run_root / "transport_iteration_optimization_v1",
    )
    return parser.parse_args()


def synchronized_repeats(function, repetitions: int, device: torch.device):
    result = None
    timings: list[float] = []
    for _ in range(repetitions):
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        result = function()
        torch.cuda.synchronize(device)
        timings.append(time.perf_counter() - started)
    return result, float(np.median(timings)), timings


def foreground_assignment_raw(
    foreground: torch.Tensor,
    centers: torch.Tensor,
    additive_score: torch.Tensor,
    coordinate_scale: float,
    chunk_size: int,
) -> np.ndarray:
    result = torch.zeros(foreground.shape, dtype=torch.int32, device=foreground.device)
    points = torch.nonzero(foreground, as_tuple=False).float()
    scaled_centers = centers / coordinate_scale
    for start in range(0, len(points), chunk_size):
        chunk = points[start:start + chunk_size]
        cost = torch.cdist(chunk / coordinate_scale, scaled_centers).square()
        labels = torch.argmin(cost - additive_score[None, :], dim=1).to(torch.int32) + 1
        coordinates = chunk.long()
        result[coordinates[:, 0], coordinates[:, 1]] = labels
    return result.cpu().numpy()


def summarize(
    metrics: pd.DataFrame, solver: pd.DataFrame, equivalence: pd.DataFrame
) -> pd.DataFrame:
    quality = metrics.groupby("iterations", as_index=False)[METRICS].mean()
    numerical = solver.groupby("iterations", as_index=False).agg(
        dual_ms_mean=("dual_ms", "mean"),
        dual_ms_median=("dual_ms", "median"),
        dual_ms_p95=("dual_ms", lambda values: values.quantile(0.95)),
        assignment_ms_mean=("assignment_ms", "mean"),
        row_max_abs_error_max=("row_max_abs_error", "max"),
        capacity_relative_l1_residual_mean=("capacity_relative_l1_residual", "mean"),
        capacity_relative_l1_residual_max=("capacity_relative_l1_residual", "max"),
    )
    agreement = equivalence.groupby("iterations", as_index=False).agg(
        pixel_agreement_mean=("pixel_agreement_vs_200", "mean"),
        pixel_agreement_min=("pixel_agreement_vs_200", "min"),
        differing_pixels_total=("differing_pixels_vs_200", "sum"),
        dual_max_abs_difference_max=("dual_max_abs_difference_vs_200", "max"),
    )
    return quality.merge(numerical, on="iterations").merge(agreement, on="iterations")


def select_iterations(summary: pd.DataFrame, args: argparse.Namespace) -> dict[str, object]:
    reference = summary.loc[summary.iterations == 200].iloc[0]
    decisions: list[dict[str, object]] = []
    for row in summary.itertuples(index=False):
        losses = {
            metric: float(reference[metric] - getattr(row, metric))
            for metric in ["aji_plus", "pq", "segmentation_quality"]
        }
        capacity_excess = float(
            row.capacity_relative_l1_residual_mean
            - reference.capacity_relative_l1_residual_mean
        )
        eligible = bool(
            all(loss <= args.quality_margin for loss in losses.values())
            and row.pixel_agreement_min >= args.minimum_pixel_agreement
            and row.row_max_abs_error_max < 1e-4
            and capacity_excess <= args.capacity_residual_margin
        )
        decisions.append({
            "iterations": int(row.iterations),
            "aji_plus_loss_vs_200": losses["aji_plus"],
            "pq_loss_vs_200": losses["pq"],
            "segmentation_quality_loss_vs_200": losses["segmentation_quality"],
            "minimum_pixel_agreement_vs_200": float(row.pixel_agreement_min),
            "capacity_residual_excess_vs_200": capacity_excess,
            "eligible": eligible,
        })
    table = pd.DataFrame(decisions)
    eligible = table.loc[table.eligible]
    selected = 200 if eligible.empty else int(eligible.iterations.min())
    return {
        "selected_iterations": selected,
        "selection_rule": (
            "smallest iteration count with mean AJI+/PQ/SQ loss <=0.0001, "
            "minimum foreground-pixel agreement >=0.9999, row error <1e-4, "
            "and mean capacity-residual excess <=0.005 versus 200 iterations"
        ),
        "decisions": json.loads(table.to_json(orient="records")),
    }


def plot_results(summary: pd.DataFrame, selected: int, path: Path) -> Path:
    reference = summary.loc[summary.iterations == 200].iloc[0]
    figure, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    axes[0].plot(summary.iterations, summary.dual_ms_mean, marker="o", linewidth=2)
    axes[0].set_ylabel("Mean relaxed-dual time / ROI (ms)")
    axes[0].set_title("Solver latency")

    for metric, label, marker in [
        ("aji_plus", "AJI+", "o"),
        ("pq", "PQ", "s"),
        ("segmentation_quality", "SQ", "^"),
    ]:
        axes[1].plot(
            summary.iterations,
            (summary[metric] - float(reference[metric])) * 1000.0,
            marker=marker, linewidth=2, label=label,
        )
    axes[1].axhline(-0.1, color="#C00000", linestyle="--", linewidth=1)
    axes[1].set_ylabel("Metric change vs 200 (x0.001)")
    axes[1].set_title("Quality equivalence")
    axes[1].legend(frameon=False, fontsize=8)

    axes[2].plot(
        summary.iterations, summary.pixel_agreement_min,
        marker="o", color="#009E73", linewidth=2,
    )
    axes[2].axhline(0.9999, color="#C00000", linestyle="--", linewidth=1)
    axes[2].set_ylim(min(0.999, float(summary.pixel_agreement_min.min()) - 0.0001), 1.00001)
    axes[2].set_ylabel("Minimum pixel agreement vs 200")
    axes[2].set_title("Hard-assignment equivalence")
    for axis in axes:
        axis.set_xlabel("Relaxed-dual iterations")
        axis.axvline(selected, color="#0072B2", linestyle=":", linewidth=2)
        axis.grid(alpha=0.22)
    figure.suptitle(
        f"PUMA split-v2 transport optimization | selected {selected} iterations"
    )
    figure.tight_layout()
    return save_figure(figure, path)


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PUMA transport optimization requires CUDA")
    if (
        args.timing_repetitions != 5
        or args.quality_margin != 0.0001
        or args.minimum_pixel_agreement != 0.9999
        or args.capacity_residual_margin != 0.005
    ):
        raise ValueError("Frozen optimization gates changed")
    required = [
        args.splits, args.evidence_split, args.selected_inference,
        args.selected_laguerre, args.locked_evaluation_summary, args.checkpoint,
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {digest}")
    inference = json.loads(args.selected_inference.read_text(encoding="utf-8"))
    laguerre = json.loads(args.selected_laguerre.read_text(encoding="utf-8"))
    evaluation_summary = json.loads(
        args.locked_evaluation_summary.read_text(encoding="utf-8")
    )
    if not evaluation_summary.get("passed") or not evaluation_summary.get("primary_superiority_supported"):
        raise ValueError("Locked 200-iteration Laguerre evaluation must pass first")
    expected_laguerre = {
        "capacity_penalty": 3.0, "dual_scale": 1.0,
        "transport_stride": 8, "transport_epsilon": 4.0,
        "transport_iterations": 200,
    }
    for key, value in expected_laguerre.items():
        if laguerre.get(key) != value:
            raise ValueError(f"Frozen Laguerre mismatch for {key}")

    splits = pd.read_csv(args.splits)
    split_counts = splits.groupby("role").size().to_dict()
    if split_counts != {"test": 41, "train": 144, "val": 21}:
        raise ValueError(f"Unexpected split-v2 counts: {split_counts}")
    evidence = pd.read_csv(args.evidence_split)
    calibration_ids = set(evidence.loc[evidence.evidence_role == "calibration", "id"].astype(str))
    evaluation_ids = set(evidence.loc[evidence.evidence_role == "evaluation", "id"].astype(str))
    calibration = splits.loc[
        (splits.role == "val") & splits.id.astype(str).isin(calibration_ids)
    ].sort_values("id").reset_index(drop=True)
    if len(calibration) != 10 or calibration_ids & evaluation_ids:
        raise RuntimeError("Expected 10 calibration ROIs disjoint from evaluation ROIs")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    model = load_model(args.checkpoint, device)
    metric_rows: list[dict[str, object]] = []
    solver_rows: list[dict[str, object]] = []
    equivalence_rows: list[dict[str, object]] = []
    repeat_rows: list[dict[str, object]] = []
    for number, sample in enumerate(calibration.itertuples(), start=1):
        image = tifffile.imread(sample.image_path)[..., :3]
        truth = tifffile.imread(sample.label_path).astype(np.int32, copy=False)
        output = infer_full_roi(
            model, image, int(inference["stride"]), args.batch_size, device
        )
        foreground, centers, areas = prepare_geometry(output, inference)
        stride = int(laguerre["transport_stride"])
        epsilon = float(laguerre["transport_epsilon"])
        points = torch.nonzero(foreground[::stride, ::stride], as_tuple=False).float()
        cost = torch.cdist(points, centers / stride).square()
        capacities = (areas / (stride ** 2)).clamp_min(0.05)
        raw_by_iteration: dict[int, np.ndarray] = {}
        dual_by_iteration: dict[int, torch.Tensor] = {}
        for iterations in ITERATIONS:
            (log_v, diagnostics), dual_seconds, dual_repeats = synchronized_repeats(
                lambda iterations=iterations: relaxed_dual(
                    cost, capacities, epsilon,
                    float(laguerre["capacity_penalty"]), iterations,
                ),
                args.timing_repetitions, device,
            )
            score = epsilon * log_v * float(laguerre["dual_scale"])
            raw, assignment_seconds, assignment_repeats = synchronized_repeats(
                lambda score=score: foreground_assignment_raw(
                    foreground, centers, score, float(stride),
                    args.assignment_chunk_size,
                ),
                args.timing_repetitions, device,
            )
            raw_by_iteration[iterations] = raw
            dual_by_iteration[iterations] = log_v.detach().clone()
            relabelled, _, _ = relabel_sequential(raw)
            values = evaluate_instances(
                truth, relabelled.astype(np.int32, copy=False)
            )
            metric_rows.append({
                "image_id": sample.id, "cohort": sample.cohort,
                "iterations": iterations, **values,
            })
            solver_rows.append({
                "image_id": sample.id, "cohort": sample.cohort,
                "iterations": iterations,
                "dual_ms": dual_seconds * 1000.0,
                "assignment_ms": assignment_seconds * 1000.0,
                **diagnostics,
            })
            for repeat, elapsed in enumerate(dual_repeats, start=1):
                repeat_rows.append({
                    "image_id": sample.id, "iterations": iterations,
                    "component": "dual", "repeat": repeat, "seconds": elapsed,
                })
            for repeat, elapsed in enumerate(assignment_repeats, start=1):
                repeat_rows.append({
                    "image_id": sample.id, "iterations": iterations,
                    "component": "assignment", "repeat": repeat, "seconds": elapsed,
                })
        reference_raw = raw_by_iteration[200]
        reference_dual = dual_by_iteration[200]
        mask = foreground.cpu().numpy()
        for iterations in ITERATIONS:
            difference = raw_by_iteration[iterations][mask] != reference_raw[mask]
            equivalence_rows.append({
                "image_id": sample.id,
                "cohort": sample.cohort,
                "iterations": iterations,
                "foreground_pixels": int(mask.sum()),
                "differing_pixels_vs_200": int(difference.sum()),
                "pixel_agreement_vs_200": float(1.0 - difference.mean()),
                "dual_max_abs_difference_vs_200": float(
                    (dual_by_iteration[iterations] - reference_dual).abs().max()
                ),
            })
        print(f"[transport-iterations] {number:02d}/10 {sample.id}", flush=True)

    metrics = pd.DataFrame(metric_rows)
    solver = pd.DataFrame(solver_rows)
    equivalence = pd.DataFrame(equivalence_rows)
    repeats = pd.DataFrame(repeat_rows)
    summary = summarize(metrics, solver, equivalence)
    selection = select_iterations(summary, args)
    selected = int(selection["selected_iterations"])

    locked_timing = pd.DataFrame(evaluation_summary["timing_summary"]).set_index("method")
    shared_ms = float(
        locked_timing.loc["laguerre", "end_to_end_compute_ms_mean"]
        - locked_timing.loc["laguerre", "geometry_ms_mean"]
    )
    summary["estimated_end_to_end_ms"] = (
        shared_ms + summary.dual_ms_mean + summary.assignment_ms_mean
    )
    summary["estimated_rois_per_second"] = 1000.0 / summary.estimated_end_to_end_ms

    metrics.to_csv(args.output_dir / "per_roi_quality.csv", index=False)
    solver.to_csv(args.output_dir / "per_roi_solver.csv", index=False)
    equivalence.to_csv(args.output_dir / "per_roi_equivalence.csv", index=False)
    repeats.to_csv(args.output_dir / "raw_timing_repeats.csv", index=False)
    summary.to_csv(args.output_dir / "iteration_summary.csv", index=False)
    selected_config = {**laguerre, "transport_iterations": selected}
    selected_config["iteration_selection_rule"] = selection["selection_rule"]
    (args.output_dir / "selected_optimized_laguerre_configuration.json").write_text(
        json.dumps(selected_config, indent=2), encoding="utf-8"
    )
    figure = args.output_dir / "transport_iteration_tradeoff.png"
    figure_pdf = plot_results(summary, selected, figure)

    finite = all(
        np.isfinite(frame.select_dtypes(include=[np.number]).to_numpy()).all()
        for frame in [metrics, solver, equivalence, repeats, summary]
    )
    selected_row = summary.loc[summary.iterations == selected].iloc[0]
    reference_row = summary.loc[summary.iterations == 200].iloc[0]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "dataset_commit": DATASET_COMMIT,
        "checkpoint_sha256": digest,
        "purpose": "numerical solver acceleration without model or geometry retuning",
        "calibration_rois": len(calibration),
        "evaluation_rois_read": False,
        "sealed_test_rois": 41,
        "test_pixels_or_labels_read": False,
        "frozen_inference": inference,
        "frozen_laguerre_except_iterations": laguerre,
        "iteration_candidates": ITERATIONS,
        "timing_repetitions": args.timing_repetitions,
        "selection": selection,
        "selected_estimated_end_to_end_ms": float(selected_row.estimated_end_to_end_ms),
        "selected_estimated_rois_per_second": float(selected_row.estimated_rois_per_second),
        "dual_speedup_vs_200": float(
            reference_row.dual_ms_mean / selected_row.dual_ms_mean
        ),
        "estimated_end_to_end_speedup_vs_200": float(
            reference_row.estimated_end_to_end_ms
            / selected_row.estimated_end_to_end_ms
        ),
        "artifacts": {
            "quality": str(args.output_dir / "per_roi_quality.csv"),
            "solver": str(args.output_dir / "per_roi_solver.csv"),
            "equivalence": str(args.output_dir / "per_roi_equivalence.csv"),
            "raw_timings": str(args.output_dir / "raw_timing_repeats.csv"),
            "summary_table": str(args.output_dir / "iteration_summary.csv"),
            "selected_configuration": str(
                args.output_dir / "selected_optimized_laguerre_configuration.json"
            ),
            "figure": str(figure),
            "figure_pdf": str(figure_pdf),
        },
        "passed": bool(
            len(metrics) == 10 * len(ITERATIONS)
            and len(solver) == 10 * len(ITERATIONS)
            and len(equivalence) == 10 * len(ITERATIONS)
            and set(metrics.image_id.astype(str)) == calibration_ids
            and not (set(metrics.image_id.astype(str)) & evaluation_ids)
            and finite and digest == CHECKPOINT_SHA256
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print(
        "PUMA SPLIT-V2 TRANSPORT ITERATION OPTIMIZATION PASSED"
        if report["passed"]
        else "PUMA SPLIT-V2 TRANSPORT ITERATION OPTIMIZATION FAILED"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
