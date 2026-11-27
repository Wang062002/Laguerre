"""P2 pilot for KL-relaxed capacity-aware PUMA instance reconstruction."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
import torch  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from calibrate_puma_full_roi_inference import infer_full_roi  # noqa: E402
from cells_laguerre.evaluation import evaluate_instances  # noqa: E402
from evaluate_puma_full_roi import load_model, save_figure  # noqa: E402
from run_p2_predicted_centers_smoke import extract_peaks  # noqa: E402
from run_p2_puma_reconstruction_pilot import (  # noqa: E402
    LOG_AREA_MEAN,
    LOG_AREA_SCALE,
    assign_foreground,
    choose_pilot,
    overlay,
)


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
PENALTIES = [1.0, 3.0, 10.0, 30.0]


def method_name(penalty: float) -> str:
    return f"relaxed_tau_{penalty:g}".replace(".", "p")


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    manifest = storage / "datasets/manifests/puma"
    calibration = storage / "runs/puma/evidence/inference_calibration_v1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=manifest / "splits_v1.csv")
    parser.add_argument("--evidence-split", type=Path, default=calibration / "evidence_split.csv")
    parser.add_argument("--selected-configuration", type=Path, default=calibration / "selected_configuration.json")
    parser.add_argument(
        "--checkpoint", type=Path,
        default=storage / "runs/puma/formal_v1/seed20261022/best.pt",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--transport-stride", type=int, default=8)
    parser.add_argument("--transport-epsilon", type=float, default=4.0)
    parser.add_argument("--transport-iterations", type=int, default=200)
    parser.add_argument("--assignment-chunk-size", type=int, default=8192)
    parser.add_argument(
        "--output-dir", type=Path,
        default=storage / "runs/puma/p2/relaxed_reconstruction_pilot_v1",
    )
    return parser.parse_args()


def relaxed_dual(
    cost: torch.Tensor,
    capacities: torch.Tensor,
    epsilon: float,
    capacity_penalty: float,
    iterations: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return target scaling for source-balanced, target-KL-relaxed transport."""
    log_kernel = -cost / epsilon
    log_target = torch.log(capacities)
    relaxation = capacity_penalty / (capacity_penalty + epsilon)
    log_v = torch.zeros(cost.shape[1], dtype=cost.dtype, device=cost.device)
    for _ in range(iterations):
        log_u = -torch.logsumexp(log_kernel + log_v[None, :], dim=1)
        log_v = relaxation * (
            log_target - torch.logsumexp(log_kernel + log_u[:, None], dim=0)
        )
    log_u = -torch.logsumexp(log_kernel + log_v[None, :], dim=1)
    plan = torch.exp(log_u[:, None] + log_kernel + log_v[None, :])
    achieved = plan.sum(dim=0)
    return log_v, {
        "row_max_abs_error": float((plan.sum(dim=1) - 1.0).abs().max()),
        "capacity_max_abs_residual": float((achieved - capacities).abs().max()),
        "capacity_relative_l1_residual": float(
            (achieved - capacities).abs().sum() / capacities.sum()
        ),
        "achieved_capacity_sum": float(achieved.sum()),
    }


def reconstruct_all(
    output: dict[str, torch.Tensor],
    config: dict[str, object],
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], list[dict[str, object]]]:
    foreground = torch.sigmoid(output["foreground"]) >= float(config["foreground_threshold"])
    centers = extract_peaks(
        torch.sigmoid(output["center"]),
        float(config["center_threshold"]), int(config["nms_radius"]),
    )
    if len(centers) == 0 or not bool(foreground.any()):
        raise RuntimeError("Pilot ROI unexpectedly has empty foreground or no predicted centres")
    center_indices = centers.round().long()
    normalized = output["log_area_normalized"][center_indices[:, 0], center_indices[:, 1]]
    predicted_areas = torch.exp(normalized * LOG_AREA_SCALE + LOG_AREA_MEAN).clamp(4.0, 8192.0)
    foreground_pixels = int(foreground.sum())
    predictions = {
        "predicted_voronoi": assign_foreground(
            foreground, centers, coordinate_scale=1.0,
            additive_score=None, chunk_size=args.assignment_chunk_size,
        )
    }
    stride = args.transport_stride
    points = torch.nonzero(foreground[::stride, ::stride], as_tuple=False).float()
    scaled_centers = centers / stride
    capacities = (predicted_areas / (stride**2)).clamp_min(0.05)
    cost = torch.cdist(points, scaled_centers).square()
    diagnostics = []
    for penalty in PENALTIES:
        log_v, values = relaxed_dual(
            cost, capacities, args.transport_epsilon, penalty, args.transport_iterations
        )
        name = method_name(penalty)
        labels = assign_foreground(
            foreground, centers, coordinate_scale=float(stride),
            additive_score=args.transport_epsilon * log_v,
            chunk_size=args.assignment_chunk_size,
        )
        predictions[name] = labels
        hard_counts = np.bincount(labels.ravel(), minlength=len(centers) + 1)[1:]
        diagnostics.append({
            "method": name, "capacity_penalty": penalty,
            "predicted_centers": len(centers),
            "foreground_pixels": foreground_pixels,
            "raw_capacity_sum_ratio": float(predicted_areas.sum() / foreground_pixels),
            "requested_capacity_sum": float(capacities.sum()),
            "transport_points": len(points),
            "hard_empty_cells": int(np.count_nonzero(hard_counts == 0)),
            **values,
        })
    return predictions, diagnostics


def plot_cases(
    cases: list[dict[str, object]], methods: list[str], path: Path
) -> Path:
    figure, axes = plt.subplots(
        len(cases), 2 + len(methods), figsize=(3.2 * (2 + len(methods)), 3.2 * len(cases))
    )
    for row, case in enumerate(cases):
        axes[row, 0].imshow(case["image"])
        axes[row, 0].set_title(f"{case['cohort']}\n{case['id']}", fontsize=8)
        axes[row, 1].imshow(overlay(case["image"], case["truth"]))
        axes[row, 1].set_title(f"GT: {int(case['truth'].max())}", fontsize=8)
        for column, method in enumerate(methods, start=2):
            metric = case["metrics"][method]
            axes[row, column].imshow(overlay(case["image"], case["predictions"][method]))
            axes[row, column].set_title(
                f"{method}\nAJI+={metric['aji_plus']:.3f}, PQ={metric['pq']:.3f}", fontsize=8
            )
        for axis in axes[row]:
            axis.axis("off")
    figure.suptitle("P2 KL-relaxed capacity reconstruction pilot")
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    return save_figure(figure, path)


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("P2 relaxed PUMA reconstruction pilot requires CUDA")
    for path in [args.splits, args.evidence_split, args.selected_configuration, args.checkpoint]:
        if not path.exists():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.selected_configuration.read_text(encoding="utf-8"))
    splits = pd.read_csv(args.splits)
    evidence = pd.read_csv(args.evidence_split)
    calibration_ids = set(evidence.loc[evidence["evidence_role"] == "calibration", "id"].astype(str))
    candidates = splits.loc[
        (splits["role"] == "val") & splits["id"].astype(str).isin(calibration_ids)
    ].reset_index(drop=True)
    pilot = choose_pilot(candidates)
    device = torch.device("cuda:0")
    model = load_model(args.checkpoint, device)
    rows, diagnostic_rows, cases = [], [], []
    methods = ["predicted_voronoi"] + [method_name(value) for value in PENALTIES]
    for number, sample in enumerate(pilot.itertuples(), start=1):
        image = tifffile.imread(sample.image_path)[..., :3]
        truth = tifffile.imread(sample.label_path).astype(np.int32, copy=False)
        output = infer_full_roi(model, image, 128, args.batch_size, device)
        predictions, diagnostics = reconstruct_all(output, config, args)
        metrics = {}
        for method, prediction in predictions.items():
            metric = evaluate_instances(truth, prediction)
            metrics[method] = metric
            rows.append({
                "image_id": sample.id, "cohort": sample.cohort,
                "method": method, **metric,
            })
        for values in diagnostics:
            diagnostic_rows.append({
                "image_id": sample.id, "cohort": sample.cohort, **values,
            })
        cases.append({
            "id": sample.id, "cohort": sample.cohort, "image": image,
            "truth": truth, "predictions": predictions, "metrics": metrics,
        })
        print(f"[p2-relaxed] {number}/4 {sample.id}", flush=True)

    metric_frame = pd.DataFrame(rows)
    diagnostic_frame = pd.DataFrame(diagnostic_rows)
    summary = metric_frame.groupby("method", as_index=False)[
        ["dice", "aji_plus", "pq", "detection_quality", "segmentation_quality"]
    ].mean()
    relaxed = summary.loc[summary["method"] != "predicted_voronoi"].sort_values(
        ["aji_plus", "pq"], ascending=False
    )
    selected_method = str(relaxed.iloc[0]["method"])
    metric_frame.to_csv(args.output_dir / "per_roi_metrics.csv", index=False)
    diagnostic_frame.to_csv(args.output_dir / "transport_diagnostics.csv", index=False)
    summary.to_csv(args.output_dir / "method_summary.csv", index=False)
    figure_path = args.output_dir / "relaxed_reconstruction_pilot.png"
    figure_pdf = plot_cases(cases, methods, figure_path)
    numeric_finite = np.isfinite(
        metric_frame.select_dtypes(include=[np.number]).to_numpy()
    ).all() and np.isfinite(
        diagnostic_frame.select_dtypes(include=[np.number]).to_numpy()
    ).all()
    passed = bool(
        len(metric_frame) == 4 * len(methods)
        and numeric_finite
        and (diagnostic_frame["row_max_abs_error"] < 1e-4).all()
    )
    means = summary.set_index("method").to_dict(orient="index")
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "p2_puma_kl_relaxed_reconstruction_pilot_v1",
        "purpose": "capacity-penalty calibration on four calibration ROIs; not a scientific result",
        "checkpoint": str(args.checkpoint),
        "frozen_inference": config,
        "reference_method": "predicted_voronoi",
        "capacity_method": "source-balanced, target-KL-relaxed entropic OT hard Laguerre view",
        "capacity_policy": "raw predicted areas; no forced normalization to foreground mass",
        "penalties": PENALTIES,
        "transport": {
            "stride": args.transport_stride, "epsilon": args.transport_epsilon,
            "iterations": args.transport_iterations,
        },
        "selection_rule": "highest mean AJI+ among relaxed-capacity candidates; PQ tie-breaker",
        "selected_relaxed_method": selected_method,
        "selected_capacity_penalty": float(
            selected_method.removeprefix("relaxed_tau_").replace("p", ".")
        ),
        "mean_metrics": means,
        "selected_minus_voronoi": {
            metric: means[selected_method][metric] - means["predicted_voronoi"][metric]
            for metric in ["aji_plus", "pq", "detection_quality", "segmentation_quality"]
        },
        "hidden_challenge_test_read": False,
        "figure": str(figure_path), "figure_pdf": str(figure_pdf),
        "passed": passed,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("P2 KL-RELAXED RECONSTRUCTION PILOT PASSED" if passed else "P2 KL-RELAXED RECONSTRUCTION PILOT FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
