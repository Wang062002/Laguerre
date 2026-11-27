"""P2 pilot: reconstruct PUMA instances from frozen predicted foreground/centres."""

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
from skimage.segmentation import relabel_sequential  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from calibrate_puma_full_roi_inference import infer_full_roi, make_eval_args  # noqa: E402
from cells_laguerre.evaluation import evaluate_instances  # noqa: E402
from cells_laguerre.models import P1MultiHeadUNet  # noqa: E402
from evaluate_puma_full_roi import analyze_roi, geometry_from_labels, load_model, save_figure  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
LOG_AREA_MEAN = 6.0
LOG_AREA_SCALE = 2.0
METHODS = ["predicted_voronoi", "predicted_capacity_laguerre"]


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
    parser.add_argument("--transport-iterations", type=int, default=100)
    parser.add_argument("--assignment-chunk-size", type=int, default=8192)
    parser.add_argument(
        "--output-dir", type=Path,
        default=storage / "runs/puma/p2/reconstruction_pilot_v1",
    )
    return parser.parse_args()


def choose_pilot(frame: pd.DataFrame) -> pd.DataFrame:
    chosen = []
    for cohort, group in frame.groupby("cohort", sort=True):
        group = group.sort_values("area_supervision_eligible_instances").reset_index(drop=True)
        for quantile in [0.3, 0.7]:
            index = int(round(quantile * (len(group) - 1)))
            chosen.append(group.iloc[index])
    return pd.DataFrame(chosen).drop_duplicates("id").reset_index(drop=True)


def balanced_dual(
    points: torch.Tensor,
    centers: torch.Tensor,
    capacities: torch.Tensor,
    epsilon: float,
    iterations: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return the target log-scaling for balanced entropic transport."""
    cost = torch.cdist(points, centers).square()
    log_kernel = -cost / epsilon
    log_target = torch.log(capacities)
    log_v = torch.zeros(len(centers), dtype=points.dtype, device=points.device)
    for _ in range(iterations):
        log_u = -torch.logsumexp(log_kernel + log_v[None, :], dim=1)
        log_v = log_target - torch.logsumexp(log_kernel + log_u[:, None], dim=0)
    log_u = -torch.logsumexp(log_kernel + log_v[None, :], dim=1)
    plan = torch.exp(log_u[:, None] + log_kernel + log_v[None, :])
    diagnostics = {
        "row_max_abs_error": float((plan.sum(dim=1) - 1.0).abs().max()),
        "capacity_max_abs_error": float((plan.sum(dim=0) - capacities).abs().max()),
        "capacity_relative_l1_error": float(
            (plan.sum(dim=0) - capacities).abs().sum() / capacities.sum()
        ),
    }
    return log_v, diagnostics


def assign_foreground(
    foreground: torch.Tensor,
    centers: torch.Tensor,
    *,
    coordinate_scale: float,
    additive_score: torch.Tensor | None,
    chunk_size: int,
) -> np.ndarray:
    """Hard-assign foreground pixels using squared distance minus additive score."""
    result = torch.zeros(foreground.shape, dtype=torch.int32, device=foreground.device)
    points = torch.nonzero(foreground, as_tuple=False).float()
    scaled_centers = centers / coordinate_scale
    for start in range(0, len(points), chunk_size):
        chunk = points[start:start + chunk_size]
        cost = torch.cdist(chunk / coordinate_scale, scaled_centers).square()
        if additive_score is not None:
            cost = cost - additive_score[None, :]
        labels = torch.argmin(cost, dim=1).to(torch.int32) + 1
        coordinates = chunk.long()
        result[coordinates[:, 0], coordinates[:, 1]] = labels
    array = result.cpu().numpy()
    relabeled, _, _ = relabel_sequential(array)
    return relabeled.astype(np.int32, copy=False)


def reconstruct(
    output: dict[str, torch.Tensor],
    center_threshold: float,
    nms_radius: int,
    foreground_threshold: float,
    transport_stride: int,
    epsilon: float,
    iterations: int,
    chunk_size: int,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    dummy = np.zeros(output["foreground"].shape, dtype=np.int32)
    args = make_eval_args(foreground_threshold, center_threshold, nms_radius, 4.0)
    center_result = analyze_roi(output, dummy, set(), args, output["foreground"].device)
    centers = center_result["predicted_centers"]
    foreground = torch.sigmoid(output["foreground"]) >= foreground_threshold
    if len(centers) == 0 or not bool(foreground.any()):
        empty = np.zeros(foreground.shape, dtype=np.int32)
        return {method: empty.copy() for method in METHODS}, {
            "predicted_centers": len(centers), "foreground_pixels": int(foreground.sum()),
            "raw_capacity_sum_ratio": None,
        }

    center_indices = centers.round().long()
    normalized = output["log_area_normalized"][center_indices[:, 0], center_indices[:, 1]]
    predicted_areas = torch.exp(normalized * LOG_AREA_SCALE + LOG_AREA_MEAN).clamp(4.0, 8192.0)
    foreground_pixels = int(foreground.sum())
    raw_ratio = float(predicted_areas.sum() / max(foreground_pixels, 1))
    voronoi = assign_foreground(
        foreground, centers, coordinate_scale=1.0,
        additive_score=None, chunk_size=chunk_size,
    )

    downsampled = foreground[::transport_stride, ::transport_stride]
    transport_points = torch.nonzero(downsampled, as_tuple=False).float()
    transport_centers = centers / transport_stride
    capacities = (predicted_areas / (transport_stride**2)).clamp_min(0.05)
    capacities = capacities * (len(transport_points) / capacities.sum())
    log_v, diagnostics = balanced_dual(
        transport_points, transport_centers, capacities, epsilon, iterations
    )
    # The row-wise argmax of the entropic plan is a power/Laguerre assignment
    # with additive score epsilon * log_v in the transport coordinate system.
    laguerre = assign_foreground(
        foreground, centers, coordinate_scale=float(transport_stride),
        additive_score=epsilon * log_v, chunk_size=chunk_size,
    )
    hard_counts = np.bincount(laguerre.ravel(), minlength=len(centers) + 1)[1:]
    diagnostics.update({
        "predicted_centers": len(centers),
        "foreground_pixels": foreground_pixels,
        "raw_capacity_sum_ratio": raw_ratio,
        "normalized_capacity_sum": float(capacities.sum()),
        "transport_points": len(transport_points),
        "hard_empty_cells": int(np.count_nonzero(hard_counts == 0)),
    })
    return {
        "predicted_voronoi": voronoi,
        "predicted_capacity_laguerre": laguerre,
    }, diagnostics


def color_instances(labels: np.ndarray) -> np.ndarray:
    result = np.zeros((*labels.shape, 3), dtype=np.float32)
    values = labels.astype(np.uint64)
    for channel, multiplier in enumerate([37, 67, 97]):
        result[..., channel] = ((values * multiplier + 29) % 255) / 255.0
    result[labels == 0] = 0
    return result


def overlay(image: np.ndarray, labels: np.ndarray) -> np.ndarray:
    base = image[..., :3].astype(np.float32) / 255.0
    colors = color_instances(labels)
    mask = labels > 0
    result = base.copy()
    result[mask] = 0.55 * base[mask] + 0.45 * colors[mask]
    return result


def plot_cases(cases: list[dict[str, object]], path: Path) -> Path:
    figure, axes = plt.subplots(len(cases), 4, figsize=(14, 3.5 * len(cases)))
    for row, case in enumerate(cases):
        image, truth = case["image"], case["truth"]
        axes[row, 0].imshow(image[..., :3])
        axes[row, 0].set_title(f"{case['cohort']}\n{case['id']}", fontsize=8)
        axes[row, 1].imshow(overlay(image, truth))
        axes[row, 1].set_title(f"GT instances: {int(truth.max())}", fontsize=8)
        for column, method in enumerate(METHODS, start=2):
            metric = case["metrics"][method]
            axes[row, column].imshow(overlay(image, case[method]))
            axes[row, column].set_title(
                f"{method.replace('_', ' ')}\nAJI+={metric['aji_plus']:.3f}, PQ={metric['pq']:.3f}",
                fontsize=8,
            )
        for axis in axes[row]:
            axis.axis("off")
    figure.suptitle("P2 reconstruction pilot: same predicted foreground and centres")
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    return save_figure(figure, path)


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("P2 PUMA reconstruction pilot requires CUDA")
    if args.transport_stride <= 0 or args.transport_epsilon <= 0 or args.transport_iterations <= 0:
        raise ValueError("Transport parameters must be positive")
    for path in [args.splits, args.evidence_split, args.selected_configuration, args.checkpoint]:
        if not path.exists():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.selected_configuration.read_text(encoding="utf-8"))
    if int(config["stride"]) != 128:
        raise ValueError("Frozen inference protocol must use stride 128")
    splits = pd.read_csv(args.splits)
    evidence = pd.read_csv(args.evidence_split)
    calibration_ids = set(evidence.loc[evidence["evidence_role"] == "calibration", "id"].astype(str))
    candidates = splits.loc[
        (splits["role"] == "val") & (splits["id"].astype(str).isin(calibration_ids))
    ].reset_index(drop=True)
    pilot = choose_pilot(candidates)
    device = torch.device("cuda:0")
    model = load_model(args.checkpoint, device)
    rows, diagnostics, cases = [], [], []
    for number, sample in enumerate(pilot.itertuples(), start=1):
        image = tifffile.imread(sample.image_path)[..., :3]
        truth = tifffile.imread(sample.label_path).astype(np.int32, copy=False)
        output = infer_full_roi(model, image, 128, args.batch_size, device)
        predictions, diagnostic = reconstruct(
            output,
            float(config["center_threshold"]), int(config["nms_radius"]),
            float(config["foreground_threshold"]), args.transport_stride,
            args.transport_epsilon, args.transport_iterations,
            args.assignment_chunk_size,
        )
        case_metrics = {}
        for method, prediction in predictions.items():
            metric = evaluate_instances(truth, prediction)
            case_metrics[method] = metric
            rows.append({
                "image_id": sample.id, "cohort": sample.cohort,
                "method": method, **metric,
            })
        diagnostics.append({"image_id": sample.id, "cohort": sample.cohort, **diagnostic})
        cases.append({
            "id": sample.id, "cohort": sample.cohort, "image": image,
            "truth": truth, **predictions, "metrics": case_metrics,
        })
        print(f"[p2-pilot] {number}/4 {sample.id}", flush=True)

    metrics = pd.DataFrame(rows)
    diagnostic_frame = pd.DataFrame(diagnostics)
    metrics.to_csv(args.output_dir / "per_roi_metrics.csv", index=False)
    diagnostic_frame.to_csv(args.output_dir / "transport_diagnostics.csv", index=False)
    method_summary = metrics.groupby("method", as_index=False)[
        ["dice", "aji_plus", "pq", "detection_quality", "segmentation_quality"]
    ].mean()
    method_summary.to_csv(args.output_dir / "method_summary.csv", index=False)
    figure_path = args.output_dir / "reconstruction_pilot.png"
    figure_pdf = plot_cases(cases, figure_path)
    finite = np.isfinite(metrics.select_dtypes(include=[np.number]).to_numpy()).all()
    passed = bool(
        len(metrics) == 4 * len(METHODS)
        and finite
        and (diagnostic_frame["row_max_abs_error"] < 1e-4).all()
        and (diagnostic_frame["capacity_relative_l1_error"] < 1e-4).all()
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "p2_puma_reconstruction_pilot_v1",
        "purpose": "four-ROI integration pilot on post-processing calibration data; not a scientific result",
        "checkpoint": str(args.checkpoint),
        "frozen_inference": config,
        "methods": {
            "predicted_voronoi": "hard nearest-centre assignment within predicted foreground",
            "predicted_capacity_laguerre": "balanced entropic OT dual solved on stride-8 foreground; full-resolution hard Laguerre view",
        },
        "capacity_policy": "predicted areas are renormalized to predicted foreground mass",
        "transport": {
            "stride": args.transport_stride, "epsilon": args.transport_epsilon,
            "iterations": args.transport_iterations,
        },
        "pilot_rois": pilot[["id", "cohort"]].to_dict(orient="records"),
        "mean_metrics": method_summary.set_index("method").to_dict(orient="index"),
        "hidden_challenge_test_read": False,
        "figure": str(figure_path), "figure_pdf": str(figure_pdf),
        "passed": passed,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("P2 PUMA RECONSTRUCTION PILOT PASSED" if passed else "P2 PUMA RECONSTRUCTION PILOT FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
