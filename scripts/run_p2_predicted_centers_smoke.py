"""Evaluate fixed peak extraction and predicted-centre OT on the P1 overfit set."""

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
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cells_laguerre.data import MoNuSegPatchDataset  # noqa: E402
from cells_laguerre.geometry.torch_transport import (  # noqa: E402
    squared_distance_cost_torch,
    target_relaxed_sinkhorn_torch,
)
from cells_laguerre.models import P1MultiHeadUNet  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
LOG_AREA_MEAN = 6.0
LOG_AREA_SCALE = 2.0
OT_STRIDE = 8


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    default_run = storage / "runs/p1/multitask_overfit_v1"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index",
        type=Path,
        default=storage / "datasets/manifests/monuseg/patches_v1.csv",
    )
    parser.add_argument("--checkpoint", type=Path, default=default_run / "overfit_model.pt")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--nms-radius", type=int, default=3)
    parser.add_argument("--match-radius", type=float, default=4.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=storage / "runs/p2/predicted_centers_smoke_v1",
    )
    return parser.parse_args()


def geometry(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    centers, areas, labels = [], [], []
    for label in torch.unique(mask):
        if int(label) == 0:
            continue
        pixels = torch.nonzero(mask == label, as_tuple=False).float()
        centers.append(pixels.mean(dim=0))
        areas.append(float(len(pixels)))
        labels.append(int(label))
    return (
        torch.stack(centers),
        torch.tensor(areas, device=mask.device),
        torch.tensor(labels, dtype=torch.long, device=mask.device),
    )


def load_fixed_batch(index: Path) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    dataset = MoNuSegPatchDataset(index, "train", augment=False)
    chosen = [0, len(dataset) // 3, 2 * len(dataset) // 3, len(dataset) - 1]
    samples = [dataset[item] for item in chosen]
    return (
        torch.stack([sample["image"] for sample in samples]),
        torch.stack([sample["instances"] for sample in samples]),
        [str(sample["patch_id"]) for sample in samples],
    )


def extract_peaks(probability: torch.Tensor, threshold: float, radius: int) -> torch.Tensor:
    kernel = 2 * radius + 1
    pooled = F.max_pool2d(
        probability[None, None], kernel_size=kernel, stride=1, padding=radius
    )[0, 0]
    peak_mask = (probability >= threshold) & (probability == pooled)
    coordinates = torch.nonzero(peak_mask, as_tuple=False)
    if len(coordinates) == 0:
        return coordinates.float()
    scores = probability[coordinates[:, 0], coordinates[:, 1]]
    return coordinates[torch.argsort(scores, descending=True)].float()


def match_centers(
    truth: torch.Tensor, prediction: torch.Tensor, radius: float
) -> tuple[list[tuple[int, int]], np.ndarray]:
    if len(truth) == 0 or len(prediction) == 0:
        return [], np.empty(0, dtype=np.float64)
    distance = torch.cdist(truth, prediction).cpu().numpy()
    rows, columns = linear_sum_assignment(distance)
    keep = distance[rows, columns] <= radius
    matches = [(int(row), int(column)) for row, column in zip(rows[keep], columns[keep])]
    return matches, distance[rows[keep], columns[keep]]


def transport_accuracy(
    mask: torch.Tensor,
    centers_full: torch.Tensor,
    capacities_full: torch.Tensor,
    predicted_to_truth: dict[int, int] | None = None,
) -> float:
    downsampled = mask[::OT_STRIDE, ::OT_STRIDE]
    points = torch.nonzero(downsampled > 0, as_tuple=False).float()
    truth_labels = downsampled[downsampled > 0]
    truth_centers, _, truth_ids = geometry(mask)
    truth_lookup = {int(label): index for index, label in enumerate(truth_ids)}
    truth = torch.tensor(
        [truth_lookup[int(label)] for label in truth_labels],
        dtype=torch.long,
        device=mask.device,
    )
    plan = target_relaxed_sinkhorn_torch(
        squared_distance_cost_torch(points, centers_full / OT_STRIDE),
        (capacities_full / (OT_STRIDE**2)).clamp_min(0.05),
        epsilon=4.0,
        capacity_penalty=10.0,
        iterations=24,
    )
    assigned = plan.argmax(dim=1)
    if predicted_to_truth is None:
        mapped = assigned
    else:
        mapped = torch.full_like(assigned, -1)
        for predicted_index, truth_index in predicted_to_truth.items():
            mapped[assigned == predicted_index] = truth_index
    return float((mapped == truth).float().mean())


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("P2 predicted-centre smoke test requires CUDA")
    device = torch.device("cuda:0")
    images, instances, patch_ids = load_fixed_batch(args.index)
    images, instances = images.to(device), instances.to(device)
    model = P1MultiHeadUNet().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with torch.no_grad():
        output = model(images)
        center_probability = torch.sigmoid(output["center"])

    rows = []
    total_tp = total_pred = total_truth = 0
    all_distances: list[float] = []
    gt_ot, predicted_ot = [], []
    figure, axes = plt.subplots(len(images), 3, figsize=(10, 3.3 * len(images)))
    for batch_index, mask in enumerate(instances):
        truth_centers, truth_areas, _ = geometry(mask)
        predicted_centers = extract_peaks(
            center_probability[batch_index], args.threshold, args.nms_radius
        )
        matches, distances = match_centers(
            truth_centers, predicted_centers, args.match_radius
        )
        mapping = {predicted: truth for truth, predicted in matches}
        tp = len(matches)
        total_tp += tp
        total_pred += len(predicted_centers)
        total_truth += len(truth_centers)
        all_distances.extend(distances.tolist())

        area_map = output["log_area_normalized"][batch_index]
        truth_indices = truth_centers.round().long()
        gt_predicted_areas = torch.exp(
            area_map[truth_indices[:, 0], truth_indices[:, 1]] * LOG_AREA_SCALE
            + LOG_AREA_MEAN
        )
        if len(predicted_centers):
            predicted_indices = predicted_centers.round().long()
            predicted_areas = torch.exp(
                area_map[predicted_indices[:, 0], predicted_indices[:, 1]]
                * LOG_AREA_SCALE
                + LOG_AREA_MEAN
            )
            predicted_accuracy = transport_accuracy(
                mask, predicted_centers, predicted_areas, mapping
            )
        else:
            predicted_accuracy = 0.0
        gt_accuracy = transport_accuracy(mask, truth_centers, gt_predicted_areas)
        gt_ot.append(gt_accuracy)
        predicted_ot.append(predicted_accuracy)
        rows.append({
            "patch_id": patch_ids[batch_index],
            "truth_centers": len(truth_centers),
            "predicted_centers": len(predicted_centers),
            "true_positives": tp,
            "false_positives": len(predicted_centers) - tp,
            "false_negatives": len(truth_centers) - tp,
            "mean_localization_error_px": float(np.mean(distances)) if len(distances) else None,
            "gt_center_ot_accuracy": gt_accuracy,
            "predicted_center_ot_accuracy": predicted_accuracy,
        })

        image = images[batch_index].detach().cpu().permute(1, 2, 0)
        axes[batch_index, 0].imshow(image)
        axes[batch_index, 0].set_title("image")
        axes[batch_index, 1].imshow(center_probability[batch_index].detach().cpu(), cmap="magma", vmin=0, vmax=1)
        axes[batch_index, 1].scatter(predicted_centers[:, 1].cpu(), predicted_centers[:, 0].cpu(), s=22, facecolors="none", edgecolors="cyan")
        axes[batch_index, 1].set_title(f"predicted peaks: {len(predicted_centers)}")
        axes[batch_index, 2].imshow(image)
        axes[batch_index, 2].scatter(truth_centers[:, 1].cpu(), truth_centers[:, 0].cpu(), s=22, marker="+", c="lime", label="GT")
        if len(predicted_centers):
            axes[batch_index, 2].scatter(predicted_centers[:, 1].cpu(), predicted_centers[:, 0].cpu(), s=24, facecolors="none", edgecolors="red", label="pred")
        axes[batch_index, 2].set_title("GT (+) vs predicted (circle)")
        for axis in axes[batch_index]:
            axis.axis("off")

    precision = total_tp / max(total_pred, 1)
    recall = total_tp / max(total_truth, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    mean_gt_ot = float(np.mean(gt_ot))
    mean_predicted_ot = float(np.mean(predicted_ot))
    passed = bool(
        precision > 0.90
        and recall > 0.90
        and np.mean(all_distances) < 2.0
        and mean_predicted_ot > 0.90
        and mean_gt_ot - mean_predicted_ot < 0.08
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure_path = args.output_dir / "predicted_centers.png"
    figure.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "p2_predicted_centers_smoke_v1",
        "purpose": "peak extraction and predicted-centre integration on overfit training patches; not a scientific result",
        "checkpoint": str(args.checkpoint),
        "threshold": args.threshold,
        "nms_radius_px": args.nms_radius,
        "match_radius_px": args.match_radius,
        "total_truth_centers": total_truth,
        "total_predicted_centers": total_pred,
        "true_positives": total_tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_localization_error_px": float(np.mean(all_distances)),
        "mean_gt_center_ot_accuracy": mean_gt_ot,
        "mean_predicted_center_ot_accuracy": mean_predicted_ot,
        "ot_accuracy_drop": mean_gt_ot - mean_predicted_ot,
        "patches": rows,
        "sealed_test_read": False,
        "supplemental_holdout_read": False,
        "passed": passed,
    }
    report_path = args.output_dir / "summary.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Figure: {figure_path}")
    print(f"Report: {report_path}")
    print("P2 PREDICTED CENTERS SMOKE PASSED" if passed else "P2 PREDICTED CENTERS SMOKE FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
