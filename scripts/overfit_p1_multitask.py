"""Overfit four MoNuSeg patches with the minimal P1 multi-head model."""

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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index",
        type=Path,
        default=storage / "datasets/manifests/monuseg/patches_v1.csv",
    )
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=storage / "runs/p1/multitask_overfit_v1",
    )
    return parser.parse_args()


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    numerator = 2 * (probability * target).sum(dim=(1, 2)) + 1.0
    denominator = probability.sum(dim=(1, 2)) + target.sum(dim=(1, 2)) + 1.0
    return 1.0 - (numerator / denominator).mean()


def geometry_from_mask(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    centers, areas, labels = [], [], []
    for label in torch.unique(mask):
        if int(label) == 0:
            continue
        pixels = torch.nonzero(mask == label, as_tuple=False).float()
        centers.append(pixels.mean(dim=0))
        areas.append(float(len(pixels)))
        labels.append(int(label))
    if not centers:
        return (
            torch.empty((0, 2), device=mask.device),
            torch.empty((0,), device=mask.device),
            torch.empty((0,), device=mask.device, dtype=torch.long),
        )
    return (
        torch.stack(centers),
        torch.tensor(areas, device=mask.device),
        torch.tensor(labels, device=mask.device, dtype=torch.long),
    )


def center_heatmap(mask: torch.Tensor, sigma: float = 2.0) -> torch.Tensor:
    height, width = mask.shape
    result = torch.zeros((height, width), dtype=torch.float32, device=mask.device)
    centers, _, _ = geometry_from_mask(mask)
    radius = int(3 * sigma)
    for center in centers:
        cy, cx = center
        y0, y1 = max(0, int(cy) - radius), min(height, int(cy) + radius + 1)
        x0, x1 = max(0, int(cx) - radius), min(width, int(cx) + radius + 1)
        gy = torch.arange(y0, y1, device=mask.device) - cy
        gx = torch.arange(x0, x1, device=mask.device) - cx
        gaussian = torch.exp(-(gy[:, None].square() + gx[None, :].square()) / (2 * sigma**2))
        result[y0:y1, x0:x1] = torch.maximum(result[y0:y1, x0:x1], gaussian)
    return result


def load_fixed_batch(index: Path) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    dataset = MoNuSegPatchDataset(index, "train", augment=False)
    chosen = [0, len(dataset) // 3, 2 * len(dataset) // 3, len(dataset) - 1]
    samples = [dataset[index] for index in chosen]
    return (
        torch.stack([sample["image"] for sample in samples]),
        torch.stack([sample["instances"] for sample in samples]),
        [str(sample["patch_id"]) for sample in samples],
    )


def area_loss(
    prediction: torch.Tensor, instances: torch.Tensor
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    losses, predicted_all, true_all = [], [], []
    for batch_index, mask in enumerate(instances):
        centers, areas, _ = geometry_from_mask(mask)
        if len(centers) == 0:
            continue
        indices = centers.round().long()
        predicted_normalized = prediction[batch_index, indices[:, 0], indices[:, 1]]
        target_normalized = (torch.log(areas) - LOG_AREA_MEAN) / LOG_AREA_SCALE
        losses.append(F.smooth_l1_loss(predicted_normalized, target_normalized))
        predicted_all.append(torch.exp(predicted_normalized * LOG_AREA_SCALE + LOG_AREA_MEAN))
        true_all.append(areas)
    if not losses:
        return prediction.sum() * 0.0, predicted_all, true_all
    return torch.stack(losses).mean(), predicted_all, true_all


def discriminative_embedding_loss(embedding: torch.Tensor, instances: torch.Tensor) -> torch.Tensor:
    sample_losses = []
    for batch_index, mask in enumerate(instances):
        means, variance_terms = [], []
        for label in torch.unique(mask):
            if int(label) == 0:
                continue
            pixels = embedding[batch_index, :, mask == label].T
            mean = pixels.mean(dim=0)
            means.append(mean)
            variance_terms.append(torch.relu(torch.linalg.vector_norm(pixels - mean, dim=1) - 0.35).square().mean())
        if not variance_terms:
            continue
        variance = torch.stack(variance_terms).mean()
        if len(means) > 1:
            means_tensor = torch.stack(means)
            distances = torch.cdist(means_tensor, means_tensor)
            keep = ~torch.eye(len(means), dtype=torch.bool, device=mask.device)
            separation = torch.relu(1.0 - distances[keep]).square().mean()
        else:
            separation = variance.new_zeros(())
        sample_losses.append(variance + separation)
    if not sample_losses:
        return embedding.sum() * 0.0
    return torch.stack(sample_losses).mean()


def transport_loss(
    log_area_prediction: torch.Tensor,
    instances: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    losses, correct, total = [], 0, 0
    for batch_index, full_mask in enumerate(instances):
        downsampled = full_mask[::OT_STRIDE, ::OT_STRIDE]
        active = torch.unique(downsampled)
        active = active[active > 0]
        if len(active) < 2:
            continue
        points = torch.nonzero(downsampled > 0, as_tuple=False).float()
        truth_labels = downsampled[downsampled > 0]
        centers, _, labels = geometry_from_mask(full_mask)
        lookup = {int(label): index for index, label in enumerate(labels)}
        selected = torch.tensor([lookup[int(label)] for label in active], device=instances.device)
        centers = centers[selected] / OT_STRIDE
        center_indices = (centers * OT_STRIDE).round().long()
        normalized = log_area_prediction[
            batch_index, center_indices[:, 0], center_indices[:, 1]
        ]
        capacities = torch.exp(normalized * LOG_AREA_SCALE + LOG_AREA_MEAN) / (OT_STRIDE**2)
        remap = torch.empty(int(active.max()) + 1, dtype=torch.long, device=instances.device)
        for new_index, label in enumerate(active):
            remap[label] = new_index
        truth = remap[truth_labels]
        plan = target_relaxed_sinkhorn_torch(
            squared_distance_cost_torch(points, centers),
            capacities.clamp_min(0.05),
            epsilon=4.0,
            capacity_penalty=10.0,
            iterations=12,
        )
        losses.append(-torch.log(plan[torch.arange(len(points), device=points.device), truth].clamp_min(1e-8)).mean())
        correct += int((plan.argmax(dim=1) == truth).sum().detach())
        total += len(points)
    if not losses:
        return log_area_prediction.sum() * 0.0, 0.0
    return torch.stack(losses).mean(), correct / max(total, 1)


def binary_iou(logits: torch.Tensor, target: torch.Tensor) -> float:
    prediction = torch.sigmoid(logits) >= 0.5
    truth = target >= 0.5
    return float((prediction & truth).sum() / (prediction | truth).sum().clamp_min(1))


def save_figure(
    path: Path,
    images: torch.Tensor,
    foreground: torch.Tensor,
    centers: torch.Tensor,
    output: dict[str, torch.Tensor],
) -> None:
    images = images.detach().cpu()
    foreground = foreground.detach().cpu()
    centers = centers.detach().cpu()
    pred_fg = torch.sigmoid(output["foreground"]).detach().cpu()
    pred_center = torch.sigmoid(output["center"]).detach().cpu()
    fig, axes = plt.subplots(len(images), 5, figsize=(15, 3 * len(images)))
    for row in range(len(images)):
        panels = [images[row].permute(1, 2, 0), foreground[row], pred_fg[row], centers[row], pred_center[row]]
        titles = ["image", "GT foreground", "pred foreground", "GT centres", "pred centres"]
        for column, (panel, title) in enumerate(zip(panels, titles)):
            axes[row, column].imshow(panel, cmap=None if column == 0 else "magma")
            axes[row, column].set_title(title)
            axes[row, column].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("P1 overfit requires CUDA")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    images, instances, patch_ids = load_fixed_batch(args.index)
    images, instances = images.to(device), instances.to(device)
    foreground = (instances > 0).float()
    centers_target = torch.stack([center_heatmap(mask) for mask in instances])

    model = P1MultiHeadUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    center_positive = (centers_target > 0.1).sum()
    center_negative = centers_target.numel() - center_positive
    center_weight = torch.clamp(center_negative / center_positive.clamp_min(1), 1, 30)
    history, initial_loss = [], None

    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model(images)
        foreground_loss = F.binary_cross_entropy_with_logits(output["foreground"], foreground) + dice_loss(output["foreground"], foreground)
        center_loss_value = F.binary_cross_entropy_with_logits(output["center"], centers_target, pos_weight=center_weight) + dice_loss(output["center"], centers_target)
        area_loss_value, _, _ = area_loss(output["log_area_normalized"], instances)
        embedding_loss = discriminative_embedding_loss(output["embedding"], instances)
        ot_loss, _ = transport_loss(output["log_area_normalized"], instances)
        loss = foreground_loss + center_loss_value + 5.0 * area_loss_value + 0.1 * embedding_loss + 0.25 * ot_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        value = float(loss.detach())
        if initial_loss is None:
            initial_loss = value
        if step == 1 or step % 25 == 0 or step == args.steps:
            record = {
                "step": step,
                "loss": value,
                "foreground": float(foreground_loss.detach()),
                "center": float(center_loss_value.detach()),
                "area": float(area_loss_value.detach()),
                "embedding": float(embedding_loss.detach()),
                "transport": float(ot_loss.detach()),
            }
            history.append(record)
            print(" ".join(f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}" for key, value in record.items()))

    model.eval()
    with torch.no_grad():
        output = model(images)
        final_area_loss, predicted_areas, true_areas = area_loss(output["log_area_normalized"], instances)
        _, ot_accuracy = transport_loss(output["log_area_normalized"], instances)
        area_mape = float(torch.cat([torch.abs(pred - truth) / truth for pred, truth in zip(predicted_areas, true_areas)]).mean())
        center_gt_score = float(torch.stack([
            torch.sigmoid(output["center"][batch_index])[tuple(geometry_from_mask(mask)[0].round().long().T)].mean()
            for batch_index, mask in enumerate(instances)
        ]).mean())
        foreground_iou = binary_iou(output["foreground"], foreground)

    loss_ratio = history[-1]["loss"] / initial_loss
    passed = bool(
        loss_ratio < 0.40
        and foreground_iou > 0.90
        and center_gt_score > 0.75
        and area_mape < 0.25
        and ot_accuracy > 0.90
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure = args.output_dir / "overfit_predictions.png"
    checkpoint = args.output_dir / "overfit_model.pt"
    report_path = args.output_dir / "summary.json"
    save_figure(figure, images, foreground, centers_target, output)
    torch.save({"model": model.state_dict(), "smoke_test_only": True}, checkpoint)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "p1_multitask_overfit_v1",
        "purpose": "four-patch overfit and integration check; not a scientific result",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "steps": args.steps,
        "patch_ids": patch_ids,
        "area_loss_weight": 5.0,
        "ot_grid_stride": OT_STRIDE,
        "loss_ratio": loss_ratio,
        "foreground_iou": foreground_iou,
        "center_probability_at_gt": center_gt_score,
        "area_mape": area_mape,
        "transport_hard_accuracy": ot_accuracy,
        "final_area_loss": float(final_area_loss),
        "history": history,
        "sealed_test_read": False,
        "supplemental_holdout_read": False,
        "passed": passed,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Figure: {figure}")
    print(f"Report: {report_path}")
    print("P1 MULTITASK OVERFIT PASSED" if passed else "P1 MULTITASK OVERFIT FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
