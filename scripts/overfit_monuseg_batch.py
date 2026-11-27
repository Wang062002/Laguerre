"""Overfit four fixed MoNuSeg patches to validate the full training path."""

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

from cells_laguerre.data import MoNuSegPatchDataset, foreground_and_boundary  # noqa: E402
from cells_laguerre.models import SmallUNet  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index",
        type=Path,
        default=storage / "datasets/manifests/monuseg/patches_v1.csv",
    )
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=storage / "runs/training_checks/overfit_batch_v1",
    )
    return parser.parse_args()


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    numerator = 2 * (probability * target).sum(dim=(1, 2)) + 1.0
    denominator = probability.sum(dim=(1, 2)) + target.sum(dim=(1, 2)) + 1.0
    return 1.0 - (numerator / denominator).mean()


def binary_iou(logits: torch.Tensor, target: torch.Tensor) -> float:
    prediction = torch.sigmoid(logits) >= 0.5
    truth = target >= 0.5
    intersection = (prediction & truth).sum().item()
    union = (prediction | truth).sum().item()
    return float(intersection / max(union, 1))


def boundary_f1(logits: torch.Tensor, target: torch.Tensor) -> float:
    prediction = torch.sigmoid(logits) >= 0.5
    truth = target >= 0.5
    tp = (prediction & truth).sum().item()
    fp = (prediction & ~truth).sum().item()
    fn = (~prediction & truth).sum().item()
    return float((2 * tp) / max(2 * tp + fp + fn, 1))


def load_fixed_batch(index_path: Path) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    dataset = MoNuSegPatchDataset(index_path, "train", augment=False)
    chosen = [0, len(dataset) // 3, 2 * len(dataset) // 3, len(dataset) - 1]
    samples = [dataset[index] for index in chosen]
    images = torch.stack([sample["image"] for sample in samples])
    targets = []
    for sample in samples:
        foreground, boundary = foreground_and_boundary(sample["instances"].numpy())
        targets.append(torch.from_numpy(np.stack([foreground, boundary])))
    return images, torch.stack(targets).float(), [str(sample["patch_id"]) for sample in samples]


def save_visualization(
    path: Path, images: torch.Tensor, targets: torch.Tensor, logits: torch.Tensor
) -> None:
    probabilities = torch.sigmoid(logits).detach().cpu()
    images = images.detach().cpu()
    targets = targets.detach().cpu()
    fig, axes = plt.subplots(len(images), 5, figsize=(15, 3 * len(images)))
    for row in range(len(images)):
        axes[row, 0].imshow(images[row].permute(1, 2, 0))
        axes[row, 0].set_title("image")
        axes[row, 1].imshow(targets[row, 0], cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title("GT foreground")
        axes[row, 2].imshow(probabilities[row, 0], cmap="gray", vmin=0, vmax=1)
        axes[row, 2].set_title("pred foreground")
        axes[row, 3].imshow(targets[row, 1], cmap="magma", vmin=0, vmax=1)
        axes[row, 3].set_title("GT boundary")
        axes[row, 4].imshow(probabilities[row, 1], cmap="magma", vmin=0, vmax=1)
        axes[row, 4].set_title("pred boundary")
        for axis in axes[row]:
            axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This GPU training-path check requires CUDA")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    images, targets, patch_ids = load_fixed_batch(args.index)
    images, targets = images.to(device), targets.to(device)

    model = SmallUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    boundary_positive = targets[:, 1].sum()
    boundary_negative = targets[:, 1].numel() - boundary_positive
    boundary_weight = torch.clamp(boundary_negative / boundary_positive.clamp_min(1), 1, 12)

    history = []
    initial_loss = None
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        foreground_loss = (
            F.binary_cross_entropy_with_logits(logits[:, 0], targets[:, 0])
            + dice_loss(logits[:, 0], targets[:, 0])
        )
        boundary_loss = (
            F.binary_cross_entropy_with_logits(
                logits[:, 1], targets[:, 1], pos_weight=boundary_weight
            )
            + dice_loss(logits[:, 1], targets[:, 1])
        )
        loss = foreground_loss + boundary_loss
        loss.backward()
        optimizer.step()
        value = float(loss.detach())
        if initial_loss is None:
            initial_loss = value
        if step == 1 or step % 25 == 0 or step == args.steps:
            record = {"step": step, "loss": value}
            history.append(record)
            print(f"step={step:04d} loss={value:.6f}")

    model.eval()
    with torch.no_grad():
        logits = model(images)
    final_loss = history[-1]["loss"]
    foreground_iou = binary_iou(logits[:, 0], targets[:, 0])
    contour_f1 = boundary_f1(logits[:, 1], targets[:, 1])
    loss_ratio = final_loss / float(initial_loss)
    passed = loss_ratio < 0.55 and foreground_iou > 0.75 and contour_f1 > 0.55

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "overfit_predictions.png"
    checkpoint_path = args.output_dir / "overfit_model.pt"
    report_path = args.output_dir / "overfit_report.json"
    save_visualization(figure_path, images, targets, logits)
    torch.save({"model": model.state_dict(), "smoke_test_only": True}, checkpoint_path)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "training-path smoke test; not a scientific result",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "steps": args.steps,
        "patch_ids": patch_ids,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_ratio": loss_ratio,
        "foreground_iou": foreground_iou,
        "boundary_f1": contour_f1,
        "history": history,
        "sealed_test_read": False,
        "supplemental_holdout_read": False,
        "passed": passed,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Figure: {figure_path}")
    print(f"Report: {report_path}")
    print("OVERFIT SMOKE TEST PASSED" if passed else "OVERFIT SMOKE TEST FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
