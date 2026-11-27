"""Overfit four PUMA patches using unbiased geometry targets."""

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
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from cells_laguerre.data import PUMAPatchDataset  # noqa: E402
from cells_laguerre.models import P1MultiHeadUNet  # noqa: E402
from overfit_p1_multitask import (  # noqa: E402
    area_loss,
    binary_iou,
    center_heatmap,
    dice_loss,
    discriminative_embedding_loss,
    geometry_from_mask,
    transport_loss,
)


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index", type=Path, default=storage / "datasets/manifests/puma/patches_v1.csv"
    )
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument(
        "--output-dir", type=Path, default=storage / "runs/puma/overfit_batch_v1"
    )
    return parser.parse_args()


def load_batch(index: Path):
    dataset = PUMAPatchDataset(index, "train", augment=False)
    frame = dataset.rows
    selected = []
    for cohort in ("metastatic", "primary"):
        group = frame[
            (frame["cohort"] == cohort) & (frame["instances_geometry_eligible"] >= 10)
        ].sort_values("instances_geometry_eligible")
        selected.extend([int(group.index[len(group) // 2]), int(group.index[-1])])
    samples = [dataset[index] for index in selected]
    return (
        torch.stack([sample["image"] for sample in samples]),
        torch.stack([sample["instances"] for sample in samples]),
        torch.stack([sample["geometry_instances"] for sample in samples]),
        [str(sample["patch_id"]) for sample in samples],
    )


def save_figure(path, images, foreground, centers, output):
    images = images.detach().cpu()
    panels = [
        images,
        foreground.detach().cpu(),
        torch.sigmoid(output["foreground"]).detach().cpu(),
        centers.detach().cpu(),
        torch.sigmoid(output["center"]).detach().cpu(),
    ]
    titles = ["image", "GT foreground", "pred foreground", "eligible GT centres", "pred centres"]
    fig, axes = plt.subplots(len(images), 5, figsize=(15, 3 * len(images)))
    for row in range(len(images)):
        for column, title in enumerate(titles):
            panel = panels[column][row]
            if column == 0:
                axes[row, column].imshow(panel.permute(1, 2, 0))
            else:
                axes[row, column].imshow(panel, cmap="magma")
            axes[row, column].set_title(title)
            axes[row, column].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PUMA overfit smoke test requires CUDA")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    images, instances, geometry, patch_ids = load_batch(args.index)
    images = images.to(device)
    instances = instances.to(device)
    geometry = geometry.to(device)
    foreground = (instances > 0).float()
    centers = torch.stack([center_heatmap(mask) for mask in geometry])
    model = P1MultiHeadUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    positive = (centers > 0.1).sum()
    negative = centers.numel() - positive
    center_weight = torch.clamp(negative / positive.clamp_min(1), 1, 30)
    history = []
    initial_loss = None

    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model(images)
        foreground_value = F.binary_cross_entropy_with_logits(
            output["foreground"], foreground
        ) + dice_loss(output["foreground"], foreground)
        center_value = F.binary_cross_entropy_with_logits(
            output["center"], centers, pos_weight=center_weight
        ) + dice_loss(output["center"], centers)
        area_value, _, _ = area_loss(output["log_area_normalized"], geometry)
        embedding_value = discriminative_embedding_loss(output["embedding"], instances)
        transport_value, transport_accuracy = transport_loss(
            output["log_area_normalized"], geometry
        )
        loss = (
            foreground_value + center_value + 5.0 * area_value
            + 0.1 * embedding_value + 0.25 * transport_value
        )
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
                "foreground": float(foreground_value.detach()),
                "center": float(center_value.detach()),
                "area": float(area_value.detach()),
                "embedding": float(embedding_value.detach()),
                "transport": float(transport_value.detach()),
                "transport_accuracy": transport_accuracy,
            }
            history.append(record)
            print(" ".join(f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}" for key, value in record.items()), flush=True)

    model.eval()
    with torch.no_grad():
        output = model(images)
        _, predicted_areas, true_areas = area_loss(output["log_area_normalized"], geometry)
        _, transport_accuracy = transport_loss(output["log_area_normalized"], geometry)
        area_mape = float(torch.cat([
            torch.abs(predicted - truth) / truth
            for predicted, truth in zip(predicted_areas, true_areas)
        ]).mean())
        center_score = float(torch.stack([
            torch.sigmoid(output["center"][batch_index])[
                tuple(geometry_from_mask(mask)[0].round().long().T)
            ].mean()
            for batch_index, mask in enumerate(geometry)
        ]).mean())
        foreground_iou = binary_iou(output["foreground"], foreground)

    loss_ratio = history[-1]["loss"] / initial_loss
    passed = bool(
        loss_ratio < 0.45
        and foreground_iou > 0.90
        and center_score > 0.70
        and area_mape < 0.30
        and transport_accuracy > 0.90
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure = args.output_dir / "overfit_predictions.png"
    report_path = args.output_dir / "summary.json"
    save_figure(figure, images, foreground, centers, output)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_multitask_overfit_v1",
        "purpose": "four-patch integration smoke test; not a scientific result",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "steps": args.steps,
        "patch_ids": patch_ids,
        "geometry_policy": "center/area/transport use only full-patch and full-ROI eligible instances",
        "loss_ratio": loss_ratio,
        "foreground_iou": foreground_iou,
        "center_probability_at_eligible_gt": center_score,
        "eligible_area_mape": area_mape,
        "transport_hard_accuracy": transport_accuracy,
        "history": history,
        "hidden_challenge_test_read": False,
        "passed": passed,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Figure: {figure}")
    print(f"Report: {report_path}")
    print("PUMA OVERFIT SMOKE PASSED" if passed else "PUMA OVERFIT SMOKE FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
