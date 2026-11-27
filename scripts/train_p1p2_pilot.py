"""One-epoch full-data pilot for the joint P1/P2 training path."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from cells_laguerre.data import MoNuSegPatchDataset  # noqa: E402
from cells_laguerre.models import P1MultiHeadUNet  # noqa: E402
from overfit_p1_multitask import (  # noqa: E402
    area_loss,
    center_heatmap,
    dice_loss,
    discriminative_embedding_loss,
    geometry_from_mask,
    transport_loss,
)
from run_p2_predicted_centers_smoke import extract_peaks, match_centers  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index",
        type=Path,
        default=storage / "datasets/manifests/monuseg/patches_v1.csv",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--center-threshold", type=float, default=0.5)
    parser.add_argument("--nms-radius", type=int, default=3)
    parser.add_argument("--match-radius", type=float, default=4.0)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=storage / "runs/p1p2/formal_pilot_epoch1",
    )
    return parser.parse_args()


def make_loader(dataset: MoNuSegPatchDataset, args: argparse.Namespace, train: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(args.seed + (0 if train else 1))
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=train,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        generator=generator,
        drop_last=False,
    )


def targets(instances: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    foreground = (instances > 0).float()
    centers = torch.stack([center_heatmap(mask) for mask in instances])
    return foreground, centers


def multitask_losses(
    output: dict[str, torch.Tensor],
    instances: torch.Tensor,
    foreground: torch.Tensor,
    centers: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    positive = (centers > 0.1).sum()
    negative = centers.numel() - positive
    center_weight = torch.clamp(negative / positive.clamp_min(1), 1, 30)
    foreground_value = (
        torch.nn.functional.binary_cross_entropy_with_logits(
            output["foreground"], foreground
        )
        + dice_loss(output["foreground"], foreground)
    )
    center_value = (
        torch.nn.functional.binary_cross_entropy_with_logits(
            output["center"], centers, pos_weight=center_weight
        )
        + dice_loss(output["center"], centers)
    )
    area_value, _, _ = area_loss(output["log_area_normalized"], instances)
    embedding_value = discriminative_embedding_loss(output["embedding"], instances)
    transport_value, transport_accuracy = transport_loss(
        output["log_area_normalized"], instances
    )
    total = (
        foreground_value
        + center_value
        + 5.0 * area_value
        + 0.1 * embedding_value
        + 0.25 * transport_value
    )
    values = {
        "total": float(total.detach()),
        "foreground": float(foreground_value.detach()),
        "center": float(center_value.detach()),
        "area": float(area_value.detach()),
        "embedding": float(embedding_value.detach()),
        "transport": float(transport_value.detach()),
        "transport_accuracy": transport_accuracy,
    }
    return total, values


def train_epoch(
    model: P1MultiHeadUNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    log_every: int,
) -> dict[str, float]:
    model.train()
    sums: dict[str, float] = {}
    samples = 0
    started = time.perf_counter()
    for batch_index, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        instances = batch["instances"].to(device, non_blocking=True)
        foreground, centers = targets(instances)
        optimizer.zero_grad(set_to_none=True)
        output = model(images)
        loss, values = multitask_losses(output, instances, foreground, centers)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at batch {batch_index}")
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0))
        if not math.isfinite(gradient_norm):
            raise FloatingPointError(f"Non-finite gradient at batch {batch_index}")
        optimizer.step()
        count = len(images)
        samples += count
        for key, value in values.items():
            sums[key] = sums.get(key, 0.0) + value * count
        sums["gradient_norm"] = sums.get("gradient_norm", 0.0) + gradient_norm * count
        if batch_index == 1 or batch_index % log_every == 0 or batch_index == len(loader):
            print(
                f"epoch={epoch:03d} batch={batch_index:04d}/{len(loader):04d} "
                f"loss={values['total']:.4f} fg={values['foreground']:.4f} "
                f"center={values['center']:.4f} area={values['area']:.4f} "
                f"embed={values['embedding']:.4f} ot={values['transport']:.4f} "
                f"ot_acc={values['transport_accuracy']:.4f} grad={gradient_norm:.4f}",
                flush=True,
            )
    result = {key: value / samples for key, value in sums.items()}
    result["samples"] = samples
    result["seconds"] = time.perf_counter() - started
    return result


@torch.no_grad()
def validate(
    model: P1MultiHeadUNet,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, float | int]:
    model.eval()
    loss_sums: dict[str, float] = {}
    samples = 0
    foreground_intersection = 0
    foreground_union = 0
    total_truth = total_prediction = total_matches = 0
    localization_errors: list[float] = []
    area_errors: list[torch.Tensor] = []
    started = time.perf_counter()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        instances = batch["instances"].to(device, non_blocking=True)
        foreground, centers = targets(instances)
        output = model(images)
        _, values = multitask_losses(output, instances, foreground, centers)
        count = len(images)
        samples += count
        for key, value in values.items():
            loss_sums[key] = loss_sums.get(key, 0.0) + value * count

        foreground_prediction = torch.sigmoid(output["foreground"]) >= 0.5
        foreground_truth = foreground >= 0.5
        foreground_intersection += int((foreground_prediction & foreground_truth).sum())
        foreground_union += int((foreground_prediction | foreground_truth).sum())
        center_probability = torch.sigmoid(output["center"])
        for item, mask in enumerate(instances):
            truth_centers, truth_areas, _ = geometry_from_mask(mask)
            predicted_centers = extract_peaks(
                center_probability[item], args.center_threshold, args.nms_radius
            )
            matches, distances = match_centers(
                truth_centers, predicted_centers, args.match_radius
            )
            total_truth += len(truth_centers)
            total_prediction += len(predicted_centers)
            total_matches += len(matches)
            localization_errors.extend(distances.tolist())
            if matches:
                truth_indices = torch.tensor(
                    [truth_index for truth_index, _ in matches], device=device
                )
                predicted_indices = predicted_centers[
                    torch.tensor([predicted_index for _, predicted_index in matches], device=device)
                ].round().long()
                normalized = output["log_area_normalized"][
                    item, predicted_indices[:, 0], predicted_indices[:, 1]
                ]
                predicted_areas = torch.exp(normalized * 2.0 + 6.0)
                area_errors.append(
                    torch.abs(predicted_areas - truth_areas[truth_indices])
                    / truth_areas[truth_indices]
                )

    precision = total_matches / max(total_prediction, 1)
    recall = total_matches / max(total_truth, 1)
    result: dict[str, float | int] = {
        key: value / samples for key, value in loss_sums.items()
    }
    result.update({
        "samples": samples,
        "foreground_iou": foreground_intersection / max(foreground_union, 1),
        "truth_centers": total_truth,
        "predicted_centers": total_prediction,
        "matched_centers": total_matches,
        "center_precision": precision,
        "center_recall": recall,
        "center_f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "mean_localization_error_px": float(np.mean(localization_errors)) if localization_errors else None,
        "matched_area_mape": float(torch.cat(area_errors).mean()) if area_errors else None,
        "seconds": time.perf_counter() - started,
    })
    return result


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Formal P1/P2 pilot requires CUDA")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    train_dataset = MoNuSegPatchDataset(args.index, "train", augment=True)
    val_dataset = MoNuSegPatchDataset(args.index, "val", augment=False)
    train_loader = make_loader(train_dataset, args, train=True)
    val_loader = make_loader(val_dataset, args, train=False)
    model = P1MultiHeadUNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    args.run_dir.mkdir(parents=True, exist_ok=True)
    history = []
    completed = False
    for epoch in range(1, args.epochs + 1):
        training = train_epoch(
            model, train_loader, optimizer, device, epoch, args.log_every
        )
        validation = validate(model, val_loader, device, args)
        history.append({"epoch": epoch, "train": training, "validation": validation})
        print(
            f"epoch={epoch:03d} complete train_loss={training['total']:.4f} "
            f"val_loss={validation['total']:.4f} val_fg_iou={validation['foreground_iou']:.4f} "
            f"center_p={validation['center_precision']:.4f} "
            f"center_r={validation['center_recall']:.4f} "
            f"area_mape={validation['matched_area_mape']}",
            flush=True,
        )
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "protocol": "p1p2_formal_pilot_v1",
            "seed": args.seed,
        }
        torch.save(state, args.run_dir / "latest.pt")
        torch.save(state, args.run_dir / "best.pt")
    completed = True
    final_validation = history[-1]["validation"]
    all_finite = all(
        math.isfinite(float(value))
        for section in history
        for group in (section["train"], section["validation"])
        for value in group.values()
        if value is not None
    )
    passed = bool(
        completed
        and all_finite
        and history[-1]["train"]["samples"] == 1127
        and final_validation["samples"] == 343
        and (args.run_dir / "latest.pt").exists()
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "p1p2_formal_pilot_v1",
        "purpose": "one-epoch full-train/validation integration pilot; not a final scientific result",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_patches": len(train_dataset),
        "validation_patches": len(val_dataset),
        "center_rule": {
            "threshold": args.center_threshold,
            "nms_radius_px": args.nms_radius,
            "match_radius_px": args.match_radius,
            "status": "fixed smoke-test rule; not validation-tuned",
        },
        "history": history,
        "latest_checkpoint": str(args.run_dir / "latest.pt"),
        "sealed_test_read": False,
        "supplemental_holdout_read": False,
        "completed": completed,
        "passed": passed,
    }
    report_path = args.run_dir / "summary.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {report_path}")
    print("P1/P2 FORMAL PILOT PASSED" if passed else "P1/P2 FORMAL PILOT FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
