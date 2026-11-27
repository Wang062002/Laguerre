"""One-epoch PUMA pilot with foreground and unbiased geometry targets."""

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
import torch.nn.functional as F
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from cells_laguerre.data import PUMAPatchDataset  # noqa: E402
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
        "--index", type=Path, default=storage / "datasets/manifests/puma/patches_v1.csv"
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--center-threshold", type=float, default=0.5)
    parser.add_argument("--nms-radius", type=int, default=3)
    parser.add_argument("--match-radius", type=float, default=4.0)
    parser.add_argument(
        "--run-dir", type=Path, default=storage / "runs/puma/formal_pilot_epoch1"
    )
    return parser.parse_args()


def make_loader(dataset, args, train: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(args.seed + (0 if train else 1))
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


def build_targets(instances: torch.Tensor, geometry: torch.Tensor):
    foreground = (instances > 0).float()
    centers = torch.stack([center_heatmap(mask) for mask in geometry])
    return foreground, centers


def losses(output, instances, geometry, foreground, centers):
    positive = (centers > 0.1).sum()
    negative = centers.numel() - positive
    center_weight = torch.clamp(negative / positive.clamp_min(1), 1, 30)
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
    total = (
        foreground_value + center_value + 5.0 * area_value
        + 0.1 * embedding_value + 0.25 * transport_value
    )
    return total, {
        "total": float(total.detach()),
        "foreground": float(foreground_value.detach()),
        "center": float(center_value.detach()),
        "area": float(area_value.detach()),
        "embedding": float(embedding_value.detach()),
        "transport": float(transport_value.detach()),
        "transport_accuracy": transport_accuracy,
    }


def train_epoch(model, loader, optimizer, device, log_every):
    model.train()
    sums = {}
    samples = empty_geometry_samples = 0
    started = time.perf_counter()
    for batch_index, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        instances = batch["instances"].to(device, non_blocking=True)
        geometry = batch["geometry_instances"].to(device, non_blocking=True)
        empty_geometry_samples += sum(int(not torch.any(mask)) for mask in geometry)
        foreground, centers = build_targets(instances, geometry)
        optimizer.zero_grad(set_to_none=True)
        output = model(images)
        loss, values = losses(output, instances, geometry, foreground, centers)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at batch {batch_index}")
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
                f"batch={batch_index:04d}/{len(loader):04d} loss={values['total']:.4f} "
                f"fg={values['foreground']:.4f} center={values['center']:.4f} "
                f"area={values['area']:.4f} embed={values['embedding']:.4f} "
                f"ot={values['transport']:.4f} grad={gradient_norm:.4f}",
                flush=True,
            )
    result = {key: value / samples for key, value in sums.items()}
    result.update({
        "samples": samples,
        "empty_geometry_samples": empty_geometry_samples,
        "seconds": time.perf_counter() - started,
    })
    return result


@torch.no_grad()
def validate(model, loader, device, args):
    model.eval()
    sums = {}
    samples = empty_geometry_samples = 0
    intersection = union = 0
    truth_total = raw_prediction_total = evaluated_prediction_total = match_total = 0
    ignored_prediction_total = 0
    localization_errors = []
    area_errors = []
    started = time.perf_counter()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        instances = batch["instances"].to(device, non_blocking=True)
        geometry = batch["geometry_instances"].to(device, non_blocking=True)
        empty_geometry_samples += sum(int(not torch.any(mask)) for mask in geometry)
        foreground, centers = build_targets(instances, geometry)
        output = model(images)
        _, values = losses(output, instances, geometry, foreground, centers)
        count = len(images)
        samples += count
        for key, value in values.items():
            sums[key] = sums.get(key, 0.0) + value * count

        prediction = torch.sigmoid(output["foreground"]) >= 0.5
        truth = foreground >= 0.5
        intersection += int((prediction & truth).sum())
        union += int((prediction | truth).sum())
        center_probability = torch.sigmoid(output["center"])
        for item, mask in enumerate(geometry):
            truth_centers, truth_areas, _ = geometry_from_mask(mask)
            excluded_mask = torch.where(mask > 0, 0, instances[item])
            excluded_centers, _, _ = geometry_from_mask(excluded_mask)
            predicted_centers = extract_peaks(
                center_probability[item], args.center_threshold, args.nms_radius
            )
            matches, distances = match_centers(
                truth_centers, predicted_centers, args.match_radius
            )
            matched_prediction_indices = {prediction for _, prediction in matches}
            unmatched_prediction_indices = [
                index for index in range(len(predicted_centers))
                if index not in matched_prediction_indices
            ]
            unmatched_predictions = predicted_centers[unmatched_prediction_indices]
            excluded_matches, _ = match_centers(
                excluded_centers, unmatched_predictions, args.match_radius
            )
            ignored_predictions = len(excluded_matches)
            truth_total += len(truth_centers)
            raw_prediction_total += len(predicted_centers)
            ignored_prediction_total += ignored_predictions
            evaluated_prediction_total += len(predicted_centers) - ignored_predictions
            match_total += len(matches)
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

    precision = match_total / max(evaluated_prediction_total, 1)
    recall = match_total / max(truth_total, 1)
    result = {key: value / samples for key, value in sums.items()}
    result.update({
        "samples": samples,
        "empty_geometry_samples": empty_geometry_samples,
        "foreground_iou": intersection / max(union, 1),
        "truth_centers": truth_total,
        "raw_predicted_centers": raw_prediction_total,
        "ignored_predictions_matching_excluded_instances": ignored_prediction_total,
        "evaluated_predicted_centers": evaluated_prediction_total,
        "matched_centers": match_total,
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
        raise RuntimeError("PUMA pilot requires CUDA")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    train_dataset = PUMAPatchDataset(args.index, "train", augment=True)
    val_dataset = PUMAPatchDataset(args.index, "val", augment=False)
    train_loader = make_loader(train_dataset, args, True)
    val_loader = make_loader(val_dataset, args, False)
    model = P1MultiHeadUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    training = train_epoch(model, train_loader, optimizer, device, args.log_every)
    validation = validate(model, val_loader, device, args)
    all_finite = all(
        math.isfinite(float(value))
        for group in (training, validation)
        for value in group.values()
        if value is not None
    )
    passed = bool(
        all_finite
        and training["samples"] == 2624
        and validation["samples"] == 672
        and training["empty_geometry_samples"] + validation["empty_geometry_samples"] == 2
    )
    args.run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.run_dir / "pilot_model.pt"
    report_path = args.run_dir / "summary.json"
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "protocol": "puma_formal_pilot_epoch1_v1",
    }, checkpoint)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_formal_pilot_epoch1_v1",
        "purpose": "one-epoch full-data integration pilot; not a scientific result",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "train_source_images": 164,
        "validation_source_images": 42,
        "training": training,
        "validation": validation,
        "checkpoint": str(checkpoint),
        "hidden_challenge_test_read": False,
        "completed": True,
        "passed": passed,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {report_path}")
    print("PUMA ONE-EPOCH PILOT PASSED" if passed else "PUMA ONE-EPOCH PILOT FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
