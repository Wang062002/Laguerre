"""Train the controlled MoNuSeg U-Net foreground/boundary baseline."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cells_laguerre.data import MoNuSegFullImageDataset, MoNuSegPatchDataset  # noqa: E402
from cells_laguerre.evaluation import evaluate_instances, reconstruct_instances  # noqa: E402
from cells_laguerre.models import SmallUNet  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs/baseline_unet_v1.json"
    )
    parser.add_argument(
        "--patch-index",
        type=Path,
        default=storage / "datasets/manifests/monuseg/patches_v1.csv",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=storage / "datasets/manifests/monuseg/splits_v1.csv",
    )
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int, help="Override config for a short pilot run")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(_: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    numerator = 2 * (probability * target).sum(dim=(1, 2)) + 1.0
    denominator = probability.sum(dim=(1, 2)) + target.sum(dim=(1, 2)) + 1.0
    return 1.0 - (numerator / denominator).mean()


def supervised_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    foreground_loss = (
        F.binary_cross_entropy_with_logits(logits[:, 0], targets[:, 0])
        + dice_loss(logits[:, 0], targets[:, 0])
    )
    positive = targets[:, 1].sum()
    negative = targets[:, 1].numel() - positive
    positive_weight = torch.clamp(negative / positive.clamp_min(1), 1, 12)
    boundary_loss = (
        F.binary_cross_entropy_with_logits(
            logits[:, 1], targets[:, 1], pos_weight=positive_weight
        )
        + dice_loss(logits[:, 1], targets[:, 1])
    )
    return foreground_loss + boundary_loss


def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        targets = torch.cat([batch["foreground"], batch["boundary"]], dim=1).to(
            device, non_blocking=True
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
            logits = model(images)
            loss = supervised_loss(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.detach()) * len(images)
        total_samples += len(images)
    return total_loss / max(total_samples, 1)


def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    config: dict[str, object],
) -> tuple[float, dict[str, float], list[dict[str, object]]]:
    model.eval()
    total_loss = 0.0
    per_image = []
    amp_enabled = bool(config["automatic_mixed_precision"])
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            targets = torch.cat([batch["foreground"], batch["boundary"]], dim=1).to(
                device, non_blocking=True
            )
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                logits = model(images)
                loss = supervised_loss(logits, targets)
            total_loss += float(loss)
            probability = torch.sigmoid(logits[0]).float().cpu().numpy()
            prediction = reconstruct_instances(
                probability[0],
                probability[1],
                foreground_threshold=float(config["foreground_threshold"]),
                boundary_threshold=float(config["boundary_threshold"]),
                minimum_size=int(config["minimum_instance_size"]),
            )
            truth = batch["instances"][0].numpy()
            metrics = evaluate_instances(truth, prediction)
            metrics.update({"image_id": batch["image_id"][0], "organ": batch["organ"][0]})
            per_image.append(metrics)
    metric_names = [
        "dice", "aji_plus", "pq", "detection_quality", "segmentation_quality"
    ]
    macro = {
        name: float(np.mean([float(item[name]) for item in per_image]))
        for name in metric_names
    }
    return total_loss / max(len(loader), 1), macro, per_image


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    epoch: int,
    best_aji: float,
    stale_epochs: int,
    config: dict[str, object],
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_aji": best_aji,
            "stale_epochs": stale_epochs,
            "config": config,
        },
        path,
    )


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Formal baseline training requires CUDA")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.epochs is not None:
        if args.epochs <= 0:
            raise ValueError("--epochs must be positive")
        config["epochs"] = args.epochs
    seed_everything(int(config["seed"]))
    device = torch.device("cuda:0")

    if args.run_dir is None:
        storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = storage / "runs/baselines/unet_boundary_v1" / timestamp
    else:
        run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    train_dataset = MoNuSegPatchDataset(args.patch_index, "train", augment=True)
    validation_dataset = MoNuSegFullImageDataset(args.split_manifest, "val")
    generator = torch.Generator().manual_seed(int(config["seed"]))
    workers = int(config["num_workers"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True
    )

    model = SmallUNet(base=int(config["model_base_channels"])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6
    )
    amp_enabled = bool(config["automatic_mixed_precision"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    start_epoch, best_aji, stale_epochs = 1, -1.0, 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_aji = float(checkpoint["best_aji"])
        stale_epochs = int(checkpoint["stale_epochs"])

    history_path = run_dir / "history.jsonl"
    best_path = run_dir / "best.pt"
    latest_path = run_dir / "latest.pt"
    final_epoch = start_epoch - 1
    for epoch in range(start_epoch, int(config["epochs"]) + 1):
        train_loss = train_epoch(
            model, train_loader, optimizer, scaler, device, amp_enabled
        )
        validation_loss, macro, per_image = validate(
            model, validation_loader, device, config
        )
        scheduler.step(macro["aji_plus"])
        improved = macro["aji_plus"] > best_aji
        if improved:
            best_aji = macro["aji_plus"]
            stale_epochs = 0
        else:
            stale_epochs += 1
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_macro": macro,
            "validation_per_image": per_image,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "improved": improved,
        }
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        save_checkpoint(
            latest_path, model, optimizer, scheduler, epoch, best_aji, stale_epochs, config
        )
        if improved:
            save_checkpoint(
                best_path, model, optimizer, scheduler, epoch, best_aji, stale_epochs, config
            )
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} "
            f"val_loss={validation_loss:.4f} dice={macro['dice']:.4f} "
            f"aji+={macro['aji_plus']:.4f} pq={macro['pq']:.4f} "
            f"best_aji+={best_aji:.4f} stale={stale_epochs}",
            flush=True,
        )
        final_epoch = epoch
        if stale_epochs >= int(config["early_stopping_patience"]):
            print("Early stopping triggered.", flush=True)
            break

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": config["protocol"],
        "run_dir": str(run_dir),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "train_images": 23,
        "train_patches": len(train_dataset),
        "validation_full_images": len(validation_dataset),
        "final_epoch": final_epoch,
        "best_validation_macro_aji_plus": best_aji,
        "best_checkpoint": str(best_path),
        "latest_checkpoint": str(latest_path),
        "sealed_test_read": False,
        "supplemental_holdout_read": False,
        "completed": True,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
