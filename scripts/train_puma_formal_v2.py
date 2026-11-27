"""Formal PUMA split-v2 training with deterministic early stopping and resume."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from cells_laguerre.data import PUMAPatchDataset  # noqa: E402
from cells_laguerre.models import P1MultiHeadUNet  # noqa: E402
from train_puma_pilot import make_loader, train_epoch, validate  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
PROTOCOL = "puma_multitask_formal_training_split_v2_v1"
DATASET_COMMIT = "1e66208425f8fd45d0a0ade383ef072fd9e02362"


def make_epoch_train_loader(
    dataset: PUMAPatchDataset, args: argparse.Namespace, epoch: int
) -> DataLoader:
    """Give every epoch a reproducible shuffle/augmentation seed, including after resume."""
    generator = torch.Generator().manual_seed(args.seed + epoch)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=False,
        generator=generator,
        drop_last=False,
    )


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index",
        type=Path,
        default=storage / "datasets/manifests/puma/split_v2_70_10_20/patches_v2.csv",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-delta", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--center-threshold", type=float, default=0.5)
    parser.add_argument("--nms-radius", type=int, default=3)
    parser.add_argument("--match-radius", type=float, default=4.0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=storage / "runs/puma/split_v2_70_10_20/formal_v1/seed20261106",
    )
    return parser.parse_args()


def write_progress(
    path: Path,
    args: argparse.Namespace,
    history: list[dict[str, object]],
    best_epoch: int,
    best_loss: float,
    stale_epochs: int,
) -> None:
    progress = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "dataset_commit": DATASET_COMMIT,
        "maximum_epochs": args.epochs,
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "best_validation_total_loss": best_loss,
        "stale_epochs": stale_epochs,
        "history": history,
        "test_pixels_or_labels_read": False,
    }
    path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")


def checkpoint_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    epoch: int,
    args: argparse.Namespace,
    history: list[dict[str, object]],
    best_epoch: int,
    best_loss: float,
    stale_epochs: int,
) -> dict[str, object]:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "protocol": PROTOCOL,
        "dataset_commit": DATASET_COMMIT,
        "index": str(args.index),
        "seed": args.seed,
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_total_loss": best_loss,
        "stale_epochs": stale_epochs,
    }


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Formal PUMA training requires CUDA")
    if args.epochs <= 0 or args.patience <= 0 or args.min_delta < 0:
        raise ValueError("epochs and patience must be positive; min-delta must be nonnegative")

    roles = pd.read_csv(args.index, usecols=["role"])["role"]
    indexed_roles = sorted(roles.unique().tolist())
    test_rows = int((roles == "test").sum())
    if indexed_roles != ["train", "val"] or test_rows != 0:
        raise ValueError(f"Unsafe patch-index roles: {indexed_roles}; test_rows={test_rows}")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    train_dataset = PUMAPatchDataset(args.index, "train", augment=True)
    validation_dataset = PUMAPatchDataset(args.index, "val", augment=False)
    train_source_images = int(train_dataset.rows["image_id"].nunique())
    validation_source_images = int(validation_dataset.rows["image_id"].nunique())
    if (
        len(train_dataset) != 2304
        or len(validation_dataset) != 336
        or train_source_images != 144
        or validation_source_images != 21
    ):
        raise ValueError(
            "Unexpected split-v2 dataset dimensions: "
            f"train={len(train_dataset)}/{train_source_images}, "
            f"val={len(validation_dataset)}/{validation_source_images}"
        )
    validation_loader = make_loader(validation_dataset, args, train=False)
    model = P1MultiHeadUNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5
    )

    args.run_dir.mkdir(parents=True, exist_ok=True)
    latest_path = args.run_dir / "latest.pt"
    best_path = args.run_dir / "best.pt"
    progress_path = args.run_dir / "progress.json"
    if latest_path.exists() and args.resume is None:
        raise FileExistsError(
            f"{latest_path} already exists; use --resume or choose a new --run-dir"
        )

    start_epoch = 1
    history: list[dict[str, object]] = []
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint.get("protocol") != PROTOCOL:
            raise ValueError(f"Incompatible checkpoint protocol: {checkpoint.get('protocol')}")
        if checkpoint.get("dataset_commit") != DATASET_COMMIT:
            raise ValueError("Resume checkpoint dataset commit does not match")
        if int(checkpoint.get("seed", -1)) != args.seed:
            raise ValueError("Resume checkpoint seed does not match --seed")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        history = list(checkpoint["history"])
        best_epoch = int(checkpoint["best_epoch"])
        best_loss = float(checkpoint["best_validation_total_loss"])
        stale_epochs = int(checkpoint["stale_epochs"])
        if start_epoch > args.epochs:
            raise ValueError("Checkpoint has already reached or exceeded --epochs")

    stopped_early = False
    for epoch in range(start_epoch, args.epochs + 1):
        train_loader = make_epoch_train_loader(train_dataset, args, epoch)
        training = train_epoch(
            model, train_loader, optimizer, device, args.log_every
        )
        validation = validate(model, validation_loader, device, args)
        validation_loss = float(validation["total"])
        if not math.isfinite(validation_loss):
            raise FloatingPointError(f"Non-finite validation loss at epoch {epoch}")

        improved = validation_loss < best_loss - args.min_delta
        if improved:
            best_loss = validation_loss
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
        scheduler.step(validation_loss)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        record = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train": training,
            "validation": validation,
            "is_best": improved,
            "stale_epochs": stale_epochs,
        }
        history.append(record)
        state = checkpoint_state(
            model, optimizer, scheduler, epoch, args, history,
            best_epoch, best_loss, stale_epochs,
        )
        torch.save(state, latest_path)
        if improved:
            torch.save(state, best_path)
        write_progress(
            progress_path, args, history, best_epoch, best_loss, stale_epochs
        )
        print(
            f"epoch={epoch:03d} complete train_loss={training['total']:.4f} "
            f"val_loss={validation_loss:.4f} fg_iou={validation['foreground_iou']:.4f} "
            f"center_p={validation['center_precision']:.4f} "
            f"center_r={validation['center_recall']:.4f} "
            f"center_f1={validation['center_f1']:.4f} "
            f"area_mape={validation['matched_area_mape']:.4f} "
            f"lr={learning_rate:.2e} best_epoch={best_epoch} stale={stale_epochs}",
            flush=True,
        )
        if stale_epochs >= args.patience:
            stopped_early = True
            print("Early stopping triggered.", flush=True)
            break

    all_finite = all(
        math.isfinite(float(value))
        for record in history
        for group in (record["train"], record["validation"])
        for value in group.values()
        if value is not None
    )
    final_record = history[-1]
    passed = bool(
        all_finite
        and best_epoch > 0
        and best_path.exists()
        and latest_path.exists()
        and final_record["train"]["samples"] == 2304
        and final_record["validation"]["samples"] == 336
        and train_source_images == 144
        and validation_source_images == 21
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "purpose": "formal PUMA split-v2 train/validation optimization",
        "dataset_commit": DATASET_COMMIT,
        "split_counts": {"train": 144, "val": 21, "test": 41},
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "seed": args.seed,
        "maximum_epochs": args.epochs,
        "final_epoch": final_record["epoch"],
        "patience": args.patience,
        "min_delta": args.min_delta,
        "stopped_early": stopped_early,
        "best_epoch": best_epoch,
        "best_validation_total_loss": best_loss,
        "batch_size": args.batch_size,
        "train_source_images": train_source_images,
        "validation_source_images": validation_source_images,
        "train_patches": len(train_dataset),
        "validation_patches": len(validation_dataset),
        "area_loss_weight": 5.0,
        "checkpoint_selection": "minimum validation multitask loss",
        "center_rule_diagnostic_only": {
            "threshold": args.center_threshold,
            "nms_radius_px": args.nms_radius,
            "match_radius_px": args.match_radius,
            "excluded-instance matches": "ignored rather than counted as false positives",
        },
        "best_epoch_record": next(
            record for record in history if record["epoch"] == best_epoch
        ),
        "final_epoch_record": final_record,
        "history": history,
        "best_checkpoint": str(best_path),
        "latest_checkpoint": str(latest_path),
        "progress": str(progress_path),
        "test_rows_in_patch_index": test_rows,
        "test_pixels_or_labels_read": False,
        "completed": True,
        "passed": passed,
    }
    report_path = args.run_dir / "summary.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {report_path}")
    print(
        "PUMA SPLIT-V2 FORMAL TRAINING PASSED"
        if passed else "PUMA SPLIT-V2 FORMAL TRAINING FAILED"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
