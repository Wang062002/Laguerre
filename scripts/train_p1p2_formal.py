"""Formal multi-epoch P1/P2 training with validation-loss early stopping."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from cells_laguerre.data import MoNuSegPatchDataset  # noqa: E402
from cells_laguerre.models import P1MultiHeadUNet  # noqa: E402
from train_p1p2_pilot import make_loader, train_epoch, validate  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index",
        type=Path,
        default=storage / "datasets/manifests/monuseg/patches_v1.csv",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--center-threshold", type=float, default=0.5)
    parser.add_argument("--nms-radius", type=int, default=3)
    parser.add_argument("--match-radius", type=float, default=4.0)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=storage / "runs/p1p2/formal_v1/seed20261021",
    )
    return parser.parse_args()


def write_progress(
    path: Path,
    args: argparse.Namespace,
    history: list[dict[str, object]],
    best_epoch: int,
    best_loss: float,
    stale: int,
) -> None:
    progress = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "p1p2_formal_training_v1",
        "maximum_epochs": args.epochs,
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "best_validation_total_loss": best_loss,
        "stale_epochs": stale,
        "history": history,
        "sealed_test_read": False,
        "supplemental_holdout_read": False,
    }
    path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Formal P1/P2 training requires CUDA")
    if args.epochs <= 0 or args.patience <= 0:
        raise ValueError("epochs and patience must be positive")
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
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
    )
    args.run_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.run_dir / "progress.json"
    history: list[dict[str, object]] = []
    best_loss = float("inf")
    best_epoch = 0
    stale = 0
    stopped_early = False

    for epoch in range(1, args.epochs + 1):
        training = train_epoch(
            model, train_loader, optimizer, device, epoch, args.log_every
        )
        validation = validate(model, val_loader, device, args)
        validation_loss = float(validation["total"])
        if not math.isfinite(validation_loss):
            raise FloatingPointError(f"Non-finite validation loss at epoch {epoch}")
        scheduler.step(validation_loss)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        improved = validation_loss < best_loss - args.min_delta
        if improved:
            best_loss = validation_loss
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        epoch_record = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train": training,
            "validation": validation,
            "is_best": improved,
            "stale_epochs": stale,
        }
        history.append(epoch_record)
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "protocol": "p1p2_formal_training_v1",
            "seed": args.seed,
            "validation_total_loss": validation_loss,
        }
        torch.save(state, args.run_dir / "latest.pt")
        if improved:
            torch.save(state, args.run_dir / "best.pt")
        write_progress(
            progress_path, args, history, best_epoch, best_loss, stale
        )
        print(
            f"epoch={epoch:03d} complete train_loss={training['total']:.4f} "
            f"val_loss={validation_loss:.4f} fg_iou={validation['foreground_iou']:.4f} "
            f"center_f1={validation['center_f1']:.4f} "
            f"area_mape={validation['matched_area_mape']} "
            f"lr={learning_rate:.2e} best_epoch={best_epoch} stale={stale}",
            flush=True,
        )
        if stale >= args.patience:
            stopped_early = True
            print("Early stopping triggered.", flush=True)
            break

    all_finite = all(
        math.isfinite(float(value))
        for section in history
        for group in (section["train"], section["validation"])
        for value in group.values()
        if value is not None
    )
    passed = bool(
        all_finite
        and best_epoch > 0
        and (args.run_dir / "best.pt").exists()
        and (args.run_dir / "latest.pt").exists()
        and history[-1]["train"]["samples"] == 1127
        and history[-1]["validation"]["samples"] == 343
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "p1p2_formal_training_v1",
        "purpose": "formal train/validation optimization; downstream full-image metrics and threshold tuning remain separate",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "seed": args.seed,
        "maximum_epochs": args.epochs,
        "final_epoch": history[-1]["epoch"],
        "patience": args.patience,
        "stopped_early": stopped_early,
        "best_epoch": best_epoch,
        "best_validation_total_loss": best_loss,
        "batch_size": args.batch_size,
        "train_patches": len(train_dataset),
        "validation_patches": len(val_dataset),
        "area_loss_weight": 5.0,
        "checkpoint_selection": "minimum validation multitask loss",
        "center_rule_diagnostic_only": {
            "threshold": args.center_threshold,
            "nms_radius_px": args.nms_radius,
            "match_radius_px": args.match_radius,
        },
        "history": history,
        "best_checkpoint": str(args.run_dir / "best.pt"),
        "latest_checkpoint": str(args.run_dir / "latest.pt"),
        "sealed_test_read": False,
        "supplemental_holdout_read": False,
        "completed": True,
        "passed": passed,
    }
    report_path = args.run_dir / "summary.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {report_path}")
    print("P1/P2 FORMAL TRAINING PASSED" if passed else "P1/P2 FORMAL TRAINING FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
