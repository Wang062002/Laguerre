"""One-epoch integration pilot for the locked PUMA 7:1:2 split."""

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from cells_laguerre.data import PUMAPatchDataset  # noqa: E402
from cells_laguerre.models import P1MultiHeadUNet  # noqa: E402
from train_puma_pilot import make_loader, train_epoch, validate  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
PROTOCOL = "puma_formal_pilot_epoch1_split_v2_v1"


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index",
        type=Path,
        default=storage / "datasets/manifests/puma/split_v2_70_10_20/patches_v2.csv",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--center-threshold", type=float, default=0.5)
    parser.add_argument("--nms-radius", type=int, default=3)
    parser.add_argument("--match-radius", type=float, default=4.0)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=storage / "runs/puma/split_v2_70_10_20/pilot_epoch1_seed20261106",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PUMA split-v2 pilot requires CUDA")

    roles = pd.read_csv(args.index, usecols=["role"])["role"]
    indexed_roles = sorted(roles.unique().tolist())
    if indexed_roles != ["train", "val"] or int((roles == "test").sum()) != 0:
        raise ValueError(f"Unsafe patch-index roles: {indexed_roles}")

    checkpoint = args.run_dir / "pilot_model.pt"
    report_path = args.run_dir / "summary.json"
    if checkpoint.exists() or report_path.exists():
        raise FileExistsError(
            f"Pilot output already exists in {args.run_dir}; choose a new --run-dir"
        )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    train_dataset = PUMAPatchDataset(args.index, "train", augment=True)
    val_dataset = PUMAPatchDataset(args.index, "val", augment=False)
    train_source_images = int(train_dataset.rows["image_id"].nunique())
    validation_source_images = int(val_dataset.rows["image_id"].nunique())
    train_loader = make_loader(train_dataset, args, True)
    val_loader = make_loader(val_dataset, args, False)
    model = P1MultiHeadUNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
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
        and training["samples"] == 2304
        and validation["samples"] == 336
        and train_source_images == 144
        and validation_source_images == 21
    )

    args.run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "protocol": PROTOCOL,
            "seed": args.seed,
            "dataset_commit": "1e66208425f8fd45d0a0ade383ef072fd9e02362",
        },
        checkpoint,
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "purpose": "one-epoch split-v2 integration pilot; not a scientific result",
        "dataset_commit": "1e66208425f8fd45d0a0ade383ef072fd9e02362",
        "split_counts": {"train": 144, "val": 21, "test": 41},
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "seed": args.seed,
        "train_source_images": train_source_images,
        "validation_source_images": validation_source_images,
        "train_patches": len(train_dataset),
        "validation_patches": len(val_dataset),
        "training": training,
        "validation": validation,
        "checkpoint": str(checkpoint),
        "test_rows_in_patch_index": 0,
        "test_pixels_or_labels_read": False,
        "completed": True,
        "passed": passed,
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {report_path}")
    print(
        "PUMA SPLIT-V2 ONE-EPOCH PILOT PASSED"
        if passed else "PUMA SPLIT-V2 ONE-EPOCH PILOT FAILED"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
