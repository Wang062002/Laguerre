"""Smoke-test PUMA patch loading and geometry-target exclusion."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cells_laguerre.data import PUMAPatchDataset  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index", type=Path, default=storage / "datasets/manifests/puma/patches_v1.csv"
    )
    parser.add_argument(
        "--output", type=Path, default=storage / "runs/data_checks/puma_loader_smoke.json"
    )
    return parser.parse_args()


def inspect(index: Path, role: str) -> dict:
    dataset = PUMAPatchDataset(index, role, augment=False)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    geometry_subset = bool(
        torch.all((batch["geometry_instances"] > 0) <= (batch["instances"] > 0))
    )
    return {
        "dataset_size": len(dataset),
        "image_shape": list(batch["image"].shape),
        "instance_shape": list(batch["instances"].shape),
        "geometry_instance_shape": list(batch["geometry_instances"].shape),
        "image_range": [float(batch["image"].min()), float(batch["image"].max())],
        "patch_ids": list(batch["patch_id"]),
        "visible_instances": [int(torch.unique(mask).numel() - 1) for mask in batch["instances"]],
        "geometry_instances": [
            int(torch.unique(mask).numel() - 1) for mask in batch["geometry_instances"]
        ],
        "geometry_is_foreground_subset": geometry_subset,
    }


def main() -> int:
    args = parse_args()
    train = inspect(args.index, "train")
    val = inspect(args.index, "val")
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_loader_smoke_v1",
        "index": str(args.index),
        "train": train,
        "val": val,
        "cuda_available": torch.cuda.is_available(),
        "hidden_challenge_test_read": False,
    }
    report["passed"] = (
        train["dataset_size"] == 2624
        and val["dataset_size"] == 672
        and train["image_shape"] == [4, 3, 256, 256]
        and val["image_shape"] == [4, 3, 256, 256]
        and train["geometry_is_foreground_subset"]
        and val["geometry_is_foreground_subset"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {args.output}")
    print("PUMA LOADER SMOKE PASSED" if report["passed"] else "PUMA LOADER SMOKE FAILED")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
