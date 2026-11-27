"""Read a few MoNuSeg batches and verify the development data contract."""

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

from cells_laguerre.data import MoNuSegPatchDataset  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index",
        type=Path,
        default=storage / "datasets/manifests/monuseg/patches_v1.csv",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=storage / "runs/data_checks",
    )
    return parser.parse_args()


def labels_are_contiguous(mask: torch.Tensor) -> bool:
    values = torch.unique(mask)
    positive = values[values > 0].cpu()
    expected = torch.arange(1, positive.numel() + 1, dtype=positive.dtype)
    return bool(torch.equal(positive, expected))


def inspect_role(role: str, args: argparse.Namespace) -> dict[str, object]:
    dataset = MoNuSegPatchDataset(args.index, role, augment=(role == "train"))
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(role == "train"),
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    checked = 0
    contiguous = True
    example = None
    for batch_index, batch in enumerate(loader):
        images = batch["image"]
        instances = batch["instances"]
        if images.shape[1:] != (3, 256, 256):
            raise ValueError(f"Unexpected image batch shape: {tuple(images.shape)}")
        if instances.shape[1:] != (256, 256):
            raise ValueError(f"Unexpected label batch shape: {tuple(instances.shape)}")
        if images.dtype != torch.float32 or instances.dtype != torch.int64:
            raise TypeError(f"Unexpected dtypes: {images.dtype}, {instances.dtype}")
        if float(images.min()) < 0.0 or float(images.max()) > 1.0:
            raise ValueError("Image normalization is outside [0, 1]")
        contiguous &= all(labels_are_contiguous(mask) for mask in instances)
        if example is None:
            example = {
                "image_shape": list(images.shape),
                "instance_shape": list(instances.shape),
                "image_range": [float(images.min()), float(images.max())],
                "patch_ids": list(batch["patch_id"]),
                "instance_counts": [int(mask.max()) for mask in instances],
            }
        checked += int(images.shape[0])
        if batch_index + 1 >= args.batches:
            break
    return {
        "dataset_size": len(dataset),
        "samples_checked": checked,
        "instance_ids_contiguous": contiguous,
        "example_batch": example,
    }


def main() -> int:
    args = parse_args()
    train = inspect_role("train", args)
    val = inspect_role("val", args)
    passed = (
        train["dataset_size"] == 1127
        and val["dataset_size"] == 343
        and train["instance_ids_contiguous"]
        and val["instance_ids_contiguous"]
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "index": str(args.index),
        "train": train,
        "val": val,
        "cuda_available": torch.cuda.is_available(),
        "sealed_test_read": False,
        "supplemental_holdout_read": False,
        "passed": passed,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "monuseg_loader_smoke.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {output}")
    print("MONUSEG LOADER SMOKE TEST PASSED" if passed else "MONUSEG LOADER SMOKE TEST FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
