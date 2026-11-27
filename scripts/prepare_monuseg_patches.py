"""Build a reproducible patch index after the patient-level split.

No image data are copied. The CSV points to raw images and processed instance
labels on the data disk. Validation metrics must still be computed on complete
1000x1000 images; validation patches exist only for loader checks/debugging.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import find_objects


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits",
        type=Path,
        default=storage / "datasets/manifests/monuseg/splits_v1.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=storage / "datasets/manifests/monuseg",
    )
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    return parser.parse_args()


def positions(length: int, patch_size: int, stride: int) -> list[int]:
    if length < patch_size:
        raise ValueError(f"Image side {length} is smaller than patch size {patch_size}")
    values = list(range(0, length - patch_size + 1, stride))
    final = length - patch_size
    if values[-1] != final:
        values.append(final)
    return values


def bounding_boxes(labels: np.ndarray) -> dict[int, tuple[int, int, int, int]]:
    """Return half-open boxes without rescanning the image for every instance."""
    boxes: dict[int, tuple[int, int, int, int]] = {}
    for label, slices in enumerate(find_objects(labels), start=1):
        if slices is None:
            continue
        y_slice, x_slice = slices
        boxes[label] = (x_slice.start, y_slice.start, x_slice.stop, y_slice.stop)
    return boxes


def main() -> int:
    args = parse_args()
    if args.patch_size <= 0 or args.stride <= 0:
        raise ValueError("patch-size and stride must be positive")
    split_df = pd.read_csv(args.splits)
    development = split_df[split_df["role"].isin(["train", "val"])].copy()
    if development.groupby("role").size().to_dict() != {"train": 23, "val": 7}:
        raise ValueError("Unexpected train/val counts in splits_v1.csv")

    rows = []
    for sample in development.itertuples():
        image = tifffile.imread(sample.image_path)
        labels = tifffile.imread(sample.label_path)
        height, width = labels.shape
        if image.shape[:2] != labels.shape:
            raise ValueError(f"Shape mismatch for {sample.id}: {image.shape} vs {labels.shape}")
        boxes = bounding_boxes(labels)
        for y in positions(height, args.patch_size, args.stride):
            for x in positions(width, args.patch_size, args.stride):
                patch = labels[y:y + args.patch_size, x:x + args.patch_size]
                ids = [int(v) for v in np.unique(patch) if v != 0]
                fully_contained = 0
                for instance_id in ids:
                    x0, y0, x1, y1 = boxes[instance_id]
                    fully_contained += int(
                        x0 >= x and y0 >= y
                        and x1 <= x + args.patch_size
                        and y1 <= y + args.patch_size
                    )
                rows.append({
                    "patch_id": f"{sample.role}__{sample.id}__x{x:04d}_y{y:04d}",
                    "role": sample.role,
                    "organ": sample.organ,
                    "patient_id": sample.patient_id,
                    "image_id": sample.id,
                    "image_path": sample.image_path,
                    "label_path": sample.label_path,
                    "x": x,
                    "y": y,
                    "width": args.patch_size,
                    "height": args.patch_size,
                    "foreground_fraction": float(np.count_nonzero(patch) / patch.size),
                    "instances_visible": len(ids),
                    "instances_fully_contained": fully_contained,
                    "instances_truncated": len(ids) - fully_contained,
                })

    patches = pd.DataFrame(rows)
    leaked_roles = patches.groupby("patient_id")["role"].nunique()
    leaked = leaked_roles[leaked_roles > 1].index.tolist()
    counts = patches.groupby("role").size().to_dict()
    foreground_stats = {
        role: {
            "min": float(group["foreground_fraction"].min()),
            "median": float(group["foreground_fraction"].median()),
            "max": float(group["foreground_fraction"].max()),
        }
        for role, group in patches.groupby("role")
    }
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "monuseg_patches_v1",
        "patch_size": args.patch_size,
        "stride": args.stride,
        "physical_image_copies_created": False,
        "patch_counts": counts,
        "source_image_counts": development.groupby("role").size().to_dict(),
        "foreground_fraction": foreground_stats,
        "patient_leakage": leaked,
        "validation_policy": "full-image evaluation; val patches are debug-only",
        "test_or_supplemental_in_index": bool(
            patches["role"].isin(["test", "supplemental_holdout"]).any()
        ),
    }
    summary["passed"] = (
        counts == {"train": 1127, "val": 343}
        and not leaked
        and not summary["test_or_supplemental_in_index"]
        and bool((patches["instances_visible"] > 0).any())
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "patches_v1.csv"
    json_path = args.output_dir / "patches_v1_summary.json"
    patches.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
