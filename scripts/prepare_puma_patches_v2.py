"""Build train/validation patch indices for the locked PUMA 7:1:2 split."""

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
EXPECTED_SPLIT_COUNTS = {"train": 144, "val": 21, "test": 41}


def positions(length: int, patch_size: int, stride: int) -> list[int]:
    if length < patch_size:
        raise ValueError("Image is smaller than the requested patch")
    values = list(range(0, length - patch_size + 1, stride))
    final = length - patch_size
    if values[-1] != final:
        values.append(final)
    return values


def bounding_boxes(labels: np.ndarray) -> dict[int, tuple[int, int, int, int]]:
    boxes: dict[int, tuple[int, int, int, int]] = {}
    for label, slices in enumerate(find_objects(labels), start=1):
        if slices is None:
            continue
        ys, xs = slices
        boxes[label] = (xs.start, ys.start, xs.stop, ys.stop)
    return boxes


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    manifest = storage / "datasets/manifests/puma"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits",
        type=Path,
        default=manifest / "split_v2_70_10_20/splits_v2.csv",
    )
    parser.add_argument(
        "--mapping", type=Path, default=manifest / "instance_mapping.csv"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=manifest / "split_v2_70_10_20"
    )
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=256)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    splits = pd.read_csv(args.splits)
    mapping = pd.read_csv(args.mapping)
    split_counts = splits.groupby("role").size().to_dict()
    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Unexpected PUMA split: {split_counts}")

    # Test rows are audited above but deliberately excluded before any image or
    # label path is opened.
    development = splits.loc[splits["role"].isin(["train", "val"])].copy()
    if development.groupby("role").size().to_dict() != {"train": 144, "val": 21}:
        raise ValueError("Unexpected train/validation counts")

    eligible_by_image: dict[str, set[int]] = {}
    for image_id, group in mapping.groupby("id"):
        eligible = group["area_supervision_eligible"].map(
            lambda value: value is True or str(value).strip().lower() == "true"
        )
        eligible_by_image[image_id] = set(
            group.loc[eligible, "instance_label"].astype(int)
        )

    rows: list[dict] = []
    for sample_index, sample in enumerate(development.itertuples(), start=1):
        labels = tifffile.imread(sample.label_path)
        height, width = labels.shape
        boxes = bounding_boxes(labels)
        globally_eligible = eligible_by_image.get(sample.id, set())
        for y in positions(height, args.patch_size, args.stride):
            for x in positions(width, args.patch_size, args.stride):
                patch = labels[y:y + args.patch_size, x:x + args.patch_size]
                visible = sorted(int(value) for value in np.unique(patch) if value != 0)
                fully_contained = []
                for label in visible:
                    x0, y0, x1, y1 = boxes[label]
                    if (
                        x0 >= x and y0 >= y
                        and x1 <= x + args.patch_size
                        and y1 <= y + args.patch_size
                    ):
                        fully_contained.append(label)
                geometry_labels = sorted(set(fully_contained) & globally_eligible)
                rows.append({
                    "patch_id": f"{sample.role}__{sample.id}__x{x:04d}_y{y:04d}",
                    "role": sample.role,
                    "cohort": sample.cohort,
                    "case_id": sample.case_id,
                    "image_id": sample.id,
                    "image_path": sample.image_path,
                    "label_path": sample.label_path,
                    "x": x,
                    "y": y,
                    "width": args.patch_size,
                    "height": args.patch_size,
                    "foreground_fraction": float(np.count_nonzero(patch) / patch.size),
                    "instances_visible": len(visible),
                    "instances_fully_contained": len(fully_contained),
                    "instances_geometry_eligible": len(geometry_labels),
                    "instances_excluded_from_geometry": len(visible) - len(geometry_labels),
                    "geometry_instance_labels": ";".join(map(str, geometry_labels)),
                })
        if sample_index % 25 == 0 or sample_index == len(development):
            print(f"[patch-index-v2] {sample_index}/{len(development)} development images", flush=True)

    patches = pd.DataFrame(rows)
    patch_counts = patches.groupby("role").size().to_dict()
    source_counts = patches.groupby("role")["image_id"].nunique().to_dict()
    cohort_counts = (
        patches.groupby(["role", "cohort"])["image_id"]
        .nunique().unstack(fill_value=0).to_dict(orient="index")
    )
    leakage = (
        splits.groupby("case_id")["role"]
        .nunique().loc[lambda values: values > 1].index.tolist()
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_patches_v2_70_10_20_v1",
        "patch_size": args.patch_size,
        "stride": args.stride,
        "physical_image_copies_created": False,
        "patch_counts": patch_counts,
        "source_image_counts": source_counts,
        "source_image_cohort_counts": cohort_counts,
        "sealed_test_rois": 41,
        "test_pixels_or_labels_read": False,
        "visible_instance_occurrences": int(patches["instances_visible"].sum()),
        "geometry_eligible_instance_occurrences": int(
            patches["instances_geometry_eligible"].sum()
        ),
        "excluded_geometry_instance_occurrences": int(
            patches["instances_excluded_from_geometry"].sum()
        ),
        "patches_without_geometry_instances": int(
            (patches["instances_geometry_eligible"] == 0).sum()
        ),
        "case_leakage": leakage,
        "geometry_policy": (
            "area/center/transport use only full-patch instances that are also "
            "eligible in the full ROI"
        ),
        "validation_policy": "complete ROI evaluation; validation patches are loader/debug units only",
        "test_policy": "no test patches generated before final frozen evaluation",
    }
    report["passed"] = bool(
        patch_counts == {"train": 2304, "val": 336}
        and source_counts == {"train": 144, "val": 21}
        and not leakage
        and report["geometry_eligible_instance_occurrences"] > 0
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "patches_v2.csv"
    json_path = args.output_dir / "patches_v2_summary.json"
    patches.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    print("PUMA PATCH INDEX V2 PASSED" if report["passed"] else "PUMA PATCH INDEX V2 FAILED")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
