"""Convert official PUMA nuclei GeoJSON into integer instance masks.

Raw TIFF/GeoJSON files remain read-only. Polygon holes and MultiPolygon
components are preserved. When annotations overlap, the first feature keeps
the shared pixels and the loss is recorded per instance.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from skimage.draw import polygon

try:  # direct script execution
    from audit_puma import (
        annotation_key,
        collect_unique,
        cohort_from_key,
        geometry_polygons,
        image_key,
        iter_points,
    )
except ModuleNotFoundError:  # package-style import used by tests
    from scripts.audit_puma import (
        annotation_key,
        collect_unique,
        cohort_from_key,
        geometry_polygons,
        image_key,
        iter_points,
    )


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
CLASS_IDS = {
    "nuclei_lymphocyte": 1,
    "nuclei_tumor": 2,
    "nuclei_stroma": 3,
    "nuclei_plasma_cell": 4,
    "nuclei_histiocyte": 5,
    "nuclei_melanophage": 6,
    "nuclei_endothelium": 7,
    "nuclei_epithelium": 8,
    "nuclei_neutrophil": 9,
    "nuclei_apoptosis": 10,
}


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=storage / "datasets/raw/puma")
    parser.add_argument(
        "--processed-root", type=Path, default=storage / "datasets/processed/puma"
    )
    parser.add_argument(
        "--manifest-dir", type=Path, default=storage / "datasets/manifests/puma"
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def draw_ring(ring: list[list[float]], shape: tuple[int, int]) -> np.ndarray:
    points = np.asarray(ring, dtype=np.float64)
    result = np.zeros(shape, dtype=bool)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] < 2:
        return result
    rr, cc = polygon(points[:, 1], points[:, 0], shape=shape)
    result[rr, cc] = True
    return result


def rasterize_geometry(geometry: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
    result = np.zeros(shape, dtype=bool)
    for polygon_rings in geometry_polygons(geometry):
        if not polygon_rings:
            continue
        component = draw_ring(polygon_rings[0], shape)
        for hole in polygon_rings[1:]:
            component[draw_ring(hole, shape)] = False
        result |= component
    return result


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def convert_sample(
    sample_id: str,
    image_path: Path,
    annotation_path: Path,
    label_path: Path,
    overwrite: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    image = tifffile.imread(image_path)
    height, width = image.shape[:2]
    document = json.loads(annotation_path.read_text(encoding="utf-8"))
    features = document["features"]
    labels = np.zeros((height, width), dtype=np.uint16)
    mapping: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    zero_raster = fully_occluded = 0
    overlap_instances = overlap_pixels = border_instances = 0
    next_label = 1

    for order, feature in enumerate(features):
        geometry = feature.get("geometry") or {}
        properties = feature.get("properties") or {}
        classification = properties.get("classification") or {}
        class_name = str(classification.get("name", "<missing>"))
        if class_name not in CLASS_IDS:
            raise ValueError(f"Unknown class {class_name!r} in {annotation_path}")
        candidate = rasterize_geometry(geometry, labels.shape)
        candidate_pixels = int(candidate.sum())
        if candidate_pixels == 0:
            zero_raster += 1
            dropped.append({
                "id": sample_id,
                "cohort": cohort_from_key(sample_id),
                "feature_order": order,
                "feature_id": str(feature.get("id", "")),
                "class_name": class_name,
                "class_id": CLASS_IDS[class_name],
                "geometry_type": geometry.get("type"),
                "candidate_pixels": 0,
                "reason": "zero_pixels_after_rasterization",
            })
            continue

        points = list(iter_points(geometry_polygons(geometry)))
        touches_border = any(
            x <= 0 or x >= width or y <= 0 or y >= height for x, y in points
        )
        occupied = candidate & (labels != 0)
        lost_pixels = int(occupied.sum())
        if lost_pixels:
            overlap_instances += 1
            overlap_pixels += lost_pixels
        kept = candidate & (labels == 0)
        kept_pixels = int(kept.sum())
        if kept_pixels == 0:
            fully_occluded += 1
            dropped.append({
                "id": sample_id,
                "cohort": cohort_from_key(sample_id),
                "feature_order": order,
                "feature_id": str(feature.get("id", "")),
                "class_name": class_name,
                "class_id": CLASS_IDS[class_name],
                "geometry_type": geometry.get("type"),
                "candidate_pixels": candidate_pixels,
                "reason": "fully_occluded_by_earlier_features",
            })
            continue
        labels[kept] = next_label
        yy, xx = np.nonzero(kept)

        if touches_border:
            border_instances += 1
        mapping.append({
            "id": sample_id,
            "cohort": cohort_from_key(sample_id),
            "instance_label": next_label,
            "feature_order": order,
            "feature_id": str(feature.get("id", "")),
            "class_name": class_name,
            "class_id": CLASS_IDS[class_name],
            "geometry_type": geometry.get("type"),
            "components": len(geometry_polygons(geometry)),
            "candidate_pixels": candidate_pixels,
            "overlap_pixels_lost": lost_pixels,
            "visible_pixels": kept_pixels,
            "centroid_y": float(yy.mean()),
            "centroid_x": float(xx.mean()),
            "touches_roi_border": touches_border,
            "area_supervision_eligible": not touches_border and lost_pixels == 0,
        })
        next_label += 1

    label_path.parent.mkdir(parents=True, exist_ok=True)
    if label_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists; use --overwrite: {label_path}")
    temporary = label_path.with_suffix(".tmp.tif")
    tifffile.imwrite(temporary, labels, compression="zlib", metadata=None)
    temporary.replace(label_path)
    unique = np.unique(labels)
    contiguous = bool(np.array_equal(unique, np.arange(next_label, dtype=unique.dtype)))
    row = {
        "id": sample_id,
        "cohort": cohort_from_key(sample_id),
        "height": height,
        "width": width,
        "channels": image.shape[2] if image.ndim == 3 else 1,
        "source_instances": len(features),
        "written_instances": next_label - 1,
        "documented_unrepresentable_instances": len(dropped),
        "zero_raster_instances": zero_raster,
        "fully_occluded_instances": fully_occluded,
        "border_instances": border_instances,
        "overlap_instances": overlap_instances,
        "overlap_pixels_first_instance_wins": overlap_pixels,
        "foreground_pixels": int(np.count_nonzero(labels)),
        "area_supervision_eligible_instances": sum(
            bool(item["area_supervision_eligible"]) for item in mapping
        ),
        "labels_contiguous": contiguous,
        "image_path": str(image_path),
        "annotation_path": str(annotation_path),
        "label_path": str(label_path),
    }
    return row, mapping, dropped


def main() -> int:
    args = parse_args()
    images, image_duplicates = collect_unique(
        args.raw_root / "rois", {".tif", ".tiff"}, image_key
    )
    annotations, annotation_duplicates = collect_unique(
        args.raw_root / "nuclei_geojson", {".geojson"}, annotation_key
    )
    if image_duplicates or annotation_duplicates or images.keys() != annotations.keys():
        raise ValueError("PUMA images and annotations are not uniquely paired")

    sample_rows: list[dict[str, Any]] = []
    mapping_rows: list[dict[str, Any]] = []
    dropped_rows: list[dict[str, Any]] = []
    for index, sample_id in enumerate(sorted(images), start=1):
        output = args.processed_root / "labels" / f"{sample_id}.tif"
        row, mapping, dropped = convert_sample(
            sample_id, images[sample_id], annotations[sample_id], output, args.overwrite
        )
        sample_rows.append(row)
        mapping_rows.extend(mapping)
        dropped_rows.extend(dropped)
        print(
            f"[convert] {index:03d}/206 {sample_id}: "
            f"{row['written_instances']} instances, "
            f"{row['border_instances']} border, "
            f"{row['overlap_pixels_first_instance_wins']} overlap pixels",
            flush=True,
        )

    class_counts = Counter(row["class_name"] for row in mapping_rows)
    source_class_counts = class_counts + Counter(row["class_name"] for row in dropped_rows)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_geojson_to_instances_v1",
        "raw_root": str(args.raw_root),
        "processed_root": str(args.processed_root),
        "raw_files_modified": False,
        "image_copy_policy": "raw RGBA TIFF retained; loaders select the first three RGB channels",
        "multipolygon_policy": "all components of one feature retain one instance ID",
        "hole_policy": "interior rings are removed from the instance",
        "overlap_policy": "GeoJSON feature order; first rasterized instance keeps shared pixels",
        "unrepresentable_instance_policy": "do not overwrite an earlier instance; record zero-raster or fully occluded features in dropped_instances.csv",
        "area_supervision_policy": "exclude ROI-border instances and instances that lose overlap pixels",
        "samples": len(sample_rows),
        "source_instances": sum(row["source_instances"] for row in sample_rows),
        "written_instances": sum(row["written_instances"] for row in sample_rows),
        "documented_unrepresentable_instances": sum(
            row["documented_unrepresentable_instances"] for row in sample_rows
        ),
        "zero_raster_instances": sum(row["zero_raster_instances"] for row in sample_rows),
        "fully_occluded_instances": sum(
            row["fully_occluded_instances"] for row in sample_rows
        ),
        "border_instances": sum(row["border_instances"] for row in sample_rows),
        "overlap_instances": sum(row["overlap_instances"] for row in sample_rows),
        "overlap_pixels": sum(
            row["overlap_pixels_first_instance_wins"] for row in sample_rows
        ),
        "area_supervision_eligible_instances": sum(
            row["area_supervision_eligible_instances"] for row in sample_rows
        ),
        "written_class_counts": dict(class_counts),
        "source_class_counts": dict(source_class_counts),
        "all_labels_contiguous": all(row["labels_contiguous"] for row in sample_rows),
    }
    summary["passed"] = (
        summary["samples"] == 206
        and summary["source_instances"] == 97429
        and summary["written_instances"]
        + summary["documented_unrepresentable_instances"]
        == summary["source_instances"]
        and summary["documented_unrepresentable_instances"] == len(dropped_rows)
        and summary["all_labels_contiguous"]
        and set(source_class_counts) == set(CLASS_IDS)
    )
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.manifest_dir / "conversion_samples.csv", sample_rows)
    write_csv(args.manifest_dir / "instance_mapping.csv", mapping_rows)
    write_csv(args.manifest_dir / "dropped_instances.csv", dropped_rows)
    summary_path = args.manifest_dir / "conversion_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Summary: {summary_path}")
    print("PUMA CONVERSION PASSED" if summary["passed"] else "PUMA CONVERSION FAILED")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
