"""Read-only audit for the official PUMA v5 ROI and nuclei archives.

The audit pairs TIFF/TIFF images with QuPath GeoJSON annotations, decodes every
image, validates Polygon and MultiPolygon geometries, and writes compact JSON
and CSV manifests. Raw files are never modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import tifffile


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
EXPECTED_CLASSES = {
    "nuclei_tumor",
    "nuclei_lymphocyte",
    "nuclei_histiocyte",
    "nuclei_stroma",
    "nuclei_epithelium",
    "nuclei_apoptosis",
    "nuclei_endothelium",
    "nuclei_melanophage",
    "nuclei_plasma_cell",
    "nuclei_neutrophil",
}


def image_key(path: Path) -> str:
    return path.stem


def annotation_key(path: Path) -> str:
    suffix = "_nuclei"
    stem = path.stem
    return stem[: -len(suffix)] if stem.endswith(suffix) else stem


def collect_unique(root: Path, suffixes: set[str], key_fn) -> tuple[dict[str, Path], list[str]]:
    result: dict[str, Path] = {}
    duplicates: list[str] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.suffix.lower() not in suffixes:
            continue
        key = key_fn(path)
        if key in result:
            duplicates.append(key)
        result[key] = path
    return result, sorted(set(duplicates))


def cohort_from_key(key: str) -> str:
    if "_primary_" in key:
        return "primary"
    if "_metastatic_" in key:
        return "metastatic"
    return "unknown"


def shoelace_area(ring: list[list[float]]) -> float:
    if len(ring) < 3:
        return 0.0
    return 0.5 * abs(
        sum(
            float(ring[i][0]) * float(ring[(i + 1) % len(ring)][1])
            - float(ring[(i + 1) % len(ring)][0]) * float(ring[i][1])
            for i in range(len(ring))
        )
    )


def geometry_polygons(geometry: dict[str, Any]) -> list[list[list[list[float]]]]:
    geometry_type = geometry.get("type")
    coordinates = geometry.get("coordinates")
    if not isinstance(coordinates, list):
        return []
    if geometry_type == "Polygon":
        return [coordinates]
    if geometry_type == "MultiPolygon":
        return coordinates
    return []


def iter_points(polygons: Iterable[list[list[list[float]]]]) -> Iterable[tuple[float, float]]:
    for polygon in polygons:
        for ring in polygon:
            for point in ring:
                if isinstance(point, list) and len(point) >= 2:
                    try:
                        yield float(point[0]), float(point[1])
                    except (TypeError, ValueError):
                        continue


def inspect_geojson(path: Path, width: int, height: int) -> tuple[dict[str, Any], Counter[str]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    features = document.get("features", [])
    if document.get("type") != "FeatureCollection" or not isinstance(features, list):
        raise ValueError(f"Not a GeoJSON FeatureCollection: {path}")

    classes: Counter[str] = Counter()
    geometry_types: Counter[str] = Counter()
    feature_ids: set[str] = set()
    duplicate_ids = invalid = outside = touching = holes = multipolygon_parts = 0
    total_vertices = 0
    total_polygon_area = 0.0

    for feature in features:
        feature_id = str(feature.get("id", ""))
        if feature_id and feature_id in feature_ids:
            duplicate_ids += 1
        feature_ids.add(feature_id)

        properties = feature.get("properties") or {}
        classification = properties.get("classification") or {}
        class_name = str(classification.get("name", "<missing>"))
        classes[class_name] += 1

        geometry = feature.get("geometry") or {}
        geometry_type = str(geometry.get("type", "<missing>"))
        geometry_types[geometry_type] += 1
        polygons = geometry_polygons(geometry)
        if not polygons:
            invalid += 1
            continue
        if geometry_type == "MultiPolygon":
            multipolygon_parts += len(polygons)

        points = list(iter_points(polygons))
        total_vertices += len(points)
        finite = points and all(math.isfinite(x) and math.isfinite(y) for x, y in points)
        enough_unique = len(set(points)) >= 3
        polygon_area = 0.0
        rings_valid = True
        for polygon in polygons:
            if not polygon:
                rings_valid = False
                continue
            holes += max(0, len(polygon) - 1)
            exterior_area = shoelace_area(polygon[0])
            hole_area = sum(shoelace_area(ring) for ring in polygon[1:])
            polygon_area += max(0.0, exterior_area - hole_area)
            rings_valid &= all(len(ring) >= 4 for ring in polygon)
        total_polygon_area += polygon_area

        if not finite or not enough_unique or not rings_valid or polygon_area <= 0:
            invalid += 1
            continue
        if any(x < 0 or x > width or y < 0 or y > height for x, y in points):
            outside += 1
        if any(x in (0, width) or y in (0, height) for x, y in points):
            touching += 1

    info = {
        "features": len(features),
        "geometry_types": dict(geometry_types),
        "multipolygon_parts": multipolygon_parts,
        "holes": holes,
        "vertices": total_vertices,
        "invalid_features": invalid,
        "duplicate_feature_ids": duplicate_ids,
        "outside_canvas_features": outside,
        "touching_canvas_features": touching,
        "polygon_area_sum": total_polygon_area,
    }
    return info, classes


def inspect_image(path: Path) -> tuple[dict[str, Any], np.ndarray]:
    array = tifffile.imread(path)
    if array.ndim == 2:
        height, width = array.shape
        channels = 1
    elif array.ndim == 3:
        height, width, channels = array.shape
    else:
        height = width = channels = -1
    alpha_opaque = None
    if array.ndim == 3 and array.shape[-1] == 4:
        alpha_opaque = bool(np.all(array[..., 3] == np.iinfo(array.dtype).max))
    return {
        "height": int(height),
        "width": int(width),
        "channels": int(channels),
        "dtype": str(array.dtype),
        "alpha_opaque": alpha_opaque,
        "bytes": path.stat().st_size,
    }, array


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=storage / "datasets/raw/puma")
    parser.add_argument("--output-dir", type=Path, default=storage / "datasets/manifests/puma")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    image_root = args.raw_root / "rois"
    annotation_root = args.raw_root / "nuclei_geojson"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not image_root.is_dir() or not annotation_root.is_dir():
        print("Missing PUMA image or nuclei annotation directory", file=sys.stderr)
        return 2

    images, duplicate_image_keys = collect_unique(image_root, {".tif", ".tiff"}, image_key)
    annotations, duplicate_annotation_keys = collect_unique(
        annotation_root, {".geojson"}, annotation_key
    )
    image_only = sorted(images.keys() - annotations.keys())
    annotation_only = sorted(annotations.keys() - images.keys())
    paired = sorted(images.keys() & annotations.keys())

    rows: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    geometry_counts: Counter[str] = Counter()
    decode_errors: list[dict[str, str]] = []
    for index, key in enumerate(paired, start=1):
        try:
            image_info, _ = inspect_image(images[key])
            geo_info, sample_classes = inspect_geojson(
                annotations[key], image_info["width"], image_info["height"]
            )
        except Exception as exc:  # keep auditing the remaining samples
            decode_errors.append({"id": key, "error": repr(exc)})
            continue
        class_counts.update(sample_classes)
        geometry_counts.update(geo_info["geometry_types"])
        rows.append({
            "id": key,
            "cohort": cohort_from_key(key),
            **image_info,
            "instances": geo_info["features"],
            "polygon_instances": geo_info["geometry_types"].get("Polygon", 0),
            "multipolygon_instances": geo_info["geometry_types"].get("MultiPolygon", 0),
            "multipolygon_parts": geo_info["multipolygon_parts"],
            "holes": geo_info["holes"],
            "vertices": geo_info["vertices"],
            "invalid_features": geo_info["invalid_features"],
            "duplicate_feature_ids": geo_info["duplicate_feature_ids"],
            "outside_canvas_features": geo_info["outside_canvas_features"],
            "touching_canvas_features": geo_info["touching_canvas_features"],
            "polygon_area_sum": geo_info["polygon_area_sum"],
            "image_path": str(images[key]),
            "annotation_path": str(annotations[key]),
        })
        if index % 25 == 0 or index == len(paired):
            print(f"[audit] {index}/{len(paired)} samples", flush=True)

    cohort_counts = Counter(row["cohort"] for row in rows)
    shapes = Counter(
        f'{row["height"]}x{row["width"]}x{row["channels"]}' for row in rows
    )
    dtypes = Counter(row["dtype"] for row in rows)
    unknown_classes = sorted(set(class_counts) - EXPECTED_CLASSES)
    missing_classes = sorted(EXPECTED_CLASSES - set(class_counts))
    alpha_failures = [row["id"] for row in rows if row["alpha_opaque"] is False]

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_raw_audit_v1",
        "raw_root": str(args.raw_root),
        "raw_files_modified": False,
        "image_files": len(images),
        "annotation_files": len(annotations),
        "paired_samples": len(paired),
        "audited_samples": len(rows),
        "cohort_counts": dict(cohort_counts),
        "shapes": dict(shapes),
        "dtypes": dict(dtypes),
        "total_instances": sum(row["instances"] for row in rows),
        "class_counts": dict(class_counts),
        "geometry_counts": dict(geometry_counts),
        "total_invalid_features": sum(row["invalid_features"] for row in rows),
        "total_duplicate_feature_ids": sum(row["duplicate_feature_ids"] for row in rows),
        "total_outside_canvas_features": sum(row["outside_canvas_features"] for row in rows),
        "total_touching_canvas_features": sum(row["touching_canvas_features"] for row in rows),
        "duplicate_image_keys": duplicate_image_keys,
        "duplicate_annotation_keys": duplicate_annotation_keys,
        "image_without_annotation": image_only,
        "annotation_without_image": annotation_only,
        "unknown_classes": unknown_classes,
        "missing_expected_classes": missing_classes,
        "nonopaque_alpha_images": alpha_failures,
        "decode_errors": decode_errors,
    }
    report["passed"] = (
        len(images) == 206
        and len(annotations) == 206
        and len(paired) == 206
        and len(rows) == 206
        and cohort_counts == Counter({"primary": 103, "metastatic": 103})
        and report["total_instances"] == 97429
        and not duplicate_image_keys
        and not duplicate_annotation_keys
        and not image_only
        and not annotation_only
        and not unknown_classes
        and not missing_classes
        and not decode_errors
        and report["total_invalid_features"] == 0
        and report["total_duplicate_feature_ids"] == 0
        and report["total_outside_canvas_features"] == 0
        and not alpha_failures
        and all(row["height"] == 1024 and row["width"] == 1024 for row in rows)
    )

    json_path = args.output_dir / "audit.json"
    csv_path = args.output_dir / "samples.csv"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print("PUMA RAW AUDIT PASSED" if report["passed"] else "PUMA RAW AUDIT FAILED")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
