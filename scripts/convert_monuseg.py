"""Convert original MoNuSeg XML polygons into integer instance masks.

Raw TIFF/XML files are read-only. Slight boundary excursions are clipped, XML
regions with fewer than three vertices are skipped, and every exception is
recorded in manifests on the data disk.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tifffile
from skimage.draw import polygon

from audit_monuseg import collect


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=storage / "datasets/raw/monuseg")
    parser.add_argument(
        "--processed-root", type=Path, default=storage / "datasets/processed/monuseg"
    )
    parser.add_argument(
        "--manifest-dir", type=Path, default=storage / "datasets/manifests/monuseg"
    )
    parser.add_argument("--clip-tolerance", type=float, default=4.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def image_shape(path: Path) -> tuple[int, int]:
    with tifffile.TiffFile(path) as tif:
        shape = tif.series[0].shape
    if len(shape) == 2:
        return int(shape[0]), int(shape[1])
    if len(shape) == 3 and shape[-1] in (3, 4):
        return int(shape[0]), int(shape[1])
    raise ValueError(f"Unsupported image shape {shape} for {path}")


def convert_one(
    split: str,
    stem: str,
    image_path: Path,
    xml_path: Path,
    output_path: Path,
    clip_tolerance: float,
) -> tuple[dict, list[dict]]:
    height, width = image_shape(image_path)
    mask = np.zeros((height, width), dtype=np.uint16)
    root = ET.parse(xml_path).getroot()
    regions = root.findall(".//Region")
    skipped_invalid = skipped_empty = clipped_regions = overlap_regions = overlap_pixels = 0
    mapping: list[dict] = []
    next_label = 1
    max_excursion = 0.0

    for order, region in enumerate(regions):
        coords: list[tuple[float, float]] = []
        for vertex in region.findall(".//Vertex"):
            try:
                coords.append((float(vertex.attrib["X"]), float(vertex.attrib["Y"])))
            except (KeyError, TypeError, ValueError):
                continue
        region_id = region.attrib.get("Id", region.attrib.get("ID", str(order)))
        if len(coords) < 3:
            skipped_invalid += 1
            continue

        xy = np.asarray(coords, dtype=np.float64)
        excursion = float(
            max(
                np.maximum(0.0, -xy[:, 0]).max(),
                np.maximum(0.0, xy[:, 0] - width).max(),
                np.maximum(0.0, -xy[:, 1]).max(),
                np.maximum(0.0, xy[:, 1] - height).max(),
            )
        )
        max_excursion = max(max_excursion, excursion)
        touches_raster_boundary = bool(
            np.any(xy[:, 0] < 0)
            or np.any(xy[:, 0] >= width)
            or np.any(xy[:, 1] < 0)
            or np.any(xy[:, 1] >= height)
        )
        if excursion > clip_tolerance:
            raise ValueError(
                f"{split}/{stem} region {region_id} exceeds the canvas by "
                f"{excursion:.3f}px (tolerance={clip_tolerance})"
            )
        if touches_raster_boundary:
            clipped_regions += 1
        x = np.clip(xy[:, 0], 0, width - 1)
        y = np.clip(xy[:, 1], 0, height - 1)
        rr, cc = polygon(y, x, shape=mask.shape)
        if rr.size == 0:
            skipped_empty += 1
            continue

        occupied = mask[rr, cc] != 0
        n_overlap = int(occupied.sum())
        if n_overlap:
            overlap_regions += 1
            overlap_pixels += n_overlap
        keep = ~occupied
        if not np.any(keep):
            skipped_empty += 1
            continue
        mask[rr[keep], cc[keep]] = next_label
        mapping.append(
            {
                "split": split,
                "id": stem,
                "instance_label": next_label,
                "xml_region_id": region_id,
                "xml_order": order,
            }
        )
        next_label += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not args_global.overwrite:
        raise FileExistsError(f"Output exists; use --overwrite: {output_path}")
    temporary = output_path.with_suffix(".tmp.tif")
    tifffile.imwrite(temporary, mask, compression="zlib", metadata=None)
    temporary.replace(output_path)

    unique = np.unique(mask)
    expected = np.arange(next_label, dtype=unique.dtype)
    labels_contiguous = bool(np.array_equal(unique, expected))
    row = {
        "split": split,
        "id": stem,
        "height": height,
        "width": width,
        "xml_regions": len(regions),
        "written_instances": next_label - 1,
        "skipped_invalid_regions": skipped_invalid,
        "skipped_empty_regions": skipped_empty,
        "clipped_regions": clipped_regions,
        "max_excursion_px": max_excursion,
        "overlap_regions": overlap_regions,
        "overlap_pixels_first_instance_wins": overlap_pixels,
        "foreground_pixels": int(np.count_nonzero(mask)),
        "labels_contiguous": labels_contiguous,
        "image_path": str(image_path),
        "xml_path": str(xml_path),
        "label_path": str(output_path),
    }
    return row, mapping


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    global args_global
    args_global = parse_args()
    sample_rows: list[dict] = []
    mapping_rows: list[dict] = []

    for split in ("train", "test"):
        split_root = args_global.raw_root / split
        images = collect(split_root, ".tif")
        annotations = collect(split_root, ".xml")
        if images.keys() != annotations.keys():
            raise ValueError(f"Unpaired TIFF/XML files in {split}")
        for stem in sorted(images):
            output = args_global.processed_root / "labels" / split / f"{stem}.tif"
            row, mappings = convert_one(
                split,
                stem,
                images[stem],
                annotations[stem],
                output,
                args_global.clip_tolerance,
            )
            sample_rows.append(row)
            mapping_rows.extend(mappings)
            print(
                f"[ok] {split}/{stem}: {row['written_instances']} instances, "
                f"{row['clipped_regions']} clipped, {row['skipped_invalid_regions']} invalid"
            )

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(args_global.raw_root),
        "processed_root": str(args_global.processed_root),
        "raw_files_modified": False,
        "clip_policy": {
            "coordinate_range": "[0, width-1] x [0, height-1]",
            "maximum_excursion_px": args_global.clip_tolerance,
        },
        "invalid_polygon_policy": "skip regions with fewer than 3 valid vertices",
        "overlap_policy": "XML order; first rasterized instance keeps overlapping pixels",
        "samples": len(sample_rows),
        "instances": sum(r["written_instances"] for r in sample_rows),
        "skipped_invalid_regions": sum(r["skipped_invalid_regions"] for r in sample_rows),
        "skipped_empty_regions": sum(r["skipped_empty_regions"] for r in sample_rows),
        "clipped_regions": sum(r["clipped_regions"] for r in sample_rows),
        "overlap_regions": sum(r["overlap_regions"] for r in sample_rows),
        "overlap_pixels": sum(r["overlap_pixels_first_instance_wins"] for r in sample_rows),
        "all_labels_contiguous": all(r["labels_contiguous"] for r in sample_rows),
    }
    summary["passed"] = (
        summary["samples"] == 51
        and summary["instances"] > 0
        and summary["all_labels_contiguous"]
    )
    args_global.manifest_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args_global.manifest_dir / "conversion_samples.csv", sample_rows)
    write_csv(args_global.manifest_dir / "instance_mapping.csv", mapping_rows)
    summary_path = args_global.manifest_dir / "conversion_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Summary: {summary_path}")
    return 0 if summary["passed"] else 1


args_global: argparse.Namespace


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
