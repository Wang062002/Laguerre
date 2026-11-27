"""Read-only audit for the original MoNuSeg TIFF/XML archives.

The script deliberately ignores macOS resource-fork entries (``__MACOSX`` and
``._*``), never modifies raw files, and writes compact JSON/CSV manifests to
the data disk.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tifffile


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_real_file(path: Path) -> bool:
    return "__MACOSX" not in path.parts and not path.name.startswith("._")


def collect(root: Path, suffix: str) -> dict[str, Path]:
    paths = [p for p in root.rglob(f"*{suffix}") if p.is_file() and is_real_file(p)]
    paths.extend(
        p for p in root.rglob(f"*{suffix.upper()}")
        if p.is_file() and is_real_file(p)
    )
    result: dict[str, Path] = {}
    duplicates: list[str] = []
    for path in sorted(set(paths)):
        key = path.stem
        if key in result:
            duplicates.append(key)
        result[key] = path
    if duplicates:
        raise ValueError(f"Duplicate stems found under {root}: {sorted(set(duplicates))}")
    return result


def read_xml(path: Path, height: int, width: int, clip_tolerance: float) -> dict[str, int | float]:
    root = ET.parse(path).getroot()
    regions = root.findall(".//Region")
    valid = invalid = out_of_bounds = vertices_total = 0
    touching_edge = clippable = severe_oob = 0
    max_excursion = 0.0
    for region in regions:
        vertices = region.findall(".//Vertex")
        coords = []
        for vertex in vertices:
            try:
                coords.append((float(vertex.attrib["X"]), float(vertex.attrib["Y"])))
            except (KeyError, TypeError, ValueError):
                continue
        vertices_total += len(coords)
        if len(coords) < 3:
            invalid += 1
            continue
        valid += 1
        strict_oob = any(x < 0 or y < 0 or x >= width or y >= height for x, y in coords)
        excursion = max(
            max(0.0, -x, x - width, -y, y - height)
            for x, y in coords
        )
        max_excursion = max(max_excursion, excursion)
        if strict_oob:
            out_of_bounds += 1
        if strict_oob and excursion == 0:
            touching_edge += 1
        elif 0 < excursion <= clip_tolerance:
            clippable += 1
        elif excursion > clip_tolerance:
            severe_oob += 1
    return {
        "regions": len(regions),
        "valid_polygons": valid,
        "invalid_polygons": invalid,
        "out_of_bounds_polygons": out_of_bounds,
        "touching_canvas_edge_polygons": touching_edge,
        "clippable_polygons": clippable,
        "severe_oob_polygons": severe_oob,
        "max_excursion_px": max_excursion,
        "vertices": vertices_total,
    }


def audit_split(split: str, root: Path, clip_tolerance: float) -> tuple[dict, list[dict]]:
    images = collect(root, ".tif")
    annotations = collect(root, ".xml")
    image_only = sorted(images.keys() - annotations.keys())
    xml_only = sorted(annotations.keys() - images.keys())
    paired = sorted(images.keys() & annotations.keys())
    rows: list[dict] = []

    for stem in paired:
        image_path = images[stem]
        xml_path = annotations[stem]
        with tifffile.TiffFile(image_path) as tif:
            array = tif.asarray()
        if array.ndim == 2:
            height, width = array.shape
            channels = 1
        elif array.ndim == 3:
            height, width = array.shape[:2]
            channels = array.shape[2]
        else:
            height = width = channels = -1
        xml_info = read_xml(xml_path, height, width, clip_tolerance)
        rows.append({
            "split": split,
            "id": stem,
            "height": int(height),
            "width": int(width),
            "channels": int(channels),
            "dtype": str(array.dtype),
            **xml_info,
            "image_bytes": image_path.stat().st_size,
            "xml_bytes": xml_path.stat().st_size,
            "image_sha256": sha256(image_path),
            "xml_sha256": sha256(xml_path),
            "image_path": str(image_path),
            "xml_path": str(xml_path),
        })

    shapes = Counter((r["height"], r["width"], r["channels"]) for r in rows)
    dtypes = Counter(r["dtype"] for r in rows)
    summary = {
        "root": str(root),
        "real_tif_files": len(images),
        "real_xml_files": len(annotations),
        "paired_samples": len(paired),
        "image_without_xml": image_only,
        "xml_without_image": xml_only,
        "total_valid_polygons": sum(r["valid_polygons"] for r in rows),
        "total_invalid_polygons": sum(r["invalid_polygons"] for r in rows),
        "total_out_of_bounds_polygons": sum(r["out_of_bounds_polygons"] for r in rows),
        "total_touching_canvas_edge_polygons": sum(r["touching_canvas_edge_polygons"] for r in rows),
        "total_clippable_polygons": sum(r["clippable_polygons"] for r in rows),
        "total_severe_oob_polygons": sum(r["severe_oob_polygons"] for r in rows),
        "max_excursion_px": max((r["max_excursion_px"] for r in rows), default=0.0),
        "shapes": {"x".join(map(str, key)): value for key, value in shapes.items()},
        "dtypes": dict(dtypes),
    }
    return summary, rows


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=storage / "datasets/raw/monuseg",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=storage / "datasets/manifests/monuseg",
    )
    parser.add_argument(
        "--clip-tolerance",
        type=float,
        default=4.0,
        help="Maximum annotation excursion in pixels that may be clipped during conversion.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    # Create the destination before any potentially slow TIFF decoding. This
    # also lets callers pipe console output to a file in the same directory.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_roots = {"train": args.raw_root / "train", "test": args.raw_root / "test"}
    missing = [str(path) for path in split_roots.values() if not path.is_dir()]
    if missing:
        print(f"Missing split directories: {missing}", file=sys.stderr)
        return 2

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(args.raw_root),
        "raw_files_modified": False,
        "ignored_patterns": ["__MACOSX", "._*"],
        "clip_tolerance_px": args.clip_tolerance,
        "splits": {},
    }
    all_rows: list[dict] = []
    for split, root in split_roots.items():
        summary, rows = audit_split(split, root, args.clip_tolerance)
        report["splits"][split] = summary
        all_rows.extend(rows)

    report["passed"] = all(
        s["paired_samples"] > 0
        and not s["image_without_xml"]
        and not s["xml_without_image"]
        and s["total_severe_oob_polygons"] == 0
        for s in report["splits"].values()
    )
    report["warnings"] = {
        "invalid_polygons_will_be_skipped": sum(
            s["total_invalid_polygons"] for s in report["splits"].values()
        ),
        "boundary_polygons_will_be_clipped": sum(
            s["total_touching_canvas_edge_polygons"] + s["total_clippable_polygons"]
            for s in report["splits"].values()
        ),
    }

    json_path = args.output_dir / "audit.json"
    csv_path = args.output_dir / "samples.csv"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if all_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
