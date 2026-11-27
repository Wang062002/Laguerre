"""Create deterministic visual QC overlays for converted MoNuSeg masks."""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image, ImageDraw
from skimage.segmentation import find_boundaries


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest-dir", type=Path, default=storage / "datasets/manifests/monuseg"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=storage / "datasets/qc/monuseg"
    )
    parser.add_argument("--top-overlap", type=int, default=8)
    parser.add_argument("--random-per-split", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261020)
    return parser.parse_args()


def to_rgb_uint8(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.shape[-1] > 3:
        array = array[..., :3]
    if array.dtype == np.uint8:
        return array.copy()
    lo, hi = np.percentile(array, (0.5, 99.5))
    if hi <= lo:
        return np.zeros(array.shape, dtype=np.uint8)
    scaled = np.clip((array.astype(np.float32) - lo) / (hi - lo), 0, 1)
    return np.round(scaled * 255).astype(np.uint8)


def make_overlay(image: np.ndarray, labels: np.ndarray, seed: int) -> np.ndarray:
    rgb = to_rgb_uint8(image)
    max_label = int(labels.max())
    rng = np.random.default_rng(seed)
    palette = rng.integers(35, 256, size=(max_label + 1, 3), dtype=np.uint8)
    palette[0] = 0
    colors = palette[labels]
    foreground = labels > 0
    overlay = rgb.astype(np.float32)
    overlay[foreground] = 0.58 * overlay[foreground] + 0.42 * colors[foreground]
    boundaries = find_boundaries(labels, mode="outer")
    overlay[boundaries] = np.array([255, 40, 40], dtype=np.float32)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def select_rows(df: pd.DataFrame, top_overlap: int, random_per_split: int, seed: int):
    work = df.copy()
    work["overlap_ratio"] = (
        work["overlap_pixels_first_instance_wins"]
        / work["foreground_pixels"].clip(lower=1)
    )
    selected: dict[tuple[str, str], tuple[pd.Series, set[str]]] = {}

    def add(row: pd.Series, reason: str) -> None:
        key = (str(row["split"]), str(row["id"]))
        if key not in selected:
            selected[key] = (row, set())
        selected[key][1].add(reason)

    for _, row in work.sort_values("overlap_ratio", ascending=False).head(top_overlap).iterrows():
        add(row, "top_overlap_ratio")
    for _, row in work[work["skipped_empty_regions"] > 0].iterrows():
        add(row, "contains_empty_region")
    for split in ("train", "test"):
        subset = work[work["split"] == split]
        n = min(random_per_split, len(subset))
        for _, row in subset.sample(n=n, random_state=seed).iterrows():
            add(row, f"random_{split}")
    return list(selected.values())


def main() -> int:
    args = parse_args()
    samples_path = args.manifest_dir / "conversion_samples.csv"
    df = pd.read_csv(samples_path)
    chosen = select_rows(df, args.top_overlap, args.random_per_split, args.seed)
    overlays_dir = args.output_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    records = []
    cards = []

    for index, (row, reasons) in enumerate(chosen):
        image = tifffile.imread(row["image_path"])
        labels = tifffile.imread(row["label_path"])
        overlay = make_overlay(image, labels, args.seed + index)
        original = to_rgb_uint8(image)
        combined = np.concatenate([original, overlay], axis=1)
        name = f"{row['split']}__{row['id']}.png"
        output_path = overlays_dir / name
        Image.fromarray(combined).save(output_path)
        ratio = float(row["overlap_pixels_first_instance_wins"] / max(1, row["foreground_pixels"]))
        record = {
            "split": row["split"],
            "id": row["id"],
            "reasons": ";".join(sorted(reasons)),
            "instances": int(row["written_instances"]),
            "overlap_pixels": int(row["overlap_pixels_first_instance_wins"]),
            "overlap_ratio": ratio,
            "skipped_empty_regions": int(row["skipped_empty_regions"]),
            "overlay_path": str(output_path),
        }
        records.append(record)

        card_image = Image.fromarray(combined).resize((600, 300), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (600, 350), "white")
        card.paste(card_image, (0, 0))
        draw = ImageDraw.Draw(card)
        draw.text((8, 306), f"{row['split']} / {row['id']}", fill="black")
        draw.text(
            (8, 325),
            f"instances={int(row['written_instances'])}  overlap={ratio:.3%}  {','.join(sorted(reasons))}",
            fill="black",
        )
        cards.append(card)

    columns = 2
    rows = (len(cards) + columns - 1) // columns
    contact = Image.new("RGB", (columns * 600, rows * 350), (225, 225, 225))
    for index, card in enumerate(cards):
        contact.paste(card, ((index % columns) * 600, (index // columns) * 350))
    contact_path = args.output_dir / "qc_contact_sheet.png"
    contact.save(contact_path)

    csv_path = args.output_dir / "qc_selection.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selected_samples": len(records),
        "selection_rules": {
            "top_overlap_ratio": args.top_overlap,
            "all_samples_with_empty_regions": True,
            "random_per_split": args.random_per_split,
            "random_seed": args.seed,
        },
        "display": "left=original; right=instance colors with red boundaries",
        "contact_sheet": str(contact_path),
        "selection_csv": str(csv_path),
    }
    (args.output_dir / "qc_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
