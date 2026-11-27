"""Render PUMA segmentation targets and geometry-supervision exclusions."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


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
        "--output-dir", type=Path, default=storage / "datasets/qc/puma"
    )
    return parser.parse_args()


def overlay(image: np.ndarray, labels: np.ndarray) -> np.ndarray:
    result = image.copy()
    palette = plt.get_cmap("tab20")(np.arange(20))[:, :3]
    for label in np.unique(labels):
        if label == 0:
            continue
        mask = labels == label
        result[mask] = 0.45 * result[mask] + 0.55 * palette[int(label) % 20]
    return result


def centers_image(labels: np.ndarray) -> np.ndarray:
    result = np.zeros(labels.shape, dtype=np.float32)
    for label in np.unique(labels):
        if label == 0:
            continue
        yy, xx = np.nonzero(labels == label)
        if len(yy):
            cy, cx = int(round(float(yy.mean()))), int(round(float(xx.mean())))
            y0, y1 = max(0, cy - 2), min(labels.shape[0], cy + 3)
            x0, x1 = max(0, cx - 2), min(labels.shape[1], cx + 3)
            result[y0:y1, x0:x1] = 1.0
    return result


def chosen_indices(frame: pd.DataFrame) -> list[int]:
    chosen: list[int] = []
    for cohort in ("metastatic", "primary"):
        group = frame[frame["cohort"] == cohort].sort_values("instances_visible")
        for fraction in (0.25, 0.50, 0.75):
            chosen.append(int(group.index[min(int(len(group) * fraction), len(group) - 1)]))
    return chosen


def main() -> int:
    args = parse_args()
    dataset = PUMAPatchDataset(args.index, "train", augment=False)
    indices = chosen_indices(dataset.rows)
    fig, axes = plt.subplots(len(indices), 5, figsize=(16, 3.2 * len(indices)))
    rows = []
    for plot_row, index in enumerate(indices):
        sample = dataset[index]
        image = sample["image"].permute(1, 2, 0).numpy()
        instances = sample["instances"].numpy()
        geometry = sample["geometry_instances"].numpy()
        excluded = (instances > 0) & (geometry == 0)
        panels = [
            image,
            overlay(image, instances),
            overlay(image, geometry),
            excluded.astype(np.float32),
            centers_image(geometry),
        ]
        titles = [
            str(sample["patch_id"]),
            f"all visible: {len(np.unique(instances)) - 1}",
            f"geometry eligible: {len(np.unique(geometry)) - 1}",
            "excluded from geometry loss",
            "geometry centre targets",
        ]
        for column, (panel, title) in enumerate(zip(panels, titles)):
            axes[plot_row, column].imshow(
                panel, cmap="magma" if column >= 3 else None, vmin=0, vmax=1
            )
            axes[plot_row, column].set_title(title, fontsize=8)
            axes[plot_row, column].axis("off")
        rows.append({
            "patch_id": str(sample["patch_id"]),
            "cohort": str(sample["cohort"]),
            "visible_instances": int(len(np.unique(instances)) - 1),
            "geometry_instances": int(len(np.unique(geometry)) - 1),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "puma_targets_qc.png"
    report_path = args.output_dir / "puma_targets_qc.json"
    fig.tight_layout()
    fig.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_targets_qc_v1",
        "rows": rows,
        "hidden_challenge_test_read": False,
        "passed": len(rows) == 6 and all(row["geometry_instances"] > 0 for row in rows),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Figure: {figure_path}")
    print(f"Report: {report_path}")
    print("PUMA TARGET QC PASSED" if report["passed"] else "PUMA TARGET QC FAILED")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
