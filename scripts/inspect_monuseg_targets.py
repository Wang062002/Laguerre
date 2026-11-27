"""Create a visual and numerical QC report for baseline training targets."""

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cells_laguerre.data import (  # noqa: E402
    MoNuSegPatchDataset,
    foreground_and_boundary,
)


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index",
        type=Path,
        default=storage / "datasets/manifests/monuseg/patches_v1.csv",
    )
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--boundary-dilation", type=int, default=1)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=storage / "runs/data_checks",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset = MoNuSegPatchDataset(args.index, "train", augment=False)
    indices = np.linspace(0, len(dataset) - 1, args.samples, dtype=int)
    fig, axes = plt.subplots(args.samples, 4, figsize=(12, 3 * args.samples))
    if args.samples == 1:
        axes = axes[None, :]
    stats = []

    for row_index, dataset_index in enumerate(indices):
        sample = dataset[int(dataset_index)]
        image = sample["image"].permute(1, 2, 0).numpy()
        instances = sample["instances"].numpy()
        foreground, boundary = foreground_and_boundary(
            instances, boundary_dilation=args.boundary_dilation
        )
        subset_ok = bool(np.all(boundary <= foreground))
        stats.append({
            "patch_id": sample["patch_id"],
            "instances": int(instances.max()),
            "foreground_fraction": float(foreground.mean()),
            "boundary_fraction": float(boundary.mean()),
            "boundary_is_foreground_subset": subset_ok,
        })

        colored = np.ma.masked_where(instances == 0, instances)
        axes[row_index, 0].imshow(image)
        axes[row_index, 0].set_title(str(sample["patch_id"]), fontsize=7)
        axes[row_index, 1].imshow(image)
        axes[row_index, 1].imshow(colored, cmap="nipy_spectral", alpha=0.45)
        axes[row_index, 1].set_title(f"instances: {int(instances.max())}")
        axes[row_index, 2].imshow(foreground, cmap="gray", vmin=0, vmax=1)
        axes[row_index, 2].set_title("foreground target")
        axes[row_index, 3].imshow(boundary, cmap="magma", vmin=0, vmax=1)
        axes[row_index, 3].set_title("boundary target")
        for axis in axes[row_index]:
            axis.axis("off")

    passed = all(item["boundary_is_foreground_subset"] for item in stats)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "monuseg_baseline_targets_v1",
        "boundary_definition": "4-neighbour inner instance contour, dilated inside foreground",
        "boundary_dilation": args.boundary_dilation,
        "samples": stats,
        "passed": passed,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_path = args.output_dir / "monuseg_targets_qc.png"
    report_path = args.output_dir / "monuseg_targets_qc.json"
    fig.tight_layout()
    fig.savefig(image_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Image:  {image_path}")
    print(f"Report: {report_path}")
    print("MONUSEG TARGET QC PASSED" if passed else "MONUSEG TARGET QC FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
