"""Tune baseline instance reconstruction on validation only and visualize it."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
import tifffile  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cells_laguerre.data import MoNuSegFullImageDataset  # noqa: E402
from cells_laguerre.evaluation import evaluate_instances, reconstruct_instances  # noqa: E402
from cells_laguerre.models import SmallUNet  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    default_run = storage / "runs/baselines/unet_boundary_v1/seed20261021"
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=default_run)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=storage / "datasets/manifests/monuseg/splits_v1.csv",
    )
    return parser.parse_args()


def infer_validation(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    probability_dir: Path,
) -> list[dict[str, object]]:
    probability_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            image_id = str(batch["image_id"][0])
            image = batch["image"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(image)
            probabilities = torch.sigmoid(logits[0]).float().cpu().numpy()
            truth = batch["instances"][0].numpy().astype(np.int32, copy=False)
            image_cpu = batch["image"][0].permute(1, 2, 0).numpy()
            np.savez_compressed(
                probability_dir / f"{image_id}.npz",
                foreground=probabilities[0].astype(np.float16),
                boundary=probabilities[1].astype(np.float16),
            )
            samples.append({
                "image_id": image_id,
                "organ": str(batch["organ"][0]),
                "image": image_cpu,
                "truth": truth,
                "foreground_probability": probabilities[0],
                "boundary_probability": probabilities[1],
            })
            print(f"[inference] {image_id}", flush=True)
    return samples


def evaluate_setting(
    samples: list[dict[str, object]],
    foreground_threshold: float,
    boundary_threshold: float,
    minimum_size: int,
) -> tuple[dict[str, float], list[dict[str, object]], list[np.ndarray]]:
    per_image = []
    predictions = []
    for sample in samples:
        prediction = reconstruct_instances(
            sample["foreground_probability"],
            sample["boundary_probability"],
            foreground_threshold=foreground_threshold,
            boundary_threshold=boundary_threshold,
            minimum_size=minimum_size,
        )
        metrics = evaluate_instances(sample["truth"], prediction)
        metrics.update({"image_id": sample["image_id"], "organ": sample["organ"]})
        per_image.append(metrics)
        predictions.append(prediction)
    names = ["dice", "aji_plus", "pq", "detection_quality", "segmentation_quality"]
    macro = {
        name: float(np.mean([float(item[name]) for item in per_image])) for name in names
    }
    return macro, per_image, predictions


def save_contact_sheet(
    path: Path,
    samples: list[dict[str, object]],
    predictions: list[np.ndarray],
) -> None:
    fig, axes = plt.subplots(len(samples), 4, figsize=(14, 3.5 * len(samples)))
    for row, (sample, prediction) in enumerate(zip(samples, predictions)):
        image = sample["image"]
        truth = sample["truth"]
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"{sample['organ']} / {sample['image_id']}", fontsize=8)
        axes[row, 1].imshow(image)
        axes[row, 1].imshow(np.ma.masked_where(truth == 0, truth), cmap="nipy_spectral", alpha=0.45)
        axes[row, 1].set_title(f"GT instances: {int(truth.max())}")
        axes[row, 2].imshow(image)
        axes[row, 2].imshow(
            np.ma.masked_where(prediction == 0, prediction), cmap="nipy_spectral", alpha=0.45
        )
        axes[row, 2].set_title(f"pred instances: {int(prediction.max())}")
        axes[row, 3].imshow(sample["foreground_probability"], cmap="viridis", vmin=0, vmax=1)
        axes[row, 3].set_title("foreground probability")
        for axis in axes[row]:
            axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Validation inference requires CUDA")
    checkpoint_path = args.checkpoint or args.run_dir / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    device = torch.device("cuda:0")
    model = SmallUNet(base=int(config["model_base_channels"]))
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    dataset = MoNuSegFullImageDataset(args.split_manifest, "val")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
    tuning_dir = args.run_dir / "postprocessing_tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    samples = infer_validation(model, loader, device, tuning_dir / "probabilities")

    foreground_thresholds = [0.4, 0.5, 0.6]
    boundary_thresholds = [0.4, 0.5, 0.6]
    minimum_sizes = [5, 10, 20]
    grid_rows = []
    best = None
    best_per_image = None
    best_predictions = None
    total = len(foreground_thresholds) * len(boundary_thresholds) * len(minimum_sizes)
    candidate = 0
    for foreground_threshold in foreground_thresholds:
        for boundary_threshold in boundary_thresholds:
            for minimum_size in minimum_sizes:
                candidate += 1
                macro, per_image, predictions = evaluate_setting(
                    samples, foreground_threshold, boundary_threshold, minimum_size
                )
                row = {
                    "foreground_threshold": foreground_threshold,
                    "boundary_threshold": boundary_threshold,
                    "minimum_size": minimum_size,
                    **macro,
                }
                grid_rows.append(row)
                print(
                    f"[grid {candidate:02d}/{total}] fg={foreground_threshold:.1f} "
                    f"bd={boundary_threshold:.1f} min={minimum_size:02d} "
                    f"aji+={macro['aji_plus']:.4f} pq={macro['pq']:.4f}",
                    flush=True,
                )
                score = (macro["aji_plus"], macro["pq"])
                if best is None or score > (best["aji_plus"], best["pq"]):
                    best = row
                    best_per_image = per_image
                    best_predictions = predictions

    assert best is not None and best_per_image is not None and best_predictions is not None
    write_csv(tuning_dir / "grid_results.csv", grid_rows)
    write_csv(tuning_dir / "best_per_image.csv", best_per_image)
    prediction_dir = tuning_dir / "best_predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    for sample, prediction in zip(samples, best_predictions):
        tifffile.imwrite(
            prediction_dir / f"{sample['image_id']}.tif",
            prediction.astype(np.uint16),
            compression="zlib",
        )
    save_contact_sheet(tuning_dir / "validation_contact_sheet.png", samples, best_predictions)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "unet_boundary_postprocessing_grid_v1",
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "selection_data": "seven complete validation images",
        "selection_metric": "macro AJI+; macro PQ tie-breaker",
        "grid": {
            "foreground_thresholds": foreground_thresholds,
            "boundary_thresholds": boundary_thresholds,
            "minimum_sizes": minimum_sizes,
            "candidates": total,
        },
        "best": best,
        "sealed_test_read": False,
        "supplemental_holdout_read": False,
        "passed": True,
    }
    (tuning_dir / "best_settings.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Contact sheet: {tuning_dir / 'validation_contact_sheet.png'}")
    print("POSTPROCESSING TUNING PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
