"""Benchmark the locked split-v2 PUMA inference configurations.

The benchmark uses only the 11 validation ROIs held out from post-processing
calibration.  Image decoding and metric post-processing are intentionally kept
outside the timed region; timings cover normalization, model forward passes,
tiling, and weighted fusion.  The hidden test ROIs are never opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
import torch  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from calibrate_puma_split_v2_inference import (  # noqa: E402
    CHECKPOINT_SHA256,
    DATASET_COMMIT,
    infer_full_roi,
    load_model,
    positions_for,
    save_figure,
)


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
CONFIG_LABELS = {
    "non_overlap": "Non-overlap\nstride 256",
    "calibrated_overlap": "Calibrated overlap\nstride 128",
}


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    manifest = storage / "datasets/manifests/puma"
    run_root = storage / "runs/puma/split_v2_70_10_20"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits",
        type=Path,
        default=manifest / "split_v2_70_10_20/splits_v2.csv",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=run_root / "formal_v1/seed20261106/best.pt",
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=run_root / "inference_calibration_v1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=run_root / "inference_efficiency_v1",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--repetitions", type=int, default=3)
    return parser.parse_args()


def patch_count(height: int, width: int, stride: int) -> int:
    return len(positions_for(height, 256, stride)) * len(
        positions_for(width, 256, stride)
    )


def quality_values(calibration_dir: Path) -> dict[str, dict[str, float]]:
    frame = pd.read_csv(calibration_dir / "heldout_bootstrap_summary.csv")
    overall = frame.query("group == 'overall'").set_index("metric")
    old_names = "epoch_1_mean" in overall.columns
    baseline_col = "epoch_1_mean" if old_names else "non_overlap_mean"
    selected_col = "formal_best_mean" if old_names else "calibrated_overlap_mean"
    return {
        metric: {
            "non_overlap": float(overall.loc[metric, baseline_col]),
            "calibrated_overlap": float(overall.loc[metric, selected_col]),
        }
        for metric in ["foreground_iou", "center_precision", "center_recall", "center_f1"]
    }


def seam_values(calibration_dir: Path) -> dict[str, dict[str, float]]:
    frame = pd.read_csv(calibration_dir / "seam_recall_counts.csv")
    grouped = frame.groupby(["stage", "region"], as_index=False)[
        ["truth_centers", "matched_centers"]
    ].sum()
    grouped["recall"] = grouped["matched_centers"] / grouped["truth_centers"]
    stage_names = {"baseline": "non_overlap", "selected": "calibrated_overlap"}
    return {
        stage_names[stage]: {
            region: float(grouped.loc[
                (grouped.stage == stage) & (grouped.region == region), "recall"
            ].iloc[0])
            for region in ["near_seam", "interior"]
        }
        for stage in stage_names
    }


def aggregate_timings(frame: pd.DataFrame) -> tuple[list[dict[str, float]], pd.DataFrame]:
    per_roi = frame.groupby(["configuration", "image_id"], as_index=False).agg(
        latency_seconds=("latency_seconds", "median"),
        peak_memory_mib=("peak_memory_mib", "max"),
        incremental_peak_memory_mib=("incremental_peak_memory_mib", "max"),
        megapixels_per_second=("megapixels_per_second", "median"),
    )
    rows = []
    for configuration, group in per_roi.groupby("configuration", sort=False):
        rows.append({
            "configuration": configuration,
            "rois": int(len(group)),
            "patches_per_roi": int(
                frame.loc[frame.configuration == configuration, "patches"].iloc[0]
            ),
            "median_latency_seconds": float(group.latency_seconds.median()),
            "mean_latency_seconds": float(group.latency_seconds.mean()),
            "p95_latency_seconds": float(group.latency_seconds.quantile(0.95)),
            "median_megapixels_per_second": float(group.megapixels_per_second.median()),
            "maximum_peak_memory_mib": float(group.peak_memory_mib.max()),
            "maximum_incremental_peak_memory_mib": float(
                group.incremental_peak_memory_mib.max()
            ),
        })
    return rows, per_roi


def plot_tradeoff(
    aggregate: list[dict[str, float]],
    quality: dict[str, dict[str, float]],
    seam: dict[str, dict[str, float]],
    path: Path,
) -> Path:
    lookup = {row["configuration"]: row for row in aggregate}
    configurations = ["non_overlap", "calibrated_overlap"]
    labels = [CONFIG_LABELS[name] for name in configurations]
    colors = ["#7A8793", "#0072B2"]
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))

    latency = [lookup[name]["median_latency_seconds"] for name in configurations]
    bars = axes[0].bar(labels, latency, color=colors)
    axes[0].bar_label(bars, fmt="%.2f s", padding=3)
    axes[0].set_ylabel("Median seconds per 1024x1024 ROI")
    axes[0].set_title("Neural inference latency")
    axes[0].grid(axis="y", alpha=0.25)

    x = np.arange(2)
    width = 0.35
    f1 = [quality["center_f1"][name] for name in configurations]
    seam_recall = [seam[name]["near_seam"] for name in configurations]
    axes[1].bar(x - width / 2, f1, width, label="Center F1", color="#009E73")
    axes[1].bar(
        x + width / 2, seam_recall, width, label="Near-seam recall", color="#E69F00"
    )
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Detection quality")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    memory = [lookup[name]["maximum_peak_memory_mib"] for name in configurations]
    bars = axes[2].bar(labels, memory, color=colors)
    axes[2].bar_label(bars, fmt="%.0f MiB", padding=3)
    axes[2].set_ylabel("Maximum allocated CUDA memory (MiB)")
    axes[2].set_title("Peak GPU memory")
    axes[2].grid(axis="y", alpha=0.25)

    figure.suptitle("PUMA split-v2 inference speed-quality trade-off")
    figure.tight_layout()
    return save_figure(figure, path)


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PUMA inference efficiency benchmark requires CUDA")
    if args.repetitions < 2:
        raise ValueError("Use at least two timing repetitions")
    required = [
        args.splits,
        args.checkpoint,
        args.calibration_dir / "selected_configuration.json",
        args.calibration_dir / "evidence_split.csv",
        args.calibration_dir / "heldout_bootstrap_summary.csv",
        args.calibration_dir / "seam_recall_counts.csv",
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {digest}")

    selected = json.loads(
        (args.calibration_dir / "selected_configuration.json").read_text()
    )
    if int(selected["stride"]) != 128:
        raise ValueError(f"Expected selected stride 128, got {selected['stride']}")

    splits = pd.read_csv(args.splits)
    split_counts = splits.groupby("role").size().to_dict()
    if split_counts != {"test": 41, "train": 144, "val": 21}:
        raise ValueError(f"Unexpected split-v2 counts: {split_counts}")
    evidence = pd.read_csv(args.calibration_dir / "evidence_split.csv")
    evaluation_ids = evidence.query("evidence_role == 'evaluation'")["id"].astype(str)
    evaluation = splits[splits["id"].astype(str).isin(set(evaluation_ids))].copy()
    evaluation = evaluation.set_index("id").loc[evaluation_ids].reset_index()
    if len(evaluation) != 11 or set(evaluation.role) != {"val"}:
        raise ValueError("Efficiency benchmark requires exactly 11 validation ROIs")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    model = load_model(args.checkpoint, device)
    configurations = [("non_overlap", 256), ("calibrated_overlap", 128)]

    first_image = tifffile.imread(evaluation.iloc[0].image_path)[..., :3]
    for _, stride in configurations:
        _ = infer_full_roi(model, first_image, stride, args.batch_size, device)
        torch.cuda.synchronize(device)

    rows: list[dict[str, object]] = []
    for roi_index, sample in enumerate(evaluation.itertuples(), start=1):
        image = tifffile.imread(sample.image_path)[..., :3]
        height, width = image.shape[:2]
        for repetition in range(args.repetitions):
            ordered = configurations if repetition % 2 == 0 else list(reversed(configurations))
            for configuration, stride in ordered:
                torch.cuda.synchronize(device)
                allocated_before = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                start = time.perf_counter()
                output = infer_full_roi(model, image, stride, args.batch_size, device)
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - start
                peak = torch.cuda.max_memory_allocated(device)
                rows.append({
                    "image_id": str(sample.id),
                    "cohort": str(sample.cohort),
                    "configuration": configuration,
                    "stride": stride,
                    "repetition": repetition + 1,
                    "patches": patch_count(height, width, stride),
                    "latency_seconds": elapsed,
                    "megapixels_per_second": (height * width / 1e6) / elapsed,
                    "peak_memory_mib": peak / 2**20,
                    "incremental_peak_memory_mib": max(peak - allocated_before, 0) / 2**20,
                })
                del output
        print(f"[benchmark] {roi_index:02d}/{len(evaluation)} {sample.id}", flush=True)

    timings = pd.DataFrame(rows)
    timings.to_csv(args.output_dir / "per_run_timings.csv", index=False)
    aggregate, per_roi = aggregate_timings(timings)
    per_roi.to_csv(args.output_dir / "per_roi_timings.csv", index=False)
    pd.DataFrame(aggregate).to_csv(args.output_dir / "timing_summary.csv", index=False)
    lookup = {row["configuration"]: row for row in aggregate}
    latency_ratio = (
        lookup["calibrated_overlap"]["median_latency_seconds"]
        / lookup["non_overlap"]["median_latency_seconds"]
    )
    quality = quality_values(args.calibration_dir)
    seam = seam_values(args.calibration_dir)
    figure_path = args.output_dir / "inference_speed_quality_tradeoff.png"
    figure_pdf = plot_tradeoff(aggregate, quality, seam, figure_path)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_split_v2_inference_efficiency_v1",
        "dataset_commit": DATASET_COMMIT,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": digest,
        "evaluation_rois": len(evaluation),
        "timing_repetitions_per_roi": args.repetitions,
        "timing_scope": "normalization, CUDA transfer, model forward, tiling, and weighted fusion; excludes TIFF decoding and metric post-processing",
        "configurations": {
            "non_overlap": {
                "stride": 256,
                "foreground_threshold": 0.5,
                "center_threshold": 0.5,
                "nms_radius": 3,
            },
            "calibrated_overlap": selected,
        },
        "timing_summary": aggregate,
        "calibrated_to_non_overlap_latency_ratio": float(latency_ratio),
        "quality_summary": quality,
        "seam_recall_summary": seam,
        "split_counts": split_counts,
        "test_pixels_or_labels_read": False,
        "artifacts": {
            "per_run_timings": str(args.output_dir / "per_run_timings.csv"),
            "per_roi_timings": str(args.output_dir / "per_roi_timings.csv"),
            "timing_summary": str(args.output_dir / "timing_summary.csv"),
            "figure": str(figure_path),
            "figure_pdf": str(figure_pdf),
        },
        "passed": bool(
            len(evaluation) == 11
            and len(timings) == 11 * 2 * args.repetitions
            and np.isfinite(timings.latency_seconds).all()
            and (timings.latency_seconds > 0).all()
            and digest == CHECKPOINT_SHA256
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print(
        "PUMA SPLIT-V2 INFERENCE EFFICIENCY PASSED"
        if report["passed"]
        else "PUMA SPLIT-V2 INFERENCE EFFICIENCY FAILED"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
