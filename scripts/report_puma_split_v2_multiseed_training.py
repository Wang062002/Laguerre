"""Summarize three prespecified PUMA split-v2 training seeds without data access."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
DATASET_COMMIT = "1e66208425f8fd45d0a0ade383ef072fd9e02362"
PROTOCOL = "puma_split_v2_multiseed_training_stability_v1"
SEEDS = (20261106, 20261107, 20261108)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    root = storage / "runs/puma/split_v2_70_10_20"
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-root", type=Path, default=root / "formal_v1")
    parser.add_argument(
        "--output-dir", type=Path, default=root / "multiseed_training_stability_v1"
    )
    return parser.parse_args()


def best_row(seed: int, report: dict, checkpoint_hash: str) -> dict[str, object]:
    record = report["best_epoch_record"]
    validation = record["validation"]
    return {
        "seed": seed,
        "best_epoch": int(report["best_epoch"]),
        "final_epoch": int(report["final_epoch"]),
        "stopped_early": bool(report["stopped_early"]),
        "validation_total_loss": float(report["best_validation_total_loss"]),
        "foreground_iou": float(validation["foreground_iou"]),
        "center_precision": float(validation["center_precision"]),
        "center_recall": float(validation["center_recall"]),
        "center_f1": float(validation["center_f1"]),
        "mean_localization_error_px": float(
            validation["mean_localization_error_px"]
        ),
        "matched_area_mape": float(validation["matched_area_mape"]),
        "transport_accuracy": float(validation["transport_accuracy"]),
        "checkpoint_sha256": checkpoint_hash,
    }


def main() -> int:
    args = parse_args()
    reports: dict[int, dict] = {}
    rows: list[dict[str, object]] = []
    for seed in SEEDS:
        run = args.training_root / f"seed{seed}"
        report_path = run / "summary.json"
        checkpoint = run / "best.pt"
        if not report_path.is_file() or not checkpoint.is_file():
            raise FileNotFoundError(f"Missing completed seed artifacts: {run}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("dataset_commit") != DATASET_COMMIT:
            raise ValueError(f"Dataset commit mismatch for seed {seed}")
        if int(report.get("seed", -1)) != seed:
            raise ValueError(f"Seed metadata mismatch for seed {seed}")
        reports[seed] = report
        rows.append(best_row(seed, report, sha256(checkpoint)))

    per_seed = pd.DataFrame(rows)
    metric_columns = [
        "validation_total_loss",
        "foreground_iou",
        "center_precision",
        "center_recall",
        "center_f1",
        "mean_localization_error_px",
        "matched_area_mape",
        "transport_accuracy",
    ]
    summary_rows = []
    for metric in metric_columns:
        values = per_seed[metric].to_numpy(float)
        summary_rows.append(
            {
                "metric": metric,
                "mean": float(values.mean()),
                "sample_sd": float(values.std(ddof=1)),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
            }
        )
    metric_summary = pd.DataFrame(summary_rows)

    colors = ["#0072B2", "#009E73", "#D55E00"]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for color, seed in zip(colors, SEEDS):
        history = reports[seed]["history"]
        axes[0, 0].plot(
            [row["epoch"] for row in history],
            [row["validation"]["total"] for row in history],
            color=color,
            label=str(seed),
        )
        axes[0, 0].scatter(
            [reports[seed]["best_epoch"]],
            [reports[seed]["best_validation_total_loss"]],
            color=color,
            s=30,
        )
    axes[0, 0].set_title("Validation loss and selected epoch")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Multitask validation loss")
    axes[0, 0].legend(title="Seed", fontsize=8)

    x = np.arange(len(SEEDS))
    axes[0, 1].bar(x - 0.18, per_seed.foreground_iou, 0.36, label="Foreground IoU")
    axes[0, 1].bar(x + 0.18, per_seed.center_f1, 0.36, label="Centre F1")
    axes[0, 1].set_xticks(x, [str(seed) for seed in SEEDS])
    axes[0, 1].set_ylim(0.78, 0.90)
    axes[0, 1].set_title("Best-epoch segmentation and detection")
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].bar(x, per_seed.mean_localization_error_px, color=colors)
    axes[1, 0].set_xticks(x, [str(seed) for seed in SEEDS])
    axes[1, 0].set_ylim(0.95, 1.06)
    axes[1, 0].set_ylabel("Pixels")
    axes[1, 0].set_title("Mean centre-localization error")

    axes[1, 1].bar(x, per_seed.matched_area_mape * 100.0, color=colors)
    axes[1, 1].set_xticks(x, [str(seed) for seed in SEEDS])
    axes[1, 1].set_ylabel("Percent")
    axes[1, 1].set_ylim(10, 15)
    axes[1, 1].set_title("Matched-instance area MAPE")
    for axis in axes.flat:
        axis.grid(axis="y", alpha=0.22)
    figure.suptitle("PUMA split-v2: three-seed training stability")
    figure.tight_layout()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "multiseed_training_stability.png"
    pdf_path = figure_path.with_suffix(".pdf")
    figure.savefig(figure_path, dpi=220, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)
    per_seed.to_csv(args.output_dir / "per_seed_metrics.csv", index=False)
    metric_summary.to_csv(args.output_dir / "metric_summary.csv", index=False)

    summary_index = metric_summary.set_index("metric")
    all_passed = all(
        report.get("completed") is True
        and report.get("passed") is True
        and report.get("test_rows_in_patch_index") == 0
        and report.get("test_pixels_or_labels_read") is False
        for report in reports.values()
    )
    stability_supported = bool(
        summary_index.loc["foreground_iou", "sample_sd"] <= 0.005
        and summary_index.loc["center_f1", "sample_sd"] <= 0.03
        and summary_index.loc["mean_localization_error_px", "sample_sd"] <= 0.05
    )
    distinct_checkpoints = len(set(per_seed.checkpoint_sha256)) == len(SEEDS)
    passed = bool(all_passed and stability_supported and distinct_checkpoints)
    output = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "dataset_commit": DATASET_COMMIT,
        "seeds": list(SEEDS),
        "seed_count": len(SEEDS),
        "reporting_policy": "all prespecified seeds; no retrospective best-seed selection",
        "metric_summary": json.loads(metric_summary.to_json(orient="records")),
        "stability_thresholds": {
            "foreground_iou_sample_sd_max": 0.005,
            "center_f1_sample_sd_max": 0.03,
            "localization_error_sample_sd_max_px": 0.05,
        },
        "stability_supported": stability_supported,
        "distinct_checkpoint_hashes": distinct_checkpoints,
        "test_pixels_or_labels_read": False,
        "artifacts": {
            "per_seed_metrics": str(args.output_dir / "per_seed_metrics.csv"),
            "metric_summary": str(args.output_dir / "metric_summary.csv"),
            "figure": str(figure_path),
            "figure_pdf": str(pdf_path),
        },
        "passed": passed,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(
        "PUMA SPLIT-V2 MULTISEED TRAINING STABILITY PASSED"
        if passed
        else "PUMA SPLIT-V2 MULTISEED TRAINING STABILITY FAILED"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
