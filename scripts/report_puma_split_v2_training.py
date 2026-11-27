"""Freeze and visualize PUMA split-v2 training evidence without reading data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
EXPECTED_PROTOCOL = "puma_multitask_formal_training_split_v2_v1"
EXPECTED_PILOT_PROTOCOL = "puma_formal_pilot_epoch1_split_v2_v1"
DATASET_COMMIT = "1e66208425f8fd45d0a0ade383ef072fd9e02362"


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    run_dir = storage / "runs/puma/split_v2_70_10_20/formal_v1/seed20261106"
    pilot_dir = storage / "runs/puma/split_v2_70_10_20/pilot_epoch1_seed20261106"
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=run_dir)
    parser.add_argument("--pilot-summary", type=Path, default=pilot_dir / "summary.json")
    parser.add_argument("--output-dir", type=Path, default=run_dir / "training_evidence_v1")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metric(record: dict, name: str) -> float:
    return float(record["validation"][name])


def main() -> int:
    args = parse_args()
    summary_path = args.run_dir / "summary.json"
    best_path = args.run_dir / "best.pt"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    pilot = json.loads(args.pilot_summary.read_text(encoding="utf-8"))

    if summary.get("protocol") != EXPECTED_PROTOCOL:
        raise ValueError(f"Unexpected formal protocol: {summary.get('protocol')}")
    if pilot.get("protocol") != EXPECTED_PILOT_PROTOCOL:
        raise ValueError(f"Unexpected pilot protocol: {pilot.get('protocol')}")
    if summary.get("dataset_commit") != DATASET_COMMIT:
        raise ValueError("Formal summary dataset commit mismatch")
    if pilot.get("dataset_commit") != DATASET_COMMIT:
        raise ValueError("Pilot summary dataset commit mismatch")
    if summary.get("test_pixels_or_labels_read") is not False:
        raise ValueError("Formal summary does not prove sealed-test handling")
    if pilot.get("test_pixels_or_labels_read") is not False:
        raise ValueError("Pilot summary does not prove sealed-test handling")
    if not summary.get("passed") or not pilot.get("passed"):
        raise ValueError("Training or pilot did not pass")
    if not best_path.is_file():
        raise FileNotFoundError(best_path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = summary["history"]
    best_epoch = int(summary["best_epoch"])
    best_record = summary["best_epoch_record"]
    checkpoint_hash = sha256(best_path)

    history_fields = [
        "epoch", "learning_rate", "train_total", "validation_total",
        "foreground_iou", "center_precision", "center_recall", "center_f1",
        "localization_error_px", "matched_area_mape", "transport_accuracy",
        "is_best", "stale_epochs",
    ]
    history_rows = []
    for record in history:
        validation = record["validation"]
        history_rows.append({
            "epoch": int(record["epoch"]),
            "learning_rate": float(record["learning_rate"]),
            "train_total": float(record["train"]["total"]),
            "validation_total": float(validation["total"]),
            "foreground_iou": float(validation["foreground_iou"]),
            "center_precision": float(validation["center_precision"]),
            "center_recall": float(validation["center_recall"]),
            "center_f1": float(validation["center_f1"]),
            "localization_error_px": float(validation["mean_localization_error_px"]),
            "matched_area_mape": float(validation["matched_area_mape"]),
            "transport_accuracy": float(validation["transport_accuracy"]),
            "is_best": bool(record["is_best"]),
            "stale_epochs": int(record["stale_epochs"]),
        })
    with (args.output_dir / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=history_fields)
        writer.writeheader()
        writer.writerows(history_rows)

    epochs = [row["epoch"] for row in history_rows]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4), constrained_layout=True)
    axes = axes.ravel()
    axes[0].plot(epochs, [row["train_total"] for row in history_rows], label="train")
    axes[0].plot(epochs, [row["validation_total"] for row in history_rows], label="validation")
    axes[0].set_title("Multi-task loss")
    axes[0].legend(frameon=False)
    axes[1].plot(epochs, [row["foreground_iou"] for row in history_rows], color="#137C8B")
    axes[1].set_title("Foreground IoU")
    axes[2].plot(epochs, [row["center_precision"] for row in history_rows], label="precision")
    axes[2].plot(epochs, [row["center_recall"] for row in history_rows], label="recall")
    axes[2].plot(epochs, [row["center_f1"] for row in history_rows], label="F1", linewidth=2)
    axes[2].set_title("Centre detection")
    axes[2].legend(frameon=False)
    axes[3].plot(epochs, [row["localization_error_px"] for row in history_rows], color="#D1495B")
    axes[3].set_title("Localization error (px)")
    axes[4].plot(epochs, [100 * row["matched_area_mape"] for row in history_rows], color="#8C6BB1")
    axes[4].set_title("Matched area MAPE (%)")
    axes[5].plot(epochs, [row["learning_rate"] for row in history_rows], color="#444444")
    axes[5].set_yscale("log")
    axes[5].set_title("Learning rate")
    for axis in axes:
        axis.axvline(best_epoch, color="#E07A1F", linestyle="--", linewidth=1.2)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.2)
    fig.suptitle(
        f"PUMA split-v2 training | seed 20261106 | best epoch {best_epoch}",
        fontsize=15,
    )
    fig.savefig(args.output_dir / "training_curves.png", dpi=220)
    fig.savefig(args.output_dir / "training_curves.pdf")
    plt.close(fig)

    pilot_validation = pilot["validation"]
    comparison_metrics = [
        ("Foreground IoU", float(pilot_validation["foreground_iou"]), metric(best_record, "foreground_iou")),
        ("Centre F1", float(pilot_validation["center_f1"]), metric(best_record, "center_f1")),
        ("Localization\nerror (px)", float(pilot_validation["mean_localization_error_px"]), metric(best_record, "mean_localization_error_px")),
        ("Area MAPE", float(pilot_validation["matched_area_mape"]), metric(best_record, "matched_area_mape")),
    ]
    with (args.output_dir / "pilot_vs_best.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "epoch_1", f"epoch_{best_epoch}", "difference"])
        for name, first, best in comparison_metrics:
            writer.writerow([name.replace("\n", " "), first, best, best - first])

    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.2), constrained_layout=True)
    for axis, (name, first, best) in zip(axes, comparison_metrics):
        axis.bar(["Epoch 1", f"Epoch {best_epoch}"], [first, best], color=["#B8C4CE", "#137C8B"])
        axis.set_title(name)
        axis.grid(axis="y", alpha=0.2)
        axis.tick_params(axis="x", rotation=18)
    fig.suptitle("PUMA split-v2: integration pilot versus selected checkpoint", fontsize=14)
    fig.savefig(args.output_dir / "pilot_vs_best.png", dpi=220)
    fig.savefig(args.output_dir / "pilot_vs_best.pdf")
    plt.close(fig)

    lock = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_split_v2_checkpoint_lock_v1",
        "dataset_commit": DATASET_COMMIT,
        "training_protocol": EXPECTED_PROTOCOL,
        "seed": int(summary["seed"]),
        "selected_epoch": best_epoch,
        "selection_metric": "minimum validation multi-task loss",
        "best_validation_total_loss": float(summary["best_validation_total_loss"]),
        "checkpoint": str(best_path),
        "checkpoint_sha256": checkpoint_hash,
        "test_pixels_or_labels_read": False,
        "locked_for_validation_inference_development": True,
    }
    (args.output_dir / "checkpoint_lock.json").write_text(
        json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_split_v2_training_evidence_v1",
        "dataset_commit": DATASET_COMMIT,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "checkpoint_sha256": checkpoint_hash,
        "pilot_vs_best": {
            name.replace("\n", " "): {"epoch_1": first, "best": best}
            for name, first, best in comparison_metrics
        },
        "test_pixels_or_labels_read": False,
        "artifacts": {
            "lock": str(args.output_dir / "checkpoint_lock.json"),
            "history": str(args.output_dir / "training_history.csv"),
            "curves_png": str(args.output_dir / "training_curves.png"),
            "curves_pdf": str(args.output_dir / "training_curves.pdf"),
            "comparison_csv": str(args.output_dir / "pilot_vs_best.csv"),
            "comparison_png": str(args.output_dir / "pilot_vs_best.png"),
            "comparison_pdf": str(args.output_dir / "pilot_vs_best.pdf"),
        },
        "passed": checkpoint_hash == "615bd223ce50683fbd47df2be89416ecb6cc336660a0687b074622010f128b47",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(
        "PUMA SPLIT-V2 TRAINING EVIDENCE PASSED"
        if report["passed"] else "PUMA SPLIT-V2 TRAINING EVIDENCE FAILED"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
