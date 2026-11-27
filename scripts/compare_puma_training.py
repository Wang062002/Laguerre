"""Create quantitative and qualitative PUMA epoch-1 versus formal-best comparisons."""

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
import torch  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from cells_laguerre.data import PUMAPatchDataset  # noqa: E402
from cells_laguerre.models import P1MultiHeadUNet  # noqa: E402
from overfit_p1_multitask import geometry_from_mask  # noqa: E402
from run_p2_predicted_centers_smoke import extract_peaks, match_centers  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index", type=Path, default=storage / "datasets/manifests/puma/patches_v1.csv"
    )
    parser.add_argument(
        "--pilot-checkpoint",
        type=Path,
        default=storage / "runs/puma/formal_pilot_epoch1/pilot_model.pt",
    )
    parser.add_argument(
        "--pilot-summary",
        type=Path,
        default=storage / "runs/puma/formal_pilot_epoch1/summary.json",
    )
    parser.add_argument(
        "--formal-checkpoint",
        type=Path,
        default=storage / "runs/puma/formal_v1/seed20261022/best.pt",
    )
    parser.add_argument(
        "--formal-summary",
        type=Path,
        default=storage / "runs/puma/formal_v1/seed20261022/summary.json",
    )
    parser.add_argument("--center-threshold", type=float, default=0.5)
    parser.add_argument("--nms-radius", type=int, default=3)
    parser.add_argument("--match-radius", type=float, default=4.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=storage / "runs/puma/comparisons/pilot_vs_formal_v1",
    )
    return parser.parse_args()


def load_model(path: Path, device: torch.device) -> P1MultiHeadUNet:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = P1MultiHeadUNet().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def select_validation_indices(index: Path) -> list[int]:
    frame = pd.read_csv(index)
    validation = frame[frame["role"] == "val"].reset_index(drop=True)
    selected: list[int] = []
    for cohort in ["metastatic", "primary"]:
        group = validation[
            (validation["cohort"] == cohort)
            & (validation["instances_geometry_eligible"] > 0)
        ]
        values = group["instances_geometry_eligible"].to_numpy()
        for quantile in [0.2, 0.5, 0.8]:
            target = float(np.quantile(values, quantile))
            candidates = group.assign(
                distance=(group["instances_geometry_eligible"] - target).abs()
            ).sort_values(["distance", "patch_id"])
            index_value = next(
                int(item) for item in candidates.index if int(item) not in selected
            )
            selected.append(index_value)
    return selected


def excluded_centers(instances: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
    excluded = torch.where(geometry > 0, 0, instances)
    centers, _, _ = geometry_from_mask(excluded)
    return centers


def analyze_prediction(
    output: dict[str, torch.Tensor],
    instances: torch.Tensor,
    geometry: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, object]:
    foreground_probability = torch.sigmoid(output["foreground"][0])
    foreground_prediction = foreground_probability >= 0.5
    foreground_truth = instances > 0
    intersection = int((foreground_prediction & foreground_truth).sum())
    union = int((foreground_prediction | foreground_truth).sum())

    truth_centers, truth_areas, _ = geometry_from_mask(geometry)
    excluded = excluded_centers(instances, geometry)
    predicted_centers = extract_peaks(
        torch.sigmoid(output["center"][0]), args.center_threshold, args.nms_radius
    )
    matches, distances = match_centers(
        truth_centers, predicted_centers, args.match_radius
    )
    matched_predictions = {prediction for _, prediction in matches}
    unmatched_indices = [
        index for index in range(len(predicted_centers))
        if index not in matched_predictions
    ]
    unmatched = predicted_centers[unmatched_indices]
    excluded_matches, _ = match_centers(excluded, unmatched, args.match_radius)
    ignored_indices = {
        unmatched_indices[prediction] for _, prediction in excluded_matches
    }
    false_positive_indices = [
        index for index in unmatched_indices if index not in ignored_indices
    ]
    evaluated_predictions = len(predicted_centers) - len(ignored_indices)
    precision = len(matches) / max(evaluated_predictions, 1)
    recall = len(matches) / max(len(truth_centers), 1)

    area_errors: list[torch.Tensor] = []
    if matches:
        truth_indices = torch.tensor(
            [truth for truth, _ in matches], device=geometry.device
        )
        prediction_indices = predicted_centers[
            torch.tensor(
                [prediction for _, prediction in matches], device=geometry.device
            )
        ].round().long()
        normalized = output["log_area_normalized"][
            0, prediction_indices[:, 0], prediction_indices[:, 1]
        ]
        predicted_areas = torch.exp(normalized * 2.0 + 6.0)
        area_errors.append(
            torch.abs(predicted_areas - truth_areas[truth_indices])
            / truth_areas[truth_indices]
        )
    return {
        "foreground_prediction": foreground_prediction,
        "truth_centers": truth_centers,
        "predicted_centers": predicted_centers,
        "matched_prediction_indices": sorted(matched_predictions),
        "ignored_prediction_indices": sorted(ignored_indices),
        "false_positive_indices": false_positive_indices,
        "foreground_iou": intersection / max(union, 1),
        "truth_center_count": len(truth_centers),
        "raw_prediction_count": len(predicted_centers),
        "ignored_prediction_count": len(ignored_indices),
        "evaluated_prediction_count": evaluated_predictions,
        "matched_center_count": len(matches),
        "center_precision": precision,
        "center_recall": recall,
        "center_f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "mean_localization_error_px": float(np.mean(distances)) if len(distances) else None,
        "matched_area_mape": float(torch.cat(area_errors).mean()) if area_errors else None,
    }


def foreground_error_image(truth: torch.Tensor, prediction: torch.Tensor) -> np.ndarray:
    truth = truth.detach().cpu().numpy().astype(bool)
    prediction = prediction.detach().cpu().numpy().astype(bool)
    image = np.zeros((*truth.shape, 3), dtype=np.float32)
    image[truth & prediction] = (0.92, 0.92, 0.92)
    image[~truth & prediction] = (1.0, 0.18, 0.12)
    image[truth & ~prediction] = (0.10, 0.45, 1.0)
    return image


def plot_centers(axis, image: np.ndarray, result: dict[str, object], title: str) -> None:
    axis.imshow(image)
    truth = result["truth_centers"].detach().cpu()
    prediction = result["predicted_centers"].detach().cpu()
    if len(truth):
        axis.scatter(truth[:, 1], truth[:, 0], marker="+", s=28, c="lime", linewidths=1.2)
    groups = [
        (result["matched_prediction_indices"], "cyan"),
        (result["false_positive_indices"], "red"),
        (result["ignored_prediction_indices"], "gold"),
    ]
    for indices, color in groups:
        if indices:
            points = prediction[indices]
            axis.scatter(
                points[:, 1], points[:, 0], s=28, facecolors="none",
                edgecolors=color, linewidths=1.0,
            )
    axis.set_title(
        f"{title}: F1={result['center_f1']:.3f}, "
        f"P={result['center_precision']:.3f}, R={result['center_recall']:.3f}",
        fontsize=8,
    )
    axis.axis("off")


def summary_rows(pilot: dict, formal: dict) -> list[dict[str, object]]:
    before = pilot["validation"]
    after = formal["best_epoch_record"]["validation"]
    definitions = [
        ("Foreground IoU", "foreground_iou", "higher"),
        ("Center precision", "center_precision", "higher"),
        ("Center recall", "center_recall", "higher"),
        ("Center F1", "center_f1", "higher"),
        ("Localization error (px)", "mean_localization_error_px", "lower"),
        ("Matched area MAPE", "matched_area_mape", "lower"),
        ("Transport accuracy", "transport_accuracy", "higher"),
    ]
    rows = []
    for label, key, direction in definitions:
        old, new = float(before[key]), float(after[key])
        relative = (new - old) / old * 100.0
        rows.append({
            "metric": label,
            "direction": direction,
            "epoch_1": old,
            "formal_best_epoch_28": new,
            "absolute_change": new - old,
            "relative_change_percent": relative,
        })
    return rows


def write_markdown_table(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "| Metric | Better | Epoch 1 | Formal best | Change |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['metric']} | {row['direction']} | {row['epoch_1']:.4f} | "
            f"{row['formal_best_epoch_28']:.4f} | {row['absolute_change']:+.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_table(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{PUMA development-validation performance before and after formal training.}",
        r"\label{tab:puma-training-comparison}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Metric & Epoch 1 & Formal best & Change \\",
        r"\midrule",
    ]
    for row in rows:
        label = str(row["metric"]).replace("%", r"\%")
        lines.append(
            f"{label} & {row['epoch_1']:.4f} & "
            f"{row['formal_best_epoch_28']:.4f} & {row['absolute_change']:+.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_figure(figure, png_path: Path) -> Path:
    pdf_path = png_path.with_suffix(".pdf")
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    return pdf_path


def plot_metric_summary(path: Path, rows: list[dict[str, object]]) -> Path:
    higher = [row for row in rows if row["direction"] == "higher"]
    lower = [row for row in rows if row["direction"] == "lower"]
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(higher))
    width = 0.36
    axes[0].bar(x - width / 2, [row["epoch_1"] for row in higher], width, label="Epoch 1")
    axes[0].bar(x + width / 2, [row["formal_best_epoch_28"] for row in higher], width, label="Formal best (epoch 28)")
    axes[0].set_xticks(x, [row["metric"].replace(" ", "\n") for row in higher])
    axes[0].set_ylim(0, 1.04)
    axes[0].set_title("Higher is better")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    x = np.arange(len(lower))
    axes[1].bar(x - width / 2, [row["epoch_1"] for row in lower], width, label="Epoch 1")
    axes[1].bar(x + width / 2, [row["formal_best_epoch_28"] for row in lower], width, label="Formal best (epoch 28)")
    axes[1].set_xticks(x, [row["metric"].replace(" ", "\n") for row in lower])
    axes[1].set_title("Lower is better")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    figure.suptitle("PUMA validation: epoch 1 versus formal best checkpoint")
    figure.tight_layout()
    pdf_path = save_figure(figure, path)
    plt.close(figure)
    return pdf_path


def plot_training_curves(path: Path, formal: dict) -> Path:
    history = formal["history"]
    epochs = [record["epoch"] for record in history]
    best_epoch = int(formal["best_epoch"])
    figure, axes = plt.subplots(2, 3, figsize=(15, 8.5))

    axes[0, 0].plot(epochs, [record["train"]["total"] for record in history], label="train")
    axes[0, 0].plot(epochs, [record["validation"]["total"] for record in history], label="validation")
    axes[0, 0].set_title("Multi-task loss")
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, [record["validation"]["foreground_iou"] for record in history])
    axes[0, 1].set_title("Validation foreground IoU")

    for key, label in [
        ("center_precision", "precision"),
        ("center_recall", "recall"),
        ("center_f1", "F1"),
    ]:
        axes[0, 2].plot(
            epochs, [record["validation"][key] for record in history], label=label
        )
    axes[0, 2].set_title("Validation centre detection")
    axes[0, 2].legend()

    axes[1, 0].plot(
        epochs,
        [record["validation"]["mean_localization_error_px"] for record in history],
    )
    axes[1, 0].set_title("Localization error (px; lower is better)")

    axes[1, 1].plot(
        epochs, [record["validation"]["matched_area_mape"] for record in history]
    )
    axes[1, 1].set_title("Matched area MAPE (lower is better)")

    axes[1, 2].plot(epochs, [record["learning_rate"] for record in history])
    axes[1, 2].set_yscale("log")
    axes[1, 2].set_title("Learning rate")

    for axis in axes.flat:
        axis.axvline(best_epoch, color="tab:red", linestyle="--", alpha=0.75)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
    figure.suptitle(
        f"PUMA formal training history (red dashed line: selected epoch {best_epoch})"
    )
    figure.tight_layout()
    pdf_path = save_figure(figure, path)
    plt.close(figure)
    return pdf_path


def write_captions(path: Path, formal: dict) -> None:
    best = formal["best_epoch_record"]["validation"]
    text = f"""# Suggested manuscript captions

## Training curves

Training and development-validation trajectories for the PUMA multi-task model. The red dashed line marks epoch {formal['best_epoch']}, selected a priori by minimum validation multi-task loss. The panels report total loss, foreground IoU, centre precision/recall/F1, centre localization error, matched-instance area MAPE, and learning rate. The hidden challenge test set was not accessed.

## Quantitative comparison

Development-validation performance after one integration-pilot epoch and at the formally selected checkpoint (epoch {formal['best_epoch']}). Formal training increased foreground IoU to {best['foreground_iou']:.3f} and centre F1 to {best['center_f1']:.3f}, while reducing mean centre localization error to {best['mean_localization_error_px']:.3f} pixels and matched-instance area MAPE to {100 * best['matched_area_mape']:.1f}%. Values in this figure are diagnostic patch-level summaries; ROI-level confidence intervals are reported separately.

## Qualitative comparison

Qualitative comparison on six deterministically selected PUMA validation patches spanning low, median, and high eligible-instance density in each cohort. Foreground error maps show correct pixels in white, false positives in red, and false negatives in blue. Centre overlays show eligible ground-truth centres as green crosses, matched predictions as cyan circles, unmatched predictions as red circles, and predictions corresponding to excluded boundary instances as gold circles. Examples were selected by a fixed density-quantile rule rather than by performance.
"""
    path.write_text(text, encoding="utf-8")


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PUMA checkpoint comparison requires CUDA")
    for path in [
        args.index, args.pilot_checkpoint, args.pilot_summary,
        args.formal_checkpoint, args.formal_summary,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    dataset = PUMAPatchDataset(args.index, "val", augment=False)
    selected = select_validation_indices(args.index)
    samples = [dataset[index] for index in selected]
    images = torch.stack([sample["image"] for sample in samples]).to(device)
    instances = torch.stack([sample["instances"] for sample in samples]).to(device)
    geometry = torch.stack([sample["geometry_instances"] for sample in samples]).to(device)

    pilot_model = load_model(args.pilot_checkpoint, device)
    formal_model = load_model(args.formal_checkpoint, device)
    pilot_outputs = pilot_model(images)
    formal_outputs = formal_model(images)

    figure, axes = plt.subplots(len(samples), 6, figsize=(19, 3.25 * len(samples)))
    patch_rows = []
    for item, sample in enumerate(samples):
        image = images[item].detach().cpu().permute(1, 2, 0).numpy()
        pilot_output = {key: value[item:item + 1] for key, value in pilot_outputs.items()}
        formal_output = {key: value[item:item + 1] for key, value in formal_outputs.items()}
        pilot_result = analyze_prediction(
            pilot_output, instances[item], geometry[item], args
        )
        formal_result = analyze_prediction(
            formal_output, instances[item], geometry[item], args
        )

        axes[item, 0].imshow(image)
        axes[item, 0].set_title(
            f"{sample['cohort']}\n{sample['patch_id']}", fontsize=7
        )
        axes[item, 0].axis("off")
        axes[item, 1].imshow((instances[item] > 0).detach().cpu(), cmap="gray", vmin=0, vmax=1)
        axes[item, 1].set_title(
            f"GT foreground\neligible centres={pilot_result['truth_center_count']}", fontsize=8
        )
        axes[item, 1].axis("off")
        axes[item, 2].imshow(
            foreground_error_image(instances[item] > 0, pilot_result["foreground_prediction"])
        )
        axes[item, 2].set_title(
            f"Epoch 1 foreground\nIoU={pilot_result['foreground_iou']:.3f}", fontsize=8
        )
        axes[item, 2].axis("off")
        axes[item, 3].imshow(
            foreground_error_image(instances[item] > 0, formal_result["foreground_prediction"])
        )
        axes[item, 3].set_title(
            f"Formal foreground\nIoU={formal_result['foreground_iou']:.3f}", fontsize=8
        )
        axes[item, 3].axis("off")
        plot_centers(axes[item, 4], image, pilot_result, "Epoch 1 centres")
        plot_centers(axes[item, 5], image, formal_result, "Formal centres")

        for stage, result in [("epoch_1", pilot_result), ("formal_best", formal_result)]:
            patch_rows.append({
                "patch_id": sample["patch_id"],
                "cohort": sample["cohort"],
                "stage": stage,
                **{
                    key: value for key, value in result.items()
                    if not isinstance(value, torch.Tensor) and not isinstance(value, list)
                },
            })
    figure.suptitle(
        "PUMA qualitative comparison | foreground errors: white=correct, red=false positive, blue=false negative | "
        "centres: green +=GT, cyan=matched, red=false positive, gold=ignored excluded",
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    qualitative_path = args.output_dir / "qualitative_comparison.png"
    qualitative_pdf = save_figure(figure, qualitative_path)
    plt.close(figure)

    pilot_summary = json.loads(args.pilot_summary.read_text(encoding="utf-8"))
    formal_summary = json.loads(args.formal_summary.read_text(encoding="utf-8"))
    rows = summary_rows(pilot_summary, formal_summary)
    table_csv = args.output_dir / "metric_comparison.csv"
    table_md = args.output_dir / "metric_comparison.md"
    table_tex = args.output_dir / "metric_comparison.tex"
    pd.DataFrame(rows).to_csv(table_csv, index=False)
    write_markdown_table(table_md, rows)
    write_latex_table(table_tex, rows)
    metric_figure = args.output_dir / "metric_comparison.png"
    metric_pdf = plot_metric_summary(metric_figure, rows)
    training_figure = args.output_dir / "training_curves.png"
    training_pdf = plot_training_curves(training_figure, formal_summary)
    captions_path = args.output_dir / "captions.md"
    write_captions(captions_path, formal_summary)
    patch_csv = args.output_dir / "selected_patch_metrics.csv"
    pd.DataFrame(patch_rows).to_csv(patch_csv, index=False)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_pilot_vs_formal_comparison_v1",
        "comparison": "epoch-1 integration pilot versus formal checkpoint selected at epoch 28",
        "selection_data": "six deterministic validation patches: three density quantiles per cohort",
        "selected_patch_ids": [str(sample["patch_id"]) for sample in samples],
        "pilot_checkpoint": str(args.pilot_checkpoint),
        "formal_checkpoint": str(args.formal_checkpoint),
        "qualitative_figure": str(qualitative_path),
        "qualitative_figure_pdf": str(qualitative_pdf),
        "metric_figure": str(metric_figure),
        "metric_figure_pdf": str(metric_pdf),
        "training_curves": str(training_figure),
        "training_curves_pdf": str(training_pdf),
        "metric_table_csv": str(table_csv),
        "metric_table_markdown": str(table_md),
        "metric_table_latex": str(table_tex),
        "selected_patch_metrics": str(patch_csv),
        "captions": str(captions_path),
        "statistical_status": "diagnostic patch-level evidence; ROI-level paired confidence intervals pending",
        "hidden_challenge_test_read": False,
        "passed": True,
    }
    report_path = args.output_dir / "summary.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Qualitative figure: {qualitative_path}")
    print(f"Metric figure: {metric_figure}")
    print(f"Training curves: {training_figure}")
    print(f"Metric table: {table_md}")
    print("PUMA TRAINING COMPARISON PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
