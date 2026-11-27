"""Evaluate PUMA checkpoints on complete validation ROIs with paired uncertainty."""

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
import tifffile  # noqa: E402
import torch  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from cells_laguerre.data import PUMAPatchDataset  # noqa: E402
from cells_laguerre.models import P1MultiHeadUNet  # noqa: E402
from run_p2_predicted_centers_smoke import extract_peaks, match_centers  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
METRICS = [
    ("foreground_iou", "Foreground IoU", "higher"),
    ("center_precision", "Center precision", "higher"),
    ("center_recall", "Center recall", "higher"),
    ("center_f1", "Center F1", "higher"),
    ("mean_localization_error_px", "Localization error (px)", "lower"),
    ("matched_area_mape", "Matched area MAPE", "lower"),
]


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    manifest = storage / "datasets/manifests/puma"
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch-index", type=Path, default=manifest / "patches_v1.csv")
    parser.add_argument("--splits", type=Path, default=manifest / "splits_v1.csv")
    parser.add_argument(
        "--instance-mapping", type=Path, default=manifest / "instance_mapping.csv"
    )
    parser.add_argument(
        "--pilot-checkpoint",
        type=Path,
        default=storage / "runs/puma/formal_pilot_epoch1/pilot_model.pt",
    )
    parser.add_argument(
        "--formal-checkpoint",
        type=Path,
        default=storage / "runs/puma/formal_v1/seed20261022/best.pt",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--foreground-threshold", type=float, default=0.5)
    parser.add_argument("--center-threshold", type=float, default=0.5)
    parser.add_argument("--nms-radius", type=int, default=3)
    parser.add_argument("--match-radius", type=float, default=4.0)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261026)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=storage / "runs/puma/evidence/full_roi_v1",
    )
    return parser.parse_args()


def truthy(value: object) -> bool:
    return value is True or str(value).strip().lower() == "true"


def load_model(path: Path, device: torch.device) -> P1MultiHeadUNet:
    state = torch.load(path, map_location=device, weights_only=False)
    model = P1MultiHeadUNet().to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def geometry_from_labels(
    labels: np.ndarray, selected_labels: set[int], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not selected_labels:
        return (
            torch.empty((0, 2), device=device),
            torch.empty((0,), device=device),
            torch.empty((0,), dtype=torch.long, device=device),
        )
    yy, xx = np.nonzero(labels)
    values = labels[yy, xx].astype(np.int64, copy=False)
    length = int(labels.max()) + 1
    counts = np.bincount(values, minlength=length)
    y_sum = np.bincount(values, weights=yy, minlength=length)
    x_sum = np.bincount(values, weights=xx, minlength=length)
    valid = np.array(
        sorted(label for label in selected_labels if label < length and counts[label] > 0),
        dtype=np.int64,
    )
    if len(valid) == 0:
        return (
            torch.empty((0, 2), device=device),
            torch.empty((0,), device=device),
            torch.empty((0,), dtype=torch.long, device=device),
        )
    centers = np.column_stack((y_sum[valid] / counts[valid], x_sum[valid] / counts[valid]))
    return (
        torch.as_tensor(centers, dtype=torch.float32, device=device),
        torch.as_tensor(counts[valid], dtype=torch.float32, device=device),
        torch.as_tensor(valid, dtype=torch.long, device=device),
    )


@torch.no_grad()
def infer_tiled(
    model: P1MultiHeadUNet,
    images: torch.Tensor,
    positions: list[tuple[int, int]],
    shape: tuple[int, int],
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    output = {
        "foreground": torch.empty(shape, device=device),
        "center": torch.empty(shape, device=device),
        "log_area_normalized": torch.empty(shape, device=device),
    }
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size].to(device, non_blocking=True)
        prediction = model(batch)
        for offset in range(len(batch)):
            y, x = positions[start + offset]
            height, width = batch.shape[-2:]
            for key in output:
                output[key][y:y + height, x:x + width] = prediction[key][offset]
    return output


def analyze_roi(
    output: dict[str, torch.Tensor],
    labels: np.ndarray,
    eligible_labels: set[int],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, object]:
    truth = torch.as_tensor(labels > 0, device=device)
    foreground_prediction = torch.sigmoid(output["foreground"]) >= args.foreground_threshold
    intersection = int((truth & foreground_prediction).sum())
    union = int((truth | foreground_prediction).sum())

    all_labels = set(int(value) for value in np.unique(labels) if value != 0)
    excluded_labels = all_labels - eligible_labels
    truth_centers, truth_areas, _ = geometry_from_labels(labels, eligible_labels, device)
    excluded_centers, _, _ = geometry_from_labels(labels, excluded_labels, device)
    predicted_centers = extract_peaks(
        torch.sigmoid(output["center"]), args.center_threshold, args.nms_radius
    )
    matches, distances = match_centers(
        truth_centers, predicted_centers, args.match_radius
    )
    matched_prediction_indices = {prediction for _, prediction in matches}
    unmatched_indices = [
        index for index in range(len(predicted_centers))
        if index not in matched_prediction_indices
    ]
    unmatched = predicted_centers[unmatched_indices]
    excluded_matches, _ = match_centers(
        excluded_centers, unmatched, args.match_radius
    )
    ignored_indices = {
        unmatched_indices[prediction] for _, prediction in excluded_matches
    }
    false_positive_indices = [
        index for index in unmatched_indices if index not in ignored_indices
    ]
    evaluated_predictions = len(predicted_centers) - len(ignored_indices)
    precision = len(matches) / max(evaluated_predictions, 1)
    recall = len(matches) / max(len(truth_centers), 1)

    area_mape = None
    if matches:
        truth_indices = torch.tensor(
            [truth_index for truth_index, _ in matches], device=device
        )
        prediction_indices = predicted_centers[
            torch.tensor(
                [prediction_index for _, prediction_index in matches], device=device
            )
        ].round().long()
        normalized = output["log_area_normalized"][
            prediction_indices[:, 0], prediction_indices[:, 1]
        ]
        predicted_areas = torch.exp(normalized * 2.0 + 6.0)
        area_mape = float(
            (torch.abs(predicted_areas - truth_areas[truth_indices])
             / truth_areas[truth_indices]).mean()
        )
    return {
        "foreground_prediction": foreground_prediction,
        "truth_centers": truth_centers,
        "predicted_centers": predicted_centers,
        "matched_prediction_indices": sorted(matched_prediction_indices),
        "ignored_prediction_indices": sorted(ignored_indices),
        "false_positive_indices": false_positive_indices,
        "foreground_iou": intersection / max(union, 1),
        "truth_centers_count": len(truth_centers),
        "raw_predicted_centers": len(predicted_centers),
        "ignored_predictions": len(ignored_indices),
        "evaluated_predicted_centers": evaluated_predictions,
        "matched_centers": len(matches),
        "center_precision": precision,
        "center_recall": recall,
        "center_f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "mean_localization_error_px": float(np.mean(distances)) if len(distances) else None,
        "matched_area_mape": area_mape,
    }


def choose_qualitative_ids(validation: pd.DataFrame) -> set[str]:
    selected: set[str] = set()
    for cohort in ["metastatic", "primary"]:
        group = validation[validation["cohort"] == cohort]
        values = group["area_supervision_eligible_instances"].to_numpy()
        for quantile in [0.3, 0.7]:
            target = float(np.quantile(values, quantile))
            ordered = group.assign(
                distance=(group["area_supervision_eligible_instances"] - target).abs()
            ).sort_values(["distance", "id"])
            selected.add(str(ordered.iloc[0]["id"]))
    return selected


def clean_result(result: dict[str, object]) -> dict[str, object]:
    return {
        key: value for key, value in result.items()
        if not isinstance(value, torch.Tensor) and not isinstance(value, list)
    }


def bootstrap_summary(
    frame: pd.DataFrame, repetitions: int, seed: int
) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(seed)
    groups = [("overall", frame)] + [
        (cohort, frame[frame["cohort"] == cohort])
        for cohort in ["metastatic", "primary"]
    ]
    for group_name, group in groups:
        for key, label, direction in METRICS:
            pivot = group.pivot(index="image_id", columns="stage", values=key).dropna()
            before = pivot["epoch_1"].to_numpy(dtype=float)
            after = pivot["formal_best"].to_numpy(dtype=float)
            indices = rng.integers(0, len(pivot), size=(repetitions, len(pivot)))
            before_boot = before[indices].mean(axis=1)
            after_boot = after[indices].mean(axis=1)
            difference_boot = after_boot - before_boot
            try:
                p_value = float(wilcoxon(after, before).pvalue)
            except ValueError:
                p_value = 1.0
            rows.append({
                "group": group_name,
                "metric": key,
                "metric_label": label,
                "direction": direction,
                "n_rois": len(pivot),
                "epoch_1_mean": float(before.mean()),
                "epoch_1_ci_low": float(np.quantile(before_boot, 0.025)),
                "epoch_1_ci_high": float(np.quantile(before_boot, 0.975)),
                "formal_best_mean": float(after.mean()),
                "formal_best_ci_low": float(np.quantile(after_boot, 0.025)),
                "formal_best_ci_high": float(np.quantile(after_boot, 0.975)),
                "paired_difference": float((after - before).mean()),
                "paired_difference_ci_low": float(np.quantile(difference_boot, 0.025)),
                "paired_difference_ci_high": float(np.quantile(difference_boot, 0.975)),
                "wilcoxon_p_value": p_value,
            })
    return pd.DataFrame(rows)


def save_figure(figure, path: Path) -> Path:
    pdf = path.with_suffix(".pdf")
    figure.savefig(path, dpi=300, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    return pdf


def plot_paired_metrics(frame: pd.DataFrame, path: Path) -> Path:
    figure, axes = plt.subplots(2, 3, figsize=(15, 9))
    for axis, (key, label, direction) in zip(axes.flat, METRICS):
        pivot = frame.pivot(index="image_id", columns="stage", values=key).dropna()
        for _, row in pivot.iterrows():
            axis.plot([0, 1], [row["epoch_1"], row["formal_best"]], color="0.75", alpha=0.45)
        axis.scatter(np.zeros(len(pivot)), pivot["epoch_1"], s=14, alpha=0.6, color="tab:blue")
        axis.scatter(np.ones(len(pivot)), pivot["formal_best"], s=14, alpha=0.6, color="tab:orange")
        axis.plot(
            [0, 1], [pivot["epoch_1"].mean(), pivot["formal_best"].mean()],
            color="black", marker="D", linewidth=2.2,
        )
        axis.set_xticks([0, 1], ["Epoch 1", "Formal best"])
        axis.set_title(f"{label}\n({direction} is better)")
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("PUMA complete-ROI paired validation comparison (n=42 ROIs)")
    figure.tight_layout()
    return save_figure(figure, path)


def error_rgb(truth: np.ndarray, prediction: torch.Tensor) -> np.ndarray:
    prediction = prediction.detach().cpu().numpy().astype(bool)
    truth = truth.astype(bool)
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
        axis.scatter(truth[:, 1], truth[:, 0], marker="+", s=5, c="lime", linewidths=0.45)
    for indices, color in [
        (result["matched_prediction_indices"], "cyan"),
        (result["false_positive_indices"], "red"),
        (result["ignored_prediction_indices"], "gold"),
    ]:
        if indices:
            points = prediction[indices]
            axis.scatter(
                points[:, 1], points[:, 0], s=5, facecolors="none",
                edgecolors=color, linewidths=0.4,
            )
    axis.set_title(
        f"{title}\nIoU={result['foreground_iou']:.3f}, F1={result['center_f1']:.3f}",
        fontsize=8,
    )
    axis.axis("off")


def plot_qualitative(cases: list[dict[str, object]], path: Path) -> Path:
    figure, axes = plt.subplots(len(cases), 6, figsize=(20, 3.5 * len(cases)))
    for row, case in enumerate(cases):
        image = case["image"]
        labels = case["labels"]
        pilot = case["epoch_1"]
        formal = case["formal_best"]
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"{case['cohort']}\n{case['image_id']}", fontsize=8)
        axes[row, 0].axis("off")
        axes[row, 1].imshow(labels > 0, cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title(f"GT foreground\neligible={pilot['truth_centers_count']}", fontsize=8)
        axes[row, 1].axis("off")
        axes[row, 2].imshow(error_rgb(labels > 0, pilot["foreground_prediction"]))
        axes[row, 2].set_title(f"Epoch 1 foreground\nIoU={pilot['foreground_iou']:.3f}", fontsize=8)
        axes[row, 2].axis("off")
        axes[row, 3].imshow(error_rgb(labels > 0, formal["foreground_prediction"]))
        axes[row, 3].set_title(f"Formal foreground\nIoU={formal['foreground_iou']:.3f}", fontsize=8)
        axes[row, 3].axis("off")
        plot_centers(axes[row, 4], image, pilot, "Epoch 1 centres")
        plot_centers(axes[row, 5], image, formal, "Formal centres")
    figure.suptitle(
        "Complete-ROI comparison | foreground: white=correct, red=FP, blue=FN | "
        "centres: green=GT, cyan=matched, red=FP, gold=ignored",
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    return save_figure(figure, path)


def write_tables(summary: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    overall = summary[summary["group"] == "overall"]
    markdown = output_dir / "roi_bootstrap_summary.md"
    latex = output_dir / "roi_bootstrap_summary.tex"
    md_lines = [
        "| Metric | Epoch 1 mean [95% CI] | Formal mean [95% CI] | Paired difference [95% CI] | p |",
        "|---|---:|---:|---:|---:|",
    ]
    tex_lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Complete-ROI paired comparison on the PUMA development-validation set (42 ROIs).}",
        r"\label{tab:puma-roi-comparison}", r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Metric & Epoch 1 (95\% CI) & Formal best (95\% CI) & Paired difference (95\% CI) & $p$ \\",
        r"\midrule",
    ]
    for row in overall.itertuples():
        before = f"{row.epoch_1_mean:.3f} [{row.epoch_1_ci_low:.3f}, {row.epoch_1_ci_high:.3f}]"
        after = f"{row.formal_best_mean:.3f} [{row.formal_best_ci_low:.3f}, {row.formal_best_ci_high:.3f}]"
        difference = f"{row.paired_difference:+.3f} [{row.paired_difference_ci_low:+.3f}, {row.paired_difference_ci_high:+.3f}]"
        md_lines.append(
            f"| {row.metric_label} | {before} | {after} | {difference} | {row.wilcoxon_p_value:.3g} |"
        )
        tex_lines.append(
            f"{row.metric_label} & {before} & {after} & {difference} & {row.wilcoxon_p_value:.3g} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    markdown.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    latex.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    return markdown, latex


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Complete-ROI PUMA evaluation requires CUDA")
    if args.bootstrap_repetitions < 1000:
        raise ValueError("Use at least 1000 bootstrap repetitions")
    for path in [
        args.patch_index, args.splits, args.instance_mapping,
        args.pilot_checkpoint, args.formal_checkpoint,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    dataset = PUMAPatchDataset(args.patch_index, "val", augment=False)
    validation = pd.read_csv(args.splits).query("role == 'val'").reset_index(drop=True)
    mapping = pd.read_csv(args.instance_mapping)
    mapping["eligible"] = mapping["area_supervision_eligible"].map(truthy)
    eligible_by_image = {
        str(image_id): set(group.loc[group["eligible"], "instance_label"].astype(int))
        for image_id, group in mapping.groupby("id")
    }
    patch_groups = {
        str(image_id): list(group.index)
        for image_id, group in dataset.rows.groupby("image_id")
    }
    qualitative_ids = choose_qualitative_ids(validation)
    pilot_model = load_model(args.pilot_checkpoint, device)
    formal_model = load_model(args.formal_checkpoint, device)
    records: list[dict[str, object]] = []
    qualitative_cases: list[dict[str, object]] = []

    for number, sample in enumerate(validation.itertuples(), start=1):
        indices = patch_groups[str(sample.id)]
        patches = [dataset[index] for index in indices]
        images = torch.stack([patch["image"] for patch in patches])
        positions = [(int(patch["y"]), int(patch["x"])) for patch in patches]
        labels = tifffile.imread(sample.label_path)
        raw_image = tifffile.imread(sample.image_path)[..., :3]
        image = raw_image.astype(np.float32) / 255.0
        shape = labels.shape
        pilot_output = infer_tiled(
            pilot_model, images, positions, shape, args.batch_size, device
        )
        formal_output = infer_tiled(
            formal_model, images, positions, shape, args.batch_size, device
        )
        eligible = eligible_by_image[str(sample.id)]
        pilot_result = analyze_roi(pilot_output, labels, eligible, args, device)
        formal_result = analyze_roi(formal_output, labels, eligible, args, device)
        for stage, result in [("epoch_1", pilot_result), ("formal_best", formal_result)]:
            records.append({
                "image_id": sample.id,
                "cohort": sample.cohort,
                "stage": stage,
                **clean_result(result),
            })
        if str(sample.id) in qualitative_ids:
            qualitative_cases.append({
                "image_id": sample.id,
                "cohort": sample.cohort,
                "image": image,
                "labels": labels,
                "epoch_1": pilot_result,
                "formal_best": formal_result,
            })
        print(f"[full-roi] {number:02d}/42 {sample.id}", flush=True)

    metrics = pd.DataFrame(records)
    metrics_path = args.output_dir / "roi_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    summary = bootstrap_summary(
        metrics, args.bootstrap_repetitions, args.bootstrap_seed
    )
    summary_path = args.output_dir / "roi_bootstrap_summary.csv"
    summary.to_csv(summary_path, index=False)
    markdown_path, latex_path = write_tables(summary, args.output_dir)
    paired_path = args.output_dir / "paired_roi_comparison.png"
    paired_pdf = plot_paired_metrics(metrics, paired_path)
    qualitative_path = args.output_dir / "full_roi_qualitative.png"
    qualitative_pdf = plot_qualitative(qualitative_cases, qualitative_path)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_complete_roi_paired_evidence_v1",
        "evaluation_unit": "complete 1024x1024 ROI",
        "validation_rois": len(validation),
        "cohort_counts": validation.groupby("cohort").size().to_dict(),
        "tiling": "sixteen non-overlapping 256x256 model inputs stitched before thresholding and global NMS",
        "bootstrap": {
            "unit": "ROI",
            "paired": True,
            "repetitions": args.bootstrap_repetitions,
            "seed": args.bootstrap_seed,
            "interval": "percentile 95% CI",
        },
        "paired_test": "two-sided Wilcoxon signed-rank; exploratory and unadjusted",
        "pilot_checkpoint": str(args.pilot_checkpoint),
        "formal_checkpoint": str(args.formal_checkpoint),
        "roi_metrics": str(metrics_path),
        "bootstrap_summary": str(summary_path),
        "markdown_table": str(markdown_path),
        "latex_table": str(latex_path),
        "paired_figure": str(paired_path),
        "paired_figure_pdf": str(paired_pdf),
        "qualitative_figure": str(qualitative_path),
        "qualitative_figure_pdf": str(qualitative_pdf),
        "qualitative_selection": "two fixed eligible-instance-density quantiles per cohort",
        "hidden_challenge_test_read": False,
        "passed": len(metrics) == 84 and len(qualitative_cases) == 4,
    }
    report_path = args.output_dir / "summary.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"ROI table: {markdown_path}")
    print(f"Paired figure: {paired_path}")
    print(f"Qualitative figure: {qualitative_path}")
    print("PUMA COMPLETE-ROI EVIDENCE PASSED" if report["passed"] else "PUMA COMPLETE-ROI EVIDENCE FAILED")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
