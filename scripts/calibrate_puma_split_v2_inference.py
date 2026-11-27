"""Calibrate split-v2 overlap inference on PUMA validation ROIs.

This is a development-validation experiment.  A deterministic, cohort-stratified
subset selects inference settings; the remaining validation ROIs are used only
for the paired comparison.  The hidden challenge test set is never read.
"""

from __future__ import annotations

import argparse
import hashlib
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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from cells_laguerre.data.monuseg import _normalize_and_color_jitter  # noqa: E402
from cells_laguerre.models import P1MultiHeadUNet  # noqa: E402
from evaluate_puma_full_roi import (  # noqa: E402
    METRICS,
    analyze_roi,
    bootstrap_summary,
    error_rgb,
    load_model,
    plot_centers,
    save_figure,
    truthy,
)


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
STAGE_LABELS = {"baseline": "Non-overlap", "selected": "Calibrated overlap"}
DATASET_COMMIT = "1e66208425f8fd45d0a0ade383ef072fd9e02362"
CHECKPOINT_SHA256 = "615bd223ce50683fbd47df2be89416ecb6cc336660a0687b074622010f128b47"


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    manifest = storage / "datasets/manifests/puma"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits",
        type=Path,
        default=manifest / "split_v2_70_10_20/splits_v2.csv",
    )
    parser.add_argument(
        "--instance-mapping", type=Path, default=manifest / "instance_mapping.csv"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=storage / "runs/puma/split_v2_70_10_20/formal_v1/seed20261106/best.pt",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--calibration-per-cohort", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=20261109)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261110)
    parser.add_argument("--match-radius", type=float, default=4.0)
    parser.add_argument("--seam-band-radius", type=float, default=4.0)
    parser.add_argument(
        "--reuse-calibration",
        action="store_true",
        help="Reuse calibration CSV/JSON already present in output-dir and rerun evaluation only",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=storage / "runs/puma/split_v2_70_10_20/inference_calibration_v1",
    )
    return parser.parse_args()


def positions_for(length: int, patch_size: int, stride: int) -> list[int]:
    values = list(range(0, max(length - patch_size, 0) + 1, stride))
    final = max(length - patch_size, 0)
    if not values or values[-1] != final:
        values.append(final)
    return values


def blend_window(size: int, device: torch.device) -> torch.Tensor:
    one = torch.hann_window(size, periodic=False, device=device).clamp_min(0.10)
    return one[:, None] * one[None, :]


@torch.no_grad()
def infer_full_roi(
    model: P1MultiHeadUNet,
    image: np.ndarray,
    stride: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    patch_size = 256
    height, width = image.shape[:2]
    positions = [
        (y, x)
        for y in positions_for(height, patch_size, stride)
        for x in positions_for(width, patch_size, stride)
    ]
    accumulator = {
        key: torch.zeros((height, width), device=device)
        for key in ["foreground", "center", "log_area_normalized"]
    }
    denominator = torch.zeros((height, width), device=device)
    weight = blend_window(patch_size, device) if stride < patch_size else torch.ones(
        (patch_size, patch_size), device=device
    )
    for start in range(0, len(positions), batch_size):
        selected = positions[start:start + batch_size]
        batch = torch.stack([
            _normalize_and_color_jitter(
                image[y:y + patch_size, x:x + patch_size, :3], augment=False
            )
            for y, x in selected
        ]).to(device, non_blocking=True)
        prediction = model(batch)
        for offset, (y, x) in enumerate(selected):
            for key in accumulator:
                accumulator[key][y:y + patch_size, x:x + patch_size] += (
                    prediction[key][offset] * weight
                )
            denominator[y:y + patch_size, x:x + patch_size] += weight
    if bool((denominator == 0).any()):
        raise RuntimeError("Inference tiling left uncovered pixels")
    return {key: value / denominator for key, value in accumulator.items()}


def make_eval_args(
    foreground_threshold: float,
    center_threshold: float,
    nms_radius: int,
    match_radius: float,
) -> argparse.Namespace:
    return argparse.Namespace(
        foreground_threshold=foreground_threshold,
        center_threshold=center_threshold,
        nms_radius=nms_radius,
        match_radius=match_radius,
    )


def split_validation(frame: pd.DataFrame, per_cohort: int, seed: int) -> pd.DataFrame:
    rows = []
    for cohort, group in frame.groupby("cohort", sort=True):
        ranked = group.copy()
        ranked["_rank"] = ranked["id"].map(
            lambda value: hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()
        )
        ranked = ranked.sort_values(["_rank", "id"]).reset_index(drop=True)
        if not 0 < per_cohort < len(ranked):
            raise ValueError("calibration-per-cohort must leave evaluation ROIs")
        ranked["evidence_role"] = "evaluation"
        ranked.loc[:per_cohort - 1, "evidence_role"] = "calibration"
        rows.append(ranked.drop(columns="_rank"))
    return pd.concat(rows, ignore_index=True)


def metric_record(
    image_id: str, cohort: str, stage: str, result: dict[str, object]
) -> dict[str, object]:
    return {
        "image_id": image_id,
        "cohort": cohort,
        "stage": stage,
        **{
            key: value for key, value in result.items()
            if not isinstance(value, (torch.Tensor, list))
        },
    }


def calibration_candidates(
    outputs: dict[int, dict[str, torch.Tensor]],
    labels: np.ndarray,
    eligible: set[int],
    match_radius: float,
    device: torch.device,
) -> list[dict[str, object]]:
    rows = []
    for stride, output in outputs.items():
        for threshold in [0.4, 0.5, 0.6]:
            args = make_eval_args(threshold, 0.5, 3, match_radius)
            result = analyze_roi(output, labels, eligible, args, device)
            rows.append({
                "kind": "foreground", "stride": stride,
                "foreground_threshold": threshold,
                "center_threshold": 0.5, "nms_radius": 3,
                "foreground_iou": result["foreground_iou"],
                "center_f1": result["center_f1"],
            })
        for threshold in [0.3, 0.4, 0.5, 0.6]:
            for radius in [2, 3, 4]:
                args = make_eval_args(0.5, threshold, radius, match_radius)
                result = analyze_roi(output, labels, eligible, args, device)
                rows.append({
                    "kind": "centers", "stride": stride,
                    "foreground_threshold": 0.5,
                    "center_threshold": threshold, "nms_radius": radius,
                    "foreground_iou": result["foreground_iou"],
                    "center_precision": result["center_precision"],
                    "center_recall": result["center_recall"],
                    "center_f1": result["center_f1"],
                    "mean_localization_error_px": result["mean_localization_error_px"],
                })
    return rows


def select_configuration(grid: pd.DataFrame) -> tuple[dict[str, object], pd.DataFrame]:
    grouped = grid.groupby(
        ["kind", "stride", "foreground_threshold", "center_threshold", "nms_radius"],
        as_index=False,
    ).mean(numeric_only=True)
    foreground = grouped[grouped["kind"] == "foreground"].sort_values(
        ["foreground_iou", "stride"], ascending=[False, True]
    )
    centers = grouped[grouped["kind"] == "centers"].sort_values(
        ["center_f1", "center_precision", "stride"], ascending=[False, False, True]
    )
    best_center = centers.iloc[0]
    stride = int(best_center["stride"])
    best_foreground = foreground[foreground["stride"] == stride].iloc[0]
    selected = {
        "stride": stride,
        "foreground_threshold": float(best_foreground["foreground_threshold"]),
        "center_threshold": float(best_center["center_threshold"]),
        "nms_radius": int(best_center["nms_radius"]),
        "selection_rule": "highest calibration mean center F1; precision then smaller stride tie-break; foreground threshold maximizes IoU at selected stride",
    }
    return selected, grouped


def matched_truth_indices(result: dict[str, object], match_radius: float) -> set[int]:
    truth = result["truth_centers"]
    prediction = result["predicted_centers"]
    if len(truth) == 0 or len(prediction) == 0:
        return set()
    from run_p2_predicted_centers_smoke import match_centers

    matches, _ = match_centers(truth, prediction, match_radius)
    return {truth_index for truth_index, _ in matches}


def seam_records(
    image_id: str,
    cohort: str,
    stage: str,
    result: dict[str, object],
    band_radius: float,
    match_radius: float,
) -> list[dict[str, object]]:
    centers = result["truth_centers"].detach().cpu().numpy()
    matched = matched_truth_indices(result, match_radius)
    if len(centers) == 0:
        return []
    seams = np.asarray([256.0, 512.0, 768.0])
    distance = np.minimum(
        np.min(np.abs(centers[:, 0, None] - seams), axis=1),
        np.min(np.abs(centers[:, 1, None] - seams), axis=1),
    )
    rows = []
    for region, mask in [
        ("near_seam", distance <= band_radius),
        ("interior", distance > band_radius),
    ]:
        indices = np.nonzero(mask)[0]
        rows.append({
            "image_id": image_id, "cohort": cohort, "stage": stage,
            "region": region, "truth_centers": len(indices),
            "matched_centers": sum(int(index) in matched for index in indices),
        })
    return rows


def plot_seam_recall(frame: pd.DataFrame, path: Path) -> Path:
    aggregate = frame.groupby(["stage", "region"], as_index=False)[
        ["truth_centers", "matched_centers"]
    ].sum()
    aggregate["recall"] = aggregate["matched_centers"] / aggregate["truth_centers"]
    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(2)
    width = 0.34
    for offset, stage in [(-width / 2, "baseline"), (width / 2, "selected")]:
        values = [
            float(aggregate.loc[
                (aggregate["stage"] == stage) & (aggregate["region"] == region),
                "recall",
            ].iloc[0])
            for region in ["near_seam", "interior"]
        ]
        axis.bar(x + offset, values, width, label=STAGE_LABELS[stage])
    axis.set_xticks(x, ["Within 4 px of tile seam", "Interior"])
    axis.set_ylabel("Micro center recall")
    axis.set_ylim(0, 1)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    return save_figure(figure, path)


def plot_paired_inference(frame: pd.DataFrame, path: Path) -> Path:
    figure, axes = plt.subplots(2, 3, figsize=(15, 9))
    for axis, (key, label, direction) in zip(axes.flat, METRICS):
        pivot = frame.pivot(index="image_id", columns="stage", values=key).dropna()
        for _, row in pivot.iterrows():
            axis.plot([0, 1], [row["baseline"], row["selected"]], color="0.75", alpha=0.45)
        axis.scatter(np.zeros(len(pivot)), pivot["baseline"], s=16, alpha=0.65)
        axis.scatter(np.ones(len(pivot)), pivot["selected"], s=16, alpha=0.65)
        axis.plot(
            [0, 1], [pivot["baseline"].mean(), pivot["selected"].mean()],
            color="black", marker="D", linewidth=2.2,
        )
        axis.set_xticks([0, 1], ["Non-overlap", "Calibrated"])
        axis.set_title(f"{label}\n({direction} is better)")
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Held-out PUMA development-validation ROI inference comparison")
    figure.tight_layout()
    return save_figure(figure, path)


def write_inference_tables(summary: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    overall = summary[summary["group"] == "overall"]
    markdown = output_dir / "heldout_bootstrap_summary.md"
    latex = output_dir / "heldout_bootstrap_summary.tex"
    md_lines = [
        "| Metric | Non-overlap mean [95% CI] | Calibrated mean [95% CI] | Paired difference [95% CI] | p |",
        "|---|---:|---:|---:|---:|",
    ]
    tex_lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Held-out development-validation comparison of non-overlap and calibrated PUMA inference.}",
        r"\label{tab:puma-inference-calibration}", r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Metric & Non-overlap (95\% CI) & Calibrated (95\% CI) & Paired difference (95\% CI) & $p$ \\",
        r"\midrule",
    ]
    for row in overall.itertuples():
        before = (
            f"{row.non_overlap_mean:.3f} "
            f"[{row.non_overlap_ci_low:.3f}, {row.non_overlap_ci_high:.3f}]"
        )
        after = (
            f"{row.calibrated_overlap_mean:.3f} "
            f"[{row.calibrated_overlap_ci_low:.3f}, "
            f"{row.calibrated_overlap_ci_high:.3f}]"
        )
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


def plot_qualitative(cases: list[dict[str, object]], path: Path) -> Path:
    figure, axes = plt.subplots(len(cases), 5, figsize=(17, 3.4 * len(cases)))
    if len(cases) == 1:
        axes = axes[None, :]
    for row, case in enumerate(cases):
        image, labels = case["image"], case["labels"]
        baseline, selected = case["baseline"], case["selected"]
        axes[row, 0].imshow(image[..., :3])
        axes[row, 0].set_title(f"{case['cohort']}\n{case['image_id']}", fontsize=8)
        axes[row, 0].axis("off")
        axes[row, 1].imshow(error_rgb(labels > 0, baseline["foreground_prediction"]))
        axes[row, 1].set_title(f"Non-overlap foreground\nIoU={baseline['foreground_iou']:.3f}", fontsize=8)
        axes[row, 1].axis("off")
        axes[row, 2].imshow(error_rgb(labels > 0, selected["foreground_prediction"]))
        axes[row, 2].set_title(f"Calibrated foreground\nIoU={selected['foreground_iou']:.3f}", fontsize=8)
        axes[row, 2].axis("off")
        plot_centers(axes[row, 3], image[..., :3], baseline, "Non-overlap centres")
        plot_centers(axes[row, 4], image[..., :3], selected, "Calibrated centres")
    figure.suptitle("Held-out development-validation ROIs", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    return save_figure(figure, path)


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PUMA inference calibration requires CUDA")
    if args.bootstrap_repetitions < 1000:
        raise ValueError("Use at least 1000 bootstrap repetitions")
    for path in [args.splits, args.instance_mapping, args.checkpoint]:
        if not path.exists():
            raise FileNotFoundError(path)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {digest}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    model = load_model(args.checkpoint, device)
    splits = pd.read_csv(args.splits)
    split_counts = splits.groupby("role").size().to_dict()
    if split_counts != {"test": 41, "train": 144, "val": 21}:
        raise ValueError(f"Unexpected split-v2 counts: {split_counts}")
    validation = splits.query("role == 'val'").reset_index(drop=True)
    cohort_counts = validation.groupby("cohort").size().to_dict()
    if cohort_counts != {"metastatic": 11, "primary": 10}:
        raise ValueError(f"Unexpected validation cohorts: {cohort_counts}")
    validation = split_validation(validation, args.calibration_per_cohort, args.split_seed)
    validation[["id", "cohort", "evidence_role"]].to_csv(
        args.output_dir / "evidence_split.csv", index=False
    )
    mapping = pd.read_csv(args.instance_mapping)
    mapping["eligible"] = mapping["area_supervision_eligible"].map(truthy)
    eligible_by_image = {
        str(image_id): set(group.loc[group["eligible"], "instance_label"].astype(int))
        for image_id, group in mapping.groupby("id")
    }

    grid_rows: list[dict[str, object]] = []
    cached_evaluation: list[dict[str, object]] = []
    selected_path = args.output_dir / "selected_configuration.json"
    per_roi_grid_path = args.output_dir / "calibration_per_roi.csv"
    grouped_grid_path = args.output_dir / "calibration_grid.csv"
    if args.reuse_calibration:
        for path in [selected_path, per_roi_grid_path, grouped_grid_path]:
            if not path.exists():
                raise FileNotFoundError(
                    f"--reuse-calibration requires existing artifact: {path}"
                )
    for number, sample in enumerate(validation.itertuples(), start=1):
        if args.reuse_calibration and sample.evidence_role == "calibration":
            print(
                f"[reuse] {number:02d}/{len(validation)} calibration {sample.id}",
                flush=True,
            )
            continue
        image = tifffile.imread(sample.image_path)[..., :3]
        labels = tifffile.imread(sample.label_path)
        eligible = eligible_by_image[str(sample.id)]
        outputs = {
            stride: infer_full_roi(model, image, stride, args.batch_size, device)
            for stride in [256, 128]
        }
        if sample.evidence_role == "calibration":
            for row in calibration_candidates(outputs, labels, eligible, args.match_radius, device):
                row.update({"image_id": sample.id, "cohort": sample.cohort})
                grid_rows.append(row)
        else:
            cached_evaluation.append({
                "image_id": str(sample.id), "cohort": str(sample.cohort),
                "image": image, "labels": labels, "eligible": eligible,
                "outputs": outputs,
            })
        print(f"[infer] {number:02d}/{len(validation)} {sample.evidence_role} {sample.id}", flush=True)

    if args.reuse_calibration:
        grid = pd.read_csv(per_roi_grid_path)
        grouped_grid = pd.read_csv(grouped_grid_path)
        selected = json.loads(selected_path.read_text(encoding="utf-8"))
    else:
        grid = pd.DataFrame(grid_rows)
        selected, grouped_grid = select_configuration(grid)
        grid.to_csv(per_roi_grid_path, index=False)
        grouped_grid.to_csv(grouped_grid_path, index=False)
        selected_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")

    baseline_args = make_eval_args(0.5, 0.5, 3, args.match_radius)
    selected_args = make_eval_args(
        float(selected["foreground_threshold"]),
        float(selected["center_threshold"]),
        int(selected["nms_radius"]),
        args.match_radius,
    )
    metric_rows, seam_rows, cases = [], [], []
    qualitative_ids = {
        item["image_id"] for index, item in enumerate(cached_evaluation) if index in {
            0, len(cached_evaluation) // 3, 2 * len(cached_evaluation) // 3, len(cached_evaluation) - 1
        }
    }
    for item in cached_evaluation:
        baseline = analyze_roi(
            item["outputs"][256], item["labels"], item["eligible"], baseline_args, device
        )
        chosen = analyze_roi(
            item["outputs"][int(selected["stride"])], item["labels"],
            item["eligible"], selected_args, device,
        )
        for stage, result in [("baseline", baseline), ("selected", chosen)]:
            metric_rows.append(metric_record(item["image_id"], item["cohort"], stage, result))
            seam_rows.extend(seam_records(
                item["image_id"], item["cohort"], stage, result,
                args.seam_band_radius, args.match_radius,
            ))
        if item["image_id"] in qualitative_ids:
            cases.append({**item, "baseline": baseline, "selected": chosen})

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(args.output_dir / "heldout_roi_metrics.csv", index=False)
    seam = pd.DataFrame(seam_rows)
    seam.to_csv(args.output_dir / "seam_recall_counts.csv", index=False)
    # bootstrap_summary was originally written for an epoch-1 versus formal-best
    # model comparison.  Here both stages use the same frozen best checkpoint;
    # only the inference configuration changes.  Translate to the helper's
    # internal names, then immediately replace those names in the public table.
    bootstrap_input = metrics.copy()
    bootstrap_input["stage"] = bootstrap_input["stage"].map(
        {"baseline": "epoch_1", "selected": "formal_best"}
    )
    summary = bootstrap_summary(
        bootstrap_input, args.bootstrap_repetitions, args.bootstrap_seed
    )
    summary = summary.rename(columns={
        "epoch_1_mean": "non_overlap_mean",
        "epoch_1_ci_low": "non_overlap_ci_low",
        "epoch_1_ci_high": "non_overlap_ci_high",
        "formal_best_mean": "calibrated_overlap_mean",
        "formal_best_ci_low": "calibrated_overlap_ci_low",
        "formal_best_ci_high": "calibrated_overlap_ci_high",
    })
    summary.to_csv(args.output_dir / "heldout_bootstrap_summary.csv", index=False)
    md_path, tex_path = write_inference_tables(summary, args.output_dir)
    paired_png = args.output_dir / "heldout_paired_comparison.png"
    paired_pdf = plot_paired_inference(metrics, paired_png)
    seam_png = args.output_dir / "seam_recall_comparison.png"
    seam_pdf = plot_seam_recall(seam, seam_png)
    qualitative_png = args.output_dir / "heldout_qualitative.png"
    qualitative_pdf = plot_qualitative(cases, qualitative_png)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_split_v2_inference_calibration_v1",
        "dataset_commit": DATASET_COMMIT,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": digest,
        "checkpoint_training_selection": "all 21 validation ROIs; this is development evidence and not a final test result",
        "postprocessing_calibration_rois": int((validation.evidence_role == "calibration").sum()),
        "postprocessing_evaluation_rois": int((validation.evidence_role == "evaluation").sum()),
        "cohort_stratified": True,
        "reused_existing_calibration": bool(args.reuse_calibration),
        "baseline": {"stride": 256, "foreground_threshold": 0.5, "center_threshold": 0.5, "nms_radius": 3},
        "selected": selected,
        "seam_definition": f"GT centre within {args.seam_band_radius:g} px of x/y = 256, 512, or 768",
        "bootstrap": {"unit": "ROI", "paired": True, "repetitions": args.bootstrap_repetitions, "seed": args.bootstrap_seed},
        "paired_test": "two-sided Wilcoxon signed-rank; exploratory and unadjusted",
        "split_counts": split_counts,
        "validation_cohort_counts": cohort_counts,
        "sealed_test_rois": 41,
        "test_pixels_or_labels_read": False,
        "artifacts": {
            "metrics": str(args.output_dir / "heldout_roi_metrics.csv"),
            "summary": str(args.output_dir / "heldout_bootstrap_summary.csv"),
            "paired_figure": str(paired_png), "paired_pdf": str(paired_pdf),
            "seam_figure": str(seam_png), "seam_pdf": str(seam_pdf),
            "qualitative_figure": str(qualitative_png), "qualitative_pdf": str(qualitative_pdf),
        },
        "passed": (
            len(validation) == 21
            and int((validation.evidence_role == "calibration").sum()) == 10
            and int((validation.evidence_role == "evaluation").sum()) == 11
            and len(metrics) == 2 * len(cached_evaluation)
            and len(cases) == 4
            and digest == CHECKPOINT_SHA256
        ),
    }
    summary_json = args.output_dir / "summary.json"
    summary_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(
        "PUMA SPLIT-V2 INFERENCE CALIBRATION PASSED"
        if report["passed"] else "PUMA SPLIT-V2 INFERENCE CALIBRATION FAILED"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
