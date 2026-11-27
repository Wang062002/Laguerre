"""Factorial ablation of overlap tiling versus peak post-processing on PUMA ROIs."""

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

from calibrate_puma_full_roi_inference import (  # noqa: E402
    infer_full_roi,
    make_eval_args,
    metric_record,
    seam_records,
)
from evaluate_puma_full_roi import METRICS, analyze_roi, load_model, save_figure, truthy  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
METHODS = [
    "nonoverlap_default",
    "nonoverlap_calibrated",
    "overlap_default",
    "overlap_calibrated",
]
METHOD_LABELS = {
    "nonoverlap_default": "Stride 256\ndefault peaks",
    "nonoverlap_calibrated": "Stride 256\ncalibrated peaks",
    "overlap_default": "Stride 128\ndefault peaks",
    "overlap_calibrated": "Stride 128\ncalibrated peaks",
}
EFFECTS = {
    "overlap_at_default_peaks": ("nonoverlap_default", "overlap_default"),
    "peak_calibration_without_overlap": ("nonoverlap_default", "nonoverlap_calibrated"),
    "peak_calibration_with_overlap": ("overlap_default", "overlap_calibrated"),
    "combined": ("nonoverlap_default", "overlap_calibrated"),
}


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    manifest = storage / "datasets/manifests/puma"
    calibration = storage / "runs/puma/evidence/inference_calibration_v1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=manifest / "splits_v1.csv")
    parser.add_argument("--instance-mapping", type=Path, default=manifest / "instance_mapping.csv")
    parser.add_argument("--evidence-split", type=Path, default=calibration / "evidence_split.csv")
    parser.add_argument("--calibration-grid", type=Path, default=calibration / "calibration_grid.csv")
    parser.add_argument("--selected-configuration", type=Path, default=calibration / "selected_configuration.json")
    parser.add_argument(
        "--checkpoint", type=Path,
        default=storage / "runs/puma/formal_v1/seed20261022/best.pt",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--match-radius", type=float, default=4.0)
    parser.add_argument("--seam-band-radius", type=float, default=4.0)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261028)
    parser.add_argument(
        "--output-dir", type=Path,
        default=storage / "runs/puma/evidence/overlap_ablation_v1",
    )
    return parser.parse_args()


def best_for_stride(grid: pd.DataFrame, stride: int) -> dict[str, object]:
    center = grid.loc[(grid["kind"] == "centers") & (grid["stride"] == stride)].copy()
    center = center.sort_values(
        ["center_f1", "center_precision", "nms_radius"],
        ascending=[False, False, True],
    ).iloc[0]
    foreground = grid.loc[
        (grid["kind"] == "foreground") & (grid["stride"] == stride)
    ].sort_values("foreground_iou", ascending=False).iloc[0]
    return {
        "stride": stride,
        "foreground_threshold": float(foreground["foreground_threshold"]),
        "center_threshold": float(center["center_threshold"]),
        "nms_radius": int(center["nms_radius"]),
    }


def configurations(grid: pd.DataFrame, selected_path: Path) -> dict[str, dict[str, object]]:
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    if int(selected["stride"]) != 128:
        raise ValueError("Expected the selected configuration to use stride 128")
    return {
        "nonoverlap_default": {
            "stride": 256, "foreground_threshold": 0.5,
            "center_threshold": 0.5, "nms_radius": 3,
        },
        "nonoverlap_calibrated": best_for_stride(grid, 256),
        "overlap_default": {
            "stride": 128, "foreground_threshold": 0.5,
            "center_threshold": 0.5, "nms_radius": 3,
        },
        "overlap_calibrated": {
            key: selected[key] for key in [
                "stride", "foreground_threshold", "center_threshold", "nms_radius"
            ]
        },
    }


def bootstrap_mean(values: np.ndarray, repetitions: int, rng: np.random.Generator) -> tuple[float, float, float]:
    draws = values[rng.integers(0, len(values), size=(repetitions, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def summaries(
    metrics: pd.DataFrame, repetitions: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    means, effects = [], []
    for group_name, group in [("overall", metrics)] + [
        (cohort, metrics.loc[metrics["cohort"] == cohort])
        for cohort in ["metastatic", "primary"]
    ]:
        for key, label, direction in METRICS:
            pivot = group.pivot(index="image_id", columns="stage", values=key).dropna()
            for method in METHODS:
                mean, low, high = bootstrap_mean(
                    pivot[method].to_numpy(float), repetitions, rng
                )
                means.append({
                    "group": group_name, "metric": key, "metric_label": label,
                    "direction": direction, "method": method, "n_rois": len(pivot),
                    "mean": mean, "ci_low": low, "ci_high": high,
                })
            for effect, (before_name, after_name) in EFFECTS.items():
                before = pivot[before_name].to_numpy(float)
                after = pivot[after_name].to_numpy(float)
                difference = after - before
                _, low, high = bootstrap_mean(difference, repetitions, rng)
                try:
                    p_value = float(wilcoxon(after, before).pvalue)
                except ValueError:
                    p_value = 1.0
                effects.append({
                    "group": group_name, "metric": key, "metric_label": label,
                    "direction": direction, "effect": effect, "n_rois": len(pivot),
                    "paired_difference": float(difference.mean()),
                    "ci_low": low, "ci_high": high,
                    "wilcoxon_p_value": p_value,
                })
    return pd.DataFrame(means), pd.DataFrame(effects)


def seam_summary(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.groupby(["stage", "region"], as_index=False)[
        ["truth_centers", "matched_centers"]
    ].sum()
    result["recall"] = result["matched_centers"] / result["truth_centers"]
    return result


def plot_ablation(means: pd.DataFrame, path: Path) -> Path:
    keys = ["foreground_iou", "center_precision", "center_recall", "center_f1"]
    figure, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    overall = means.loc[means["group"] == "overall"]
    for axis, key in zip(axes, keys):
        data = overall.loc[overall["metric"] == key].set_index("method").loc[METHODS]
        x = np.arange(len(METHODS))
        values = data["mean"].to_numpy(float)
        error = np.vstack((values - data["ci_low"], data["ci_high"] - values))
        axis.bar(x, values, color=["#4c78a8", "#72b7b2", "#f58518", "#e45756"])
        axis.errorbar(x, values, yerr=error, fmt="none", color="black", capsize=3)
        axis.set_xticks(x, [METHOD_LABELS[item] for item in METHODS], rotation=25, ha="right")
        axis.set_title(str(data.iloc[0]["metric_label"]))
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("PUMA held-out ROI overlap × peak-calibration ablation (mean and ROI-bootstrap 95% CI)")
    figure.tight_layout()
    return save_figure(figure, path)


def plot_seams(summary: pd.DataFrame, path: Path) -> Path:
    figure, axis = plt.subplots(figsize=(9, 4.8))
    x = np.arange(2)
    width = 0.19
    for index, method in enumerate(METHODS):
        values = [
            float(summary.loc[
                (summary["stage"] == method) & (summary["region"] == region), "recall"
            ].iloc[0])
            for region in ["near_seam", "interior"]
        ]
        axis.bar(x + (index - 1.5) * width, values, width, label=METHOD_LABELS[method].replace("\n", " "))
    axis.set_xticks(x, ["Within 4 px of stride-256 seam", "Interior"])
    axis.set_ylabel("Micro center recall")
    axis.set_ylim(0, 1)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    return save_figure(figure, path)


def write_effect_table(effects: pd.DataFrame, output_dir: Path) -> Path:
    path = output_dir / "paired_effects.md"
    rows = effects.loc[
        (effects["group"] == "overall")
        & (effects["metric"].isin(["foreground_iou", "center_precision", "center_recall", "center_f1"]))
    ]
    lines = [
        "| Metric | Effect | Paired difference [95% CI] | p |",
        "|---|---|---:|---:|",
    ]
    for row in rows.itertuples():
        lines.append(
            f"| {row.metric_label} | {row.effect} | {row.paired_difference:+.3f} "
            f"[{row.ci_low:+.3f}, {row.ci_high:+.3f}] | {row.wilcoxon_p_value:.3g} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PUMA overlap ablation requires CUDA")
    if args.bootstrap_repetitions < 1000:
        raise ValueError("Use at least 1000 bootstrap repetitions")
    for path in [
        args.splits, args.instance_mapping, args.evidence_split,
        args.calibration_grid, args.selected_configuration, args.checkpoint,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid = pd.read_csv(args.calibration_grid)
    configs = configurations(grid, args.selected_configuration)
    (args.output_dir / "configurations.json").write_text(
        json.dumps(configs, indent=2), encoding="utf-8"
    )

    splits = pd.read_csv(args.splits)
    evidence = pd.read_csv(args.evidence_split)
    evaluation_ids = set(evidence.loc[evidence["evidence_role"] == "evaluation", "id"].astype(str))
    evaluation = splits.loc[
        (splits["role"] == "val") & (splits["id"].astype(str).isin(evaluation_ids))
    ].reset_index(drop=True)
    mapping = pd.read_csv(args.instance_mapping)
    mapping["eligible"] = mapping["area_supervision_eligible"].map(truthy)
    eligible_by_image = {
        str(image_id): set(group.loc[group["eligible"], "instance_label"].astype(int))
        for image_id, group in mapping.groupby("id")
    }
    device = torch.device("cuda:0")
    model = load_model(args.checkpoint, device)
    metric_rows, seam_rows = [], []
    for number, sample in enumerate(evaluation.itertuples(), start=1):
        image = tifffile.imread(sample.image_path)[..., :3]
        labels = tifffile.imread(sample.label_path)
        outputs = {
            stride: infer_full_roi(model, image, stride, args.batch_size, device)
            for stride in [256, 128]
        }
        for method in METHODS:
            config = configs[method]
            eval_args = make_eval_args(
                float(config["foreground_threshold"]),
                float(config["center_threshold"]),
                int(config["nms_radius"]), args.match_radius,
            )
            result = analyze_roi(
                outputs[int(config["stride"])], labels,
                eligible_by_image[str(sample.id)], eval_args, device,
            )
            metric_rows.append(metric_record(str(sample.id), str(sample.cohort), method, result))
            seam_rows.extend(seam_records(
                str(sample.id), str(sample.cohort), method, result,
                args.seam_band_radius, args.match_radius,
            ))
        print(f"[ablation] {number:02d}/{len(evaluation)} {sample.id}", flush=True)

    metrics = pd.DataFrame(metric_rows)
    seams = pd.DataFrame(seam_rows)
    means, effects = summaries(metrics, args.bootstrap_repetitions, args.bootstrap_seed)
    seam_totals = seam_summary(seams)
    metrics.to_csv(args.output_dir / "roi_metrics.csv", index=False)
    means.to_csv(args.output_dir / "method_summary.csv", index=False)
    effects.to_csv(args.output_dir / "paired_effects.csv", index=False)
    seams.to_csv(args.output_dir / "seam_counts_per_roi.csv", index=False)
    seam_totals.to_csv(args.output_dir / "seam_summary.csv", index=False)
    table_path = write_effect_table(effects, args.output_dir)
    ablation_png = args.output_dir / "factorial_ablation.png"
    ablation_pdf = plot_ablation(means, ablation_png)
    seam_png = args.output_dir / "factorial_seam_recall.png"
    seam_pdf = plot_seams(seam_totals, seam_png)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_overlap_peak_factorial_ablation_v1",
        "evaluation_unit": "complete 1024x1024 ROI",
        "evaluation_rois": len(evaluation),
        "evidence_role": "held-out from post-processing calibration, but checkpoint selection previously used all development-validation ROIs",
        "methods": configs,
        "bootstrap": {"unit": "ROI", "paired": True, "repetitions": args.bootstrap_repetitions, "seed": args.bootstrap_seed},
        "paired_test": "two-sided Wilcoxon signed-rank; exploratory and unadjusted",
        "hidden_challenge_test_read": False,
        "artifacts": {
            "effect_table": str(table_path), "ablation_figure": str(ablation_png),
            "ablation_pdf": str(ablation_pdf), "seam_figure": str(seam_png),
            "seam_pdf": str(seam_pdf),
        },
        "passed": len(metrics) == 4 * len(evaluation) and len(evaluation) == 22,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("PUMA OVERLAP ABLATION PASSED" if report["passed"] else "PUMA OVERLAP ABLATION FAILED")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
