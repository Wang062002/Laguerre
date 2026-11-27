"""Joint three-seed analysis of locked Laguerre versus Voronoi evaluation."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
DATASET_COMMIT = "1e66208425f8fd45d0a0ade383ef072fd9e02362"
PROTOCOL = "puma_split_v2_multiseed_laguerre_replication_v1"
SEEDS = (20261106, 20261107, 20261108)
METRICS = ["dice", "aji_plus", "pq", "detection_quality", "segmentation_quality"]


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    root = storage / "runs/puma/split_v2_70_10_20"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed-20261106-dir",
        type=Path,
        default=root / "optimized_laguerre_locked_evaluation_v1",
    )
    parser.add_argument(
        "--replication-root",
        type=Path,
        default=root / "multiseed_laguerre_locked_evaluation_v1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "multiseed_laguerre_replication_v1",
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261115)
    return parser.parse_args()


def bootstrap(values: np.ndarray, repetitions: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(repetitions, len(values)))
    draws = values[indices].mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def main() -> int:
    args = parse_args()
    if args.bootstrap_repetitions < 1000:
        raise ValueError("At least 1000 bootstrap repetitions are required")
    directories = {
        20261106: args.seed_20261106_dir,
        20261107: args.replication_root / "seed20261107",
        20261108: args.replication_root / "seed20261108",
    }
    frames: list[pd.DataFrame] = []
    seed_reports: dict[int, dict] = {}
    for seed, directory in directories.items():
        metrics_path = directory / "per_roi_metrics.csv"
        summary_path = directory / "summary.json"
        if not metrics_path.is_file() or not summary_path.is_file():
            raise FileNotFoundError(f"Missing locked evaluation for seed {seed}: {directory}")
        report = json.loads(summary_path.read_text(encoding="utf-8"))
        if report.get("dataset_commit") != DATASET_COMMIT:
            raise ValueError(f"Dataset commit mismatch for seed {seed}")
        if report.get("test_pixels_or_labels_read") is not False:
            raise ValueError(f"Unsafe test-read status for seed {seed}")
        seed_reports[seed] = report
        frame = pd.read_csv(metrics_path)
        frame = frame.loc[frame.method.isin(["voronoi", "laguerre_5"])].copy()
        if len(frame) != 22 or frame.image_id.nunique() != 11:
            raise ValueError(f"Unexpected metric rows for seed {seed}: {len(frame)}")
        frame.insert(0, "seed", seed)
        frames.append(frame)
    metrics = pd.concat(frames, ignore_index=True)

    per_seed_method = metrics.groupby(["seed", "method"], as_index=False)[METRICS].mean()
    method_rows: list[dict[str, object]] = []
    for method in ["voronoi", "laguerre_5"]:
        subset = per_seed_method.loc[per_seed_method.method == method]
        for metric in METRICS:
            values = subset[metric].to_numpy(float)
            method_rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "mean_across_seeds": float(values.mean()),
                    "sample_sd_across_seeds": float(values.std(ddof=1)),
                    "minimum_seed_mean": float(values.min()),
                    "maximum_seed_mean": float(values.max()),
                }
            )
    method_summary = pd.DataFrame(method_rows)

    effect_rows: list[dict[str, object]] = []
    roi_effect_rows: list[pd.DataFrame] = []
    for metric_index, metric in enumerate(METRICS):
        pivot = metrics.pivot(index=["seed", "image_id"], columns="method", values=metric)
        effect = (pivot.laguerre_5 - pivot.voronoi).rename("paired_difference").reset_index()
        effect.insert(2, "metric", metric)
        roi_effect_rows.append(effect)
        per_roi = effect.groupby("image_id").paired_difference.mean().to_numpy(float)
        mean, low, high = bootstrap(
            per_roi, args.bootstrap_repetitions, args.bootstrap_seed + metric_index
        )
        all_zero = bool(np.all(per_roi == 0))
        p_value = None if all_zero else float(wilcoxon(per_roi, alternative="two-sided").pvalue)
        seed_means = effect.groupby("seed").paired_difference.mean()
        effect_rows.append(
            {
                "metric": metric,
                "n_seeds": len(SEEDS),
                "n_rois": len(per_roi),
                "paired_difference_laguerre_minus_voronoi": mean,
                "ci_low": low,
                "ci_high": high,
                "wilcoxon_p_value": p_value,
                "all_seed_mean_effects_positive": bool((seed_means > 0).all()),
                "minimum_seed_mean_effect": float(seed_means.min()),
                "maximum_seed_mean_effect": float(seed_means.max()),
            }
        )
    effects = pd.DataFrame(effect_rows)
    per_seed_roi_effects = pd.concat(roi_effect_rows, ignore_index=True)

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    x = np.arange(len(SEEDS))
    width = 0.36
    for offset, method, label, color in [
        (-width / 2, "voronoi", "Voronoi", "#7A8793"),
        (width / 2, "laguerre_5", "Laguerre-5", "#0072B2"),
    ]:
        values = (
            per_seed_method.loc[per_seed_method.method == method]
            .set_index("seed")
            .reindex(SEEDS)
            .aji_plus
            .to_numpy()
        )
        axes[0].bar(x + offset, values, width, label=label, color=color)
    axes[0].set_xticks(x, [str(seed) for seed in SEEDS], rotation=20)
    axes[0].set_ylim(0.70, 0.77)
    axes[0].set_title("AJI+ by training seed")
    axes[0].legend(fontsize=8)

    aji = per_seed_roi_effects.loc[per_seed_roi_effects.metric == "aji_plus"]
    aji_seed = aji.groupby("seed").paired_difference.mean().reindex(SEEDS)
    axes[1].bar(x, aji_seed.to_numpy(), color=["#0072B2", "#009E73", "#D55E00"])
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(x, [str(seed) for seed in SEEDS], rotation=20)
    axes[1].set_ylabel("Laguerre-5 minus Voronoi")
    axes[1].set_title("Mean AJI+ effect per seed")

    for position, (metric, color) in enumerate(
        [("aji_plus", "#0072B2"), ("segmentation_quality", "#009E73")]
    ):
        values = (
            per_seed_roi_effects.loc[per_seed_roi_effects.metric == metric]
            .groupby("image_id")
            .paired_difference.mean()
            .sort_values()
            .to_numpy()
        )
        jitter = np.linspace(-0.12, 0.12, len(values))
        axes[2].scatter(np.full(len(values), position) + jitter, values, color=color, s=24)
        axes[2].plot([position - 0.2, position + 0.2], [values.mean()] * 2, color="black")
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_xticks([0, 1], ["AJI+", "SQ"])
    axes[2].set_ylabel("Seed-averaged paired effect per ROI")
    axes[2].set_title("Joint ROI-level replication")
    for axis in axes:
        axis.grid(axis="y", alpha=0.22)
    figure.suptitle("PUMA split-v2: optimized Laguerre replication across three seeds")
    figure.tight_layout()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output_dir / "per_seed_roi_metrics.csv", index=False)
    per_seed_method.to_csv(args.output_dir / "per_seed_method_summary.csv", index=False)
    method_summary.to_csv(args.output_dir / "method_summary.csv", index=False)
    per_seed_roi_effects.to_csv(args.output_dir / "per_seed_roi_effects.csv", index=False)
    effects.to_csv(args.output_dir / "joint_paired_effects.csv", index=False)
    figure_path = args.output_dir / "multiseed_laguerre_replication.png"
    pdf_path = figure_path.with_suffix(".pdf")
    figure.savefig(figure_path, dpi=220, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")

    primary = effects.loc[effects.metric == "aji_plus"].iloc[0]
    sq = effects.loc[effects.metric == "segmentation_quality"].iloc[0]
    replication_supported = bool(
        primary.all_seed_mean_effects_positive
        and primary.ci_low > 0
        and primary.wilcoxon_p_value is not None
        and primary.wilcoxon_p_value < 0.05
        and sq.all_seed_mean_effects_positive
        and sq.ci_low > 0
    )
    finite = all(
        np.isfinite(frame.select_dtypes(include=[np.number]).dropna().to_numpy()).all()
        for frame in [metrics, per_seed_method, method_summary, per_seed_roi_effects, effects]
    )
    integrity_passed = bool(
        finite
        and len(metrics) == 66
        and metrics.image_id.nunique() == 11
        and all(report.get("passed") is True for report in seed_reports.values())
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "dataset_commit": DATASET_COMMIT,
        "seeds": list(SEEDS),
        "evaluation_rois": 11,
        "configuration": {
            "inference_stride": 128,
            "foreground_threshold": 0.5,
            "center_threshold": 0.3,
            "nms_radius": 4,
            "capacity_penalty": 3.0,
            "dual_scale": 1.0,
            "transport_stride": 8,
            "transport_epsilon": 4.0,
            "transport_iterations": 5,
        },
        "joint_effects": json.loads(effects.to_json(orient="records")),
        "replication_rule": "AJI+ and SQ mean effects positive for every seed; seed-averaged ROI AJI+ CI above zero with p<0.05; SQ CI above zero",
        "optimized_laguerre_replication_supported": replication_supported,
        "integrity_passed": integrity_passed,
        "test_pixels_or_labels_read": False,
        "artifacts": {
            "per_seed_metrics": str(args.output_dir / "per_seed_roi_metrics.csv"),
            "per_seed_summary": str(args.output_dir / "per_seed_method_summary.csv"),
            "method_summary": str(args.output_dir / "method_summary.csv"),
            "effects": str(args.output_dir / "joint_paired_effects.csv"),
            "figure": str(figure_path),
            "figure_pdf": str(pdf_path),
        },
        "passed": integrity_passed,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print(
        "PUMA SPLIT-V2 MULTISEED LAGUERRE REPLICATION PASSED"
        if integrity_passed
        else "PUMA SPLIT-V2 MULTISEED LAGUERRE REPLICATION FAILED"
    )
    return 0 if integrity_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
