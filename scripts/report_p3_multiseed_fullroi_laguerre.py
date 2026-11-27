"""Joint three-seed replication of the locked P3 full-ROI Laguerre pipeline."""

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
PROTOCOL = "puma_p3_multiseed_fullroi_laguerre_replication_v1"
EVALUATION_PROTOCOL = "puma_p3_full_roi_laguerre_locked_v1"
SEEDS = (20261106, 20261107, 20261108)
EXPECTED_CHECKPOINT_SHA256 = {
    20261106: "615bd223ce50683fbd47df2be89416ecb6cc336660a0687b074622010f128b47",
    20261107: "83a14d42b0aa17e13f575c08a6591f4fb06e9dae6b2e51a38454a40ef2400b51",
    20261108: "db64486cd6d2c858d456658c1518551a3fb131b08f22de640726c1ccbb07e65a",
}
METHODS = [
    "overlap_voronoi", "overlap_laguerre5",
    "fullroi_voronoi", "fullroi_laguerre5",
]
METRICS = ["dice", "aji_plus", "pq", "detection_quality", "segmentation_quality"]
CONTRASTS = [
    ("fullroi_pipeline_minus_overlap_pipeline", "overlap_laguerre5", "fullroi_laguerre5"),
    ("fullroi_laguerre_minus_fullroi_voronoi", "fullroi_voronoi", "fullroi_laguerre5"),
]


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    root = storage / "runs/puma/split_v2_70_10_20/p3"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed-20261106-dir", type=Path,
        default=root / "full_roi_laguerre_locked_v1",
    )
    parser.add_argument(
        "--replication-root", type=Path,
        default=root / "multiseed_full_roi_laguerre_locked_v1",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=root / "multiseed_full_roi_laguerre_replication_v1",
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261119)
    return parser.parse_args()


def bootstrap(values: np.ndarray, repetitions: int, seed: int):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(repetitions, len(values)))
    draws = values[indices].mean(axis=1)
    return (
        float(values.mean()), float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def main() -> int:
    args = parse_args()
    if args.bootstrap_repetitions < 1000:
        raise ValueError("At least 1000 ROI bootstrap repetitions are required")
    directories = {
        20261106: args.seed_20261106_dir,
        20261107: args.replication_root / "seed20261107",
        20261108: args.replication_root / "seed20261108",
    }
    metric_frames, timing_frames = [], []
    reports = {}
    for seed, directory in directories.items():
        report = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        metrics = pd.read_csv(directory / "per_roi_metrics.csv")
        timing = pd.read_csv(directory / "per_roi_timing.csv")
        reported_seed = report.get("seed")
        seed_is_valid = reported_seed == seed or (
            seed == 20261106 and reported_seed is None
        )
        if (
            report.get("protocol") != EVALUATION_PROTOCOL
            or report.get("dataset_commit") != DATASET_COMMIT
            or report.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256[seed]
            or not seed_is_valid
            or report.get("test_pixels_or_labels_read") is not False
            or not report.get("passed")
        ):
            raise ValueError(f"Unsafe or incomplete P3 evaluation for seed {seed}")
        if set(metrics.method) != set(METHODS) or len(metrics) != 44:
            raise ValueError(f"Unexpected metric rows for seed {seed}")
        if set(timing.method) != set(METHODS) or len(timing) != 44:
            raise ValueError(f"Unexpected timing rows for seed {seed}")
        metrics.insert(0, "seed", seed)
        timing.insert(0, "seed", seed)
        metric_frames.append(metrics)
        timing_frames.append(timing)
        reports[seed] = report
    metrics = pd.concat(metric_frames, ignore_index=True)
    timing = pd.concat(timing_frames, ignore_index=True)

    per_seed_method = metrics.groupby(["seed", "method"], as_index=False)[METRICS].mean()
    per_seed_timing = timing.groupby(["seed", "method"], as_index=False).agg(
        end_to_end_compute_ms=("end_to_end_compute_ms", "mean"),
        peak_allocated_mib=("peak_allocated_mib", "max"),
    )
    effect_rows, roi_effect_frames = [], []
    for contrast_index, (contrast, before_name, after_name) in enumerate(CONTRASTS):
        for metric_index, metric in enumerate(METRICS):
            pivot = metrics.pivot(index=["seed", "image_id"], columns="method", values=metric)
            effect = (pivot[after_name] - pivot[before_name]).rename("paired_difference").reset_index()
            effect.insert(2, "contrast", contrast)
            effect.insert(3, "metric", metric)
            roi_effect_frames.append(effect)
            seed_means = effect.groupby("seed").paired_difference.mean()
            per_roi = effect.groupby("image_id").paired_difference.mean().to_numpy(float)
            mean, low, high = bootstrap(
                per_roi, args.bootstrap_repetitions,
                args.bootstrap_seed + 100 * contrast_index + metric_index,
            )
            p_value = None if np.all(per_roi == 0) else float(wilcoxon(per_roi).pvalue)
            effect_rows.append({
                "contrast": contrast, "metric": metric,
                "n_seeds": 3, "n_rois": len(per_roi),
                "paired_difference": mean, "ci_low": low, "ci_high": high,
                "wilcoxon_p_value": p_value,
                "all_seed_mean_effects_positive": bool((seed_means > 0).all()),
                "minimum_seed_mean_effect": float(seed_means.min()),
                "maximum_seed_mean_effect": float(seed_means.max()),
            })
    effects = pd.DataFrame(effect_rows)
    per_seed_roi_effects = pd.concat(roi_effect_frames, ignore_index=True)

    timing_pivot = per_seed_timing.pivot(
        index="seed", columns="method", values="end_to_end_compute_ms"
    )
    speedups = (
        timing_pivot.overlap_laguerre5 / timing_pivot.fullroi_laguerre5
    ).rename("speedup").reset_index()
    speedups["latency_reduction_fraction"] = 1.0 - 1.0 / speedups.speedup

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x = np.arange(3)
    width = 0.36
    for offset, method, label, color in [
        (-width/2, "overlap_laguerre5", "Overlap Laguerre-5", "#7A8793"),
        (width/2, "fullroi_laguerre5", "Full ROI Laguerre-5", "#009E73"),
    ]:
        values = per_seed_timing[per_seed_timing.method == method].set_index("seed").reindex(SEEDS)
        axes[0].bar(x + offset, values.end_to_end_compute_ms, width, label=label, color=color)
    axes[0].set_xticks(x, [str(seed) for seed in SEEDS], rotation=20)
    axes[0].set_ylabel("Mean end-to-end compute / ms")
    axes[0].set_title("Latency replication")
    axes[0].legend(fontsize=8)

    for axis_index, (contrast, title) in enumerate([
        ("fullroi_pipeline_minus_overlap_pipeline", "Full ROI pipeline gain"),
        ("fullroi_laguerre_minus_fullroi_voronoi", "Laguerre boundary gain"),
    ], start=1):
        subset = effects[(effects.contrast == contrast) & effects.metric.isin(["aji_plus", "segmentation_quality"])]
        axes[axis_index].bar(
            ["AJI+", "SQ"], subset.set_index("metric").loc[["aji_plus", "segmentation_quality"], "paired_difference"],
            color=["#0072B2", "#009E73"],
        )
        axes[axis_index].axhline(0, color="black", linewidth=0.8)
        axes[axis_index].set_title(title)
        axes[axis_index].set_ylabel("Three-seed paired effect")
    for axis in axes:
        axis.grid(axis="y", alpha=0.22)
    figure.suptitle("PUMA P3: full-ROI Laguerre replication across three seeds")
    figure.tight_layout()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "p3_multiseed_fullroi_laguerre.png"
    figure.savefig(figure_path, dpi=220, bbox_inches="tight")
    figure_pdf = figure_path.with_suffix(".pdf")
    figure.savefig(figure_pdf, bbox_inches="tight")
    plt.close(figure)
    metrics.to_csv(args.output_dir / "per_seed_roi_metrics.csv", index=False)
    timing.to_csv(args.output_dir / "per_seed_roi_timing.csv", index=False)
    per_seed_method.to_csv(args.output_dir / "per_seed_method_summary.csv", index=False)
    per_seed_timing.to_csv(args.output_dir / "per_seed_timing_summary.csv", index=False)
    per_seed_roi_effects.to_csv(args.output_dir / "per_seed_roi_effects.csv", index=False)
    effects.to_csv(args.output_dir / "joint_effects.csv", index=False)
    speedups.to_csv(args.output_dir / "per_seed_speedups.csv", index=False)

    effect_lookup = effects.set_index(["contrast", "metric"])
    pipeline_aji = effect_lookup.loc[("fullroi_pipeline_minus_overlap_pipeline", "aji_plus")]
    pipeline_sq = effect_lookup.loc[("fullroi_pipeline_minus_overlap_pipeline", "segmentation_quality")]
    laguerre_aji = effect_lookup.loc[("fullroi_laguerre_minus_fullroi_voronoi", "aji_plus")]
    laguerre_sq = effect_lookup.loc[("fullroi_laguerre_minus_fullroi_voronoi", "segmentation_quality")]
    simultaneous_supported = bool(
        (speedups.speedup > 1).all()
        and pipeline_aji.all_seed_mean_effects_positive and pipeline_aji.ci_low > 0
        and pipeline_sq.all_seed_mean_effects_positive and pipeline_sq.ci_low > 0
        and laguerre_aji.all_seed_mean_effects_positive and laguerre_aji.ci_low > 0
        and laguerre_sq.all_seed_mean_effects_positive and laguerre_sq.ci_low > 0
    )
    hashes = [reports[seed]["checkpoint_sha256"] for seed in SEEDS]
    integrity = bool(
        len(set(hashes)) == 3 and len(metrics) == 132 and len(timing) == 132
        and metrics.image_id.nunique() == 11
        and np.isfinite(metrics.select_dtypes(include=[np.number])).all().all()
        and np.isfinite(timing.select_dtypes(include=[np.number])).all().all()
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "dataset_commit": DATASET_COMMIT,
        "seeds": list(SEEDS),
        "checkpoint_sha256": hashes,
        "evaluation_rois": 11,
        "configuration_locked_from_seed_20261106_calibration": True,
        # pandas promotes the all-zero Dice p-values from None to NaN; round-trip
        # through its JSON writer so strict JSON receives null rather than NaN.
        "joint_effects": json.loads(effects.to_json(orient="records")),
        "per_seed_speedups": speedups.to_dict("records"),
        "minimum_speedup": float(speedups.speedup.min()),
        "mean_speedup": float(speedups.speedup.mean()),
        "simultaneous_speed_boundary_quality_replication_supported": simultaneous_supported,
        "integrity_passed": integrity,
        "sealed_test_rois": 41,
        "test_pixels_or_labels_read": False,
        "artifacts": {
            "metrics": str(args.output_dir / "per_seed_roi_metrics.csv"),
            "timing": str(args.output_dir / "per_seed_roi_timing.csv"),
            "effects": str(args.output_dir / "joint_effects.csv"),
            "speedups": str(args.output_dir / "per_seed_speedups.csv"),
            "figure": str(figure_path), "figure_pdf": str(figure_pdf),
        },
        "passed": bool(integrity and simultaneous_supported),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print(
        "P3 MULTISEED FULL-ROI LAGUERRE REPLICATION PASSED"
        if report["passed"] else "P3 MULTISEED FULL-ROI LAGUERRE REPLICATION FAILED"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
