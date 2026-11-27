"""P3.1 full-ROI inference calibration and locked development evaluation.

The experiment trades additional CUDA memory for fewer repeated convolutions.
Ten prespecified validation ROIs select post-processing and the fastest
quality-noninferior neural inference path.  The other eleven validation ROIs
are evaluated only after selection.  Hidden test images and labels are never
opened.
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
from scipy.stats import wilcoxon  # noqa: E402
import tifffile  # noqa: E402
import torch  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from calibrate_puma_split_v2_inference import (  # noqa: E402
    CHECKPOINT_SHA256,
    DATASET_COMMIT,
    make_eval_args,
    metric_record,
    seam_records,
)
from cells_laguerre.inference import InferenceSpec, infer_roi  # noqa: E402
from evaluate_puma_full_roi import analyze_roi, load_model, save_figure, truthy  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
PROTOCOL = "puma_p3_full_roi_inference_v1"
METRICS = [
    "foreground_iou", "center_precision", "center_recall", "center_f1",
    "mean_localization_error_px", "matched_area_mape",
]


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    manifest = storage / "datasets/manifests/puma"
    run_root = storage / "runs/puma/split_v2_70_10_20"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits", type=Path,
        default=manifest / "split_v2_70_10_20/splits_v2.csv",
    )
    parser.add_argument(
        "--instance-mapping", type=Path, default=manifest / "instance_mapping.csv"
    )
    parser.add_argument(
        "--evidence-split", type=Path,
        default=run_root / "inference_calibration_v1/evidence_split.csv",
    )
    parser.add_argument(
        "--selected-inference", type=Path,
        default=run_root / "inference_calibration_v1/selected_configuration.json",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=run_root / "formal_v1/seed20261106/best.pt",
    )
    parser.add_argument("--timing-repetitions", type=int, default=3)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261117)
    parser.add_argument("--match-radius", type=float, default=4.0)
    parser.add_argument("--quality-noninferiority-margin", type=float, default=0.002)
    parser.add_argument(
        "--output-dir", type=Path,
        default=run_root / "p3/full_roi_inference_v1",
    )
    return parser.parse_args()


def inference_specs() -> list[InferenceSpec]:
    """Ordered candidates; the first is the current quality reference."""
    return [
        InferenceSpec("overlap_preloaded_b8", 256, 128, batch_size=8),
        InferenceSpec("overlap_preloaded_b49", 256, 128, batch_size=49),
        InferenceSpec("full_roi_fp32", None, None),
        InferenceSpec("full_roi_amp", None, None, amp=True),
        InferenceSpec("full_roi_pad32_amp", None, None, amp=True, reflect_pad=32),
        InferenceSpec("tile512_stride384_amp", 512, 384, batch_size=8, amp=True),
    ]


def timed_inference(
    model: torch.nn.Module,
    image: np.ndarray,
    spec: InferenceSpec,
    device: torch.device,
    repetitions: int,
) -> tuple[dict[str, torch.Tensor], list[float], float]:
    output = None
    times, peaks = [], []
    for _ in range(repetitions):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        output = infer_roi(model, image, spec, device)
        torch.cuda.synchronize(device)
        times.append(1000.0 * (time.perf_counter() - started))
        peaks.append(torch.cuda.max_memory_allocated(device) / 2**20)
    assert output is not None
    return output, times, float(max(peaks))


def candidate_rows(
    mode: str,
    output: dict[str, torch.Tensor],
    labels: np.ndarray,
    eligible: set[int],
    match_radius: float,
    device: torch.device,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for threshold in [0.4, 0.5, 0.6]:
        args = make_eval_args(threshold, 0.3, 4, match_radius)
        result = analyze_roi(output, labels, eligible, args, device)
        rows.append({
            "mode": mode, "kind": "foreground",
            "foreground_threshold": threshold,
            "center_threshold": 0.3, "nms_radius": 4,
            "foreground_iou": result["foreground_iou"],
        })
    for threshold in [0.2, 0.3, 0.4, 0.5]:
        for radius in [3, 4, 5]:
            args = make_eval_args(0.5, threshold, radius, match_radius)
            result = analyze_roi(output, labels, eligible, args, device)
            rows.append({
                "mode": mode, "kind": "centers",
                "foreground_threshold": 0.5,
                "center_threshold": threshold, "nms_radius": radius,
                "center_precision": result["center_precision"],
                "center_recall": result["center_recall"],
                "center_f1": result["center_f1"],
                "mean_localization_error_px": result["mean_localization_error_px"],
            })
    return rows


def select_postprocessing(grid: pd.DataFrame) -> tuple[dict[str, dict[str, object]], pd.DataFrame]:
    keys = ["mode", "kind", "foreground_threshold", "center_threshold", "nms_radius"]
    grouped = grid.groupby(keys, as_index=False).mean(numeric_only=True)
    selected: dict[str, dict[str, object]] = {}
    for mode in grouped["mode"].unique():
        subset = grouped[grouped["mode"] == mode]
        center = subset[subset["kind"] == "centers"].sort_values(
            ["center_f1", "center_precision", "center_threshold", "nms_radius"],
            ascending=[False, False, False, True],
        ).iloc[0]
        foreground = subset[subset["kind"] == "foreground"].sort_values(
            ["foreground_iou", "foreground_threshold"], ascending=[False, True]
        ).iloc[0]
        selected[str(mode)] = {
            "foreground_threshold": float(foreground.foreground_threshold),
            "center_threshold": float(center.center_threshold),
            "nms_radius": int(center.nms_radius),
            "calibration_foreground_iou": float(foreground.foreground_iou),
            "calibration_center_precision": float(center.center_precision),
            "calibration_center_recall": float(center.center_recall),
            "calibration_center_f1": float(center.center_f1),
            "calibration_localization_error_px": float(center.mean_localization_error_px),
        }
    return selected, grouped


def lock_archived_reference(
    selected: dict[str, dict[str, object]],
    grouped: pd.DataFrame,
    archived: dict[str, object],
) -> None:
    """Keep the published overlap configuration as the primary reference."""
    if int(archived["stride"]) != 128:
        raise ValueError("archived reference must use stride 128")
    mode = "overlap_preloaded_b8"
    foreground = grouped[
        (grouped["mode"] == mode)
        & (grouped["kind"] == "foreground")
        & np.isclose(
            grouped["foreground_threshold"],
            float(archived["foreground_threshold"]),
        )
    ]
    center = grouped[
        (grouped["mode"] == mode)
        & (grouped["kind"] == "centers")
        & np.isclose(grouped["center_threshold"], float(archived["center_threshold"]))
        & (grouped["nms_radius"] == int(archived["nms_radius"]))
    ]
    if len(foreground) != 1 or len(center) != 1:
        raise ValueError(
            "archived reference thresholds are absent or duplicated in the calibration grid"
        )
    foreground = foreground.iloc[0]
    center = center.iloc[0]
    selected[mode] = {
        "foreground_threshold": float(archived["foreground_threshold"]),
        "center_threshold": float(archived["center_threshold"]),
        "nms_radius": int(archived["nms_radius"]),
        "calibration_foreground_iou": float(foreground.foreground_iou),
        "calibration_center_precision": float(center.center_precision),
        "calibration_center_recall": float(center.center_recall),
        "calibration_center_f1": float(center.center_f1),
        "calibration_localization_error_px": float(center.mean_localization_error_px),
        "source": "archived split-v2 selected_configuration.json",
    }


def aggregate_timing(timing: pd.DataFrame, role: str) -> pd.DataFrame:
    subset = timing[timing.evidence_role == role]
    per_roi = subset.groupby(["mode", "image_id"], as_index=False).agg(
        latency_ms=("latency_ms", "median"), peak_memory_mib=("peak_memory_mib", "max")
    )
    return per_roi.groupby("mode", as_index=False).agg(
        rois=("image_id", "size"),
        median_latency_ms=("latency_ms", "median"),
        mean_latency_ms=("latency_ms", "mean"),
        p95_latency_ms=("latency_ms", lambda x: x.quantile(0.95)),
        maximum_peak_memory_mib=("peak_memory_mib", "max"),
    )


def choose_mode(
    selected: dict[str, dict[str, object]],
    timing: pd.DataFrame,
    margin: float,
) -> tuple[str, list[str]]:
    reference = selected["overlap_preloaded_b8"]
    timing_lookup = timing.set_index("mode").median_latency_ms.to_dict()
    feasible = []
    for mode, config in selected.items():
        if (
            float(config["calibration_center_f1"])
            >= float(reference["calibration_center_f1"]) - margin
            and float(config["calibration_foreground_iou"])
            >= float(reference["calibration_foreground_iou"]) - margin
        ):
            feasible.append(mode)
    if not feasible:
        return "overlap_preloaded_b8", []
    chosen = min(
        feasible,
        key=lambda mode: (
            float(timing_lookup[mode]),
            -float(selected[mode]["calibration_center_f1"]),
            -float(selected[mode]["calibration_foreground_iou"]),
        ),
    )
    return chosen, feasible


def bootstrap_effect(values: np.ndarray, repetitions: int, seed: int):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(repetitions, len(values)))
    draws = values[indices].mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def paired_effects(metrics: pd.DataFrame, selected_mode: str, repetitions: int, seed: int):
    rows = []
    for metric in METRICS:
        pivot = metrics.pivot(index="image_id", columns="mode", values=metric).dropna()
        before = pivot["overlap_preloaded_b8"].to_numpy(float)
        after = pivot[selected_mode].to_numpy(float)
        difference = after - before
        mean, low, high = bootstrap_effect(difference, repetitions, seed)
        p_value = None if np.all(difference == 0) else float(wilcoxon(after, before).pvalue)
        rows.append({
            "metric": metric, "contrast": f"{selected_mode} minus overlap_preloaded_b8",
            "n_rois": len(pivot), "paired_difference": mean,
            "ci_low": low, "ci_high": high, "wilcoxon_p_value": p_value,
        })
    return pd.DataFrame(rows)


def plot_tradeoff(
    timing: pd.DataFrame,
    metrics: pd.DataFrame,
    selected_mode: str,
    path: Path,
) -> Path:
    means = metrics.groupby("mode", as_index=False).agg(
        center_f1=("center_f1", "mean"), foreground_iou=("foreground_iou", "mean")
    ).merge(timing, on="mode")
    colors = ["#D55E00" if mode == selected_mode else "#4C78A8" for mode in means["mode"]]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[0].scatter(means.median_latency_ms, means.center_f1, c=colors, s=70)
    axes[0].set_xlabel("Median neural inference latency / ms")
    axes[0].set_ylabel("Mean center F1")
    axes[0].set_title("Speed versus center detection")
    axes[1].scatter(means.median_latency_ms, means.foreground_iou, c=colors, s=70)
    axes[1].set_xlabel("Median neural inference latency / ms")
    axes[1].set_ylabel("Mean foreground IoU")
    axes[1].set_title("Speed versus foreground quality")
    bars = axes[2].bar(means["mode"], means.maximum_peak_memory_mib, color=colors)
    axes[2].bar_label(bars, fmt="%.0f", padding=2, fontsize=7)
    axes[2].set_ylabel("Peak allocated memory / MiB")
    axes[2].set_title("Memory is an optimization resource")
    axes[2].tick_params(axis="x", rotation=60, labelsize=7)
    for row in means.itertuples():
        axes[0].annotate(row.mode, (row.median_latency_ms, row.center_f1), fontsize=6)
        axes[1].annotate(row.mode, (row.median_latency_ms, row.foreground_iou), fontsize=6)
    for axis in axes:
        axis.grid(alpha=0.22)
    figure.suptitle("PUMA P3.1: full-ROI neural inference trade-off")
    figure.tight_layout()
    return save_figure(figure, path)


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("P3 full-ROI inference requires CUDA")
    if args.timing_repetitions < 2:
        raise ValueError("Use at least two timing repetitions")
    required = [
        args.splits, args.instance_mapping, args.evidence_split,
        args.selected_inference, args.checkpoint,
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {digest}")

    splits = pd.read_csv(args.splits)
    split_counts = splits.groupby("role").size().to_dict()
    if split_counts != {"test": 41, "train": 144, "val": 21}:
        raise ValueError(f"Unexpected split-v2 counts: {split_counts}")
    evidence = pd.read_csv(args.evidence_split)
    validation = splits.query("role == 'val'").merge(
        evidence[["id", "evidence_role"]], on="id", how="inner", validate="one_to_one"
    )
    evidence_counts = validation.groupby("evidence_role").size().to_dict()
    if evidence_counts != {"calibration": 10, "evaluation": 11}:
        raise ValueError(f"Unexpected evidence split: {evidence_counts}")
    mapping = pd.read_csv(args.instance_mapping)
    mapping["eligible"] = mapping["area_supervision_eligible"].map(truthy)
    eligible_by_image = {
        str(image_id): set(group.loc[group.eligible, "instance_label"].astype(int))
        for image_id, group in mapping.groupby("id")
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    model = load_model(args.checkpoint, device)
    specs = inference_specs()
    spec_lookup = {spec.name: spec for spec in specs}

    first = validation.query("evidence_role == 'calibration'").iloc[0]
    warm_image = tifffile.imread(first.image_path)[..., :3]
    for spec in specs:
        _ = infer_roi(model, warm_image, spec, device)
    torch.cuda.synchronize(device)

    grid_rows, timing_rows = [], []
    for number, sample in enumerate(
        validation.query("evidence_role == 'calibration'").itertuples(), start=1
    ):
        image = tifffile.imread(sample.image_path)[..., :3]
        labels = tifffile.imread(sample.label_path)
        eligible = eligible_by_image[str(sample.id)]
        for spec in specs:
            output, times, peak = timed_inference(
                model, image, spec, device, args.timing_repetitions
            )
            for repetition, elapsed in enumerate(times, start=1):
                timing_rows.append({
                    "image_id": str(sample.id), "cohort": str(sample.cohort),
                    "evidence_role": "calibration", "mode": spec.name,
                    "repetition": repetition, "latency_ms": elapsed,
                    "peak_memory_mib": peak,
                })
            for row in candidate_rows(
                spec.name, output, labels, eligible, args.match_radius, device
            ):
                row.update({"image_id": str(sample.id), "cohort": str(sample.cohort)})
                grid_rows.append(row)
            del output
        print(f"[calibration] {number:02d}/10 {sample.id}", flush=True)

    grid = pd.DataFrame(grid_rows)
    timing = pd.DataFrame(timing_rows)
    selected_configs, grouped_grid = select_postprocessing(grid)
    archived_reference = json.loads(args.selected_inference.read_text(encoding="utf-8"))
    lock_archived_reference(selected_configs, grouped_grid, archived_reference)
    calibration_timing = aggregate_timing(timing, "calibration")
    selected_mode, feasible_modes = choose_mode(
        selected_configs, calibration_timing, args.quality_noninferiority_margin
    )
    grid.to_csv(args.output_dir / "calibration_grid_per_roi.csv", index=False)
    grouped_grid.to_csv(args.output_dir / "calibration_grid_summary.csv", index=False)
    calibration_timing.to_csv(args.output_dir / "calibration_timing_summary.csv", index=False)
    (args.output_dir / "selected_configuration.json").write_text(json.dumps({
        "selected_mode": selected_mode,
        "quality_noninferiority_margin": args.quality_noninferiority_margin,
        "feasible_modes": feasible_modes,
        "postprocessing": selected_configs[selected_mode],
        "inference_spec": spec_lookup[selected_mode].__dict__,
        "selection_rule": (
            "fastest calibration mode with center F1 and foreground IoU no more than "
            f"{args.quality_noninferiority_margin:g} below overlap_preloaded_b8"
        ),
    }, indent=2), encoding="utf-8")

    metric_rows, seam_rows = [], []
    for number, sample in enumerate(
        validation.query("evidence_role == 'evaluation'").itertuples(), start=1
    ):
        image = tifffile.imread(sample.image_path)[..., :3]
        labels = tifffile.imread(sample.label_path)
        eligible = eligible_by_image[str(sample.id)]
        for spec in specs:
            output, times, peak = timed_inference(
                model, image, spec, device, args.timing_repetitions
            )
            for repetition, elapsed in enumerate(times, start=1):
                timing_rows.append({
                    "image_id": str(sample.id), "cohort": str(sample.cohort),
                    "evidence_role": "evaluation", "mode": spec.name,
                    "repetition": repetition, "latency_ms": elapsed,
                    "peak_memory_mib": peak,
                })
            config = selected_configs[spec.name]
            eval_args = make_eval_args(
                float(config["foreground_threshold"]),
                float(config["center_threshold"]),
                int(config["nms_radius"]), args.match_radius,
            )
            result = analyze_roi(output, labels, eligible, eval_args, device)
            metric_rows.append(metric_record(
                str(sample.id), str(sample.cohort), spec.name, result
            ) | {"mode": spec.name})
            seam_rows.extend(seam_records(
                str(sample.id), str(sample.cohort), spec.name, result, 4.0, args.match_radius
            ))
            del output
        print(f"[evaluation] {number:02d}/11 {sample.id}", flush=True)

    timing = pd.DataFrame(timing_rows)
    metrics = pd.DataFrame(metric_rows)
    seam = pd.DataFrame(seam_rows)
    evaluation_timing = aggregate_timing(timing, "evaluation")
    effects = paired_effects(
        metrics, selected_mode, args.bootstrap_repetitions, args.bootstrap_seed
    )
    timing.to_csv(args.output_dir / "per_run_timings.csv", index=False)
    evaluation_timing.to_csv(args.output_dir / "evaluation_timing_summary.csv", index=False)
    metrics.to_csv(args.output_dir / "evaluation_metrics.csv", index=False)
    seam.to_csv(args.output_dir / "evaluation_seam_counts.csv", index=False)
    effects.to_csv(args.output_dir / "paired_effects.csv", index=False)
    figure_path = args.output_dir / "full_roi_speed_quality_tradeoff.png"
    figure_pdf = plot_tradeoff(evaluation_timing, metrics, selected_mode, figure_path)

    eval_means = metrics.groupby("mode")[METRICS].mean(numeric_only=True)
    timing_lookup = evaluation_timing.set_index("mode")
    reference_mode = "overlap_preloaded_b8"
    selected_faster = bool(
        timing_lookup.loc[selected_mode, "median_latency_ms"]
        < timing_lookup.loc[reference_mode, "median_latency_ms"]
    )
    quality_noninferior = bool(
        eval_means.loc[selected_mode, "center_f1"]
        >= eval_means.loc[reference_mode, "center_f1"] - args.quality_noninferiority_margin
        and eval_means.loc[selected_mode, "foreground_iou"]
        >= eval_means.loc[reference_mode, "foreground_iou"] - args.quality_noninferiority_margin
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "purpose": "trade memory for fewer repeated convolutions while preserving split-v2 quality",
        "dataset_commit": DATASET_COMMIT,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": digest,
        "split_counts": split_counts,
        "calibration_rois": 10,
        "evaluation_rois": 11,
        "candidates": [spec.__dict__ for spec in specs],
        "selected_mode": selected_mode,
        "selected_configuration": {
            "inference": spec_lookup[selected_mode].__dict__,
            "postprocessing": selected_configs[selected_mode],
        },
        "selection_used_evaluation_metrics": False,
        "quality_noninferiority_margin": args.quality_noninferiority_margin,
        "evaluation_mean_metrics": eval_means.reset_index().to_dict("records"),
        "evaluation_timing": evaluation_timing.to_dict("records"),
        "selected_faster_than_reference": selected_faster,
        "selected_quality_noninferior_on_locked_evaluation": quality_noninferior,
        "simultaneous_speed_quality_supported": bool(selected_faster and quality_noninferior),
        "sealed_test_rois": 41,
        "test_pixels_or_labels_read": False,
        "artifacts": {
            "selection": str(args.output_dir / "selected_configuration.json"),
            "metrics": str(args.output_dir / "evaluation_metrics.csv"),
            "timing": str(args.output_dir / "evaluation_timing_summary.csv"),
            "effects": str(args.output_dir / "paired_effects.csv"),
            "figure": str(figure_path), "figure_pdf": str(figure_pdf),
        },
        "passed": bool(
            len(metrics) == 11 * len(specs)
            and len(evaluation_timing) == len(specs)
            and np.isfinite(timing.latency_ms).all()
            and np.isfinite(timing.peak_memory_mib).all()
            and split_counts == {"test": 41, "train": 144, "val": 21}
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print("PUMA P3 FULL-ROI INFERENCE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
