"""Calibrate Laguerre capacity strength under the canonical PUMA split-v2.

Only the ten validation ROIs already assigned to post-processing calibration
are used for selection.  The other eleven validation ROIs and all forty-one
test ROIs remain unopened by this script.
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
)
from cells_laguerre.evaluation import evaluate_instances  # noqa: E402
from evaluate_puma_full_roi import load_model, save_figure  # noqa: E402
from run_p2_predicted_centers_smoke import extract_peaks  # noqa: E402
from run_p2_puma_reconstruction_pilot import (  # noqa: E402
    LOG_AREA_MEAN,
    LOG_AREA_SCALE,
    assign_foreground,
)
from run_p2_puma_relaxed_reconstruction_pilot import relaxed_dual  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
PROTOCOL = "puma_split_v2_laguerre_calibration_v1"
PENALTIES = [1.0, 3.0, 10.0, 30.0]
DUAL_SCALES = [0.25, 0.5, 0.75, 1.0]
METRICS = ["dice", "aji_plus", "pq", "detection_quality", "segmentation_quality"]


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    manifest = storage / "datasets/manifests/puma"
    run_root = storage / "runs/puma/split_v2_70_10_20"
    calibration = run_root / "inference_calibration_v1"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits", type=Path,
        default=manifest / "split_v2_70_10_20/splits_v2.csv",
    )
    parser.add_argument(
        "--evidence-split", type=Path,
        default=calibration / "evidence_split.csv",
    )
    parser.add_argument(
        "--selected-inference", type=Path,
        default=calibration / "selected_configuration.json",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=run_root / "formal_v1/seed20261106/best.pt",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--transport-stride", type=int, default=8)
    parser.add_argument("--transport-epsilon", type=float, default=4.0)
    parser.add_argument("--transport-iterations", type=int, default=200)
    parser.add_argument("--assignment-chunk-size", type=int, default=8192)
    parser.add_argument(
        "--output-dir", type=Path,
        default=run_root / "laguerre_calibration_v1",
    )
    return parser.parse_args()


def method_name(penalty: float, scale: float) -> str:
    if scale == 0:
        return "voronoi_alpha_0"
    return f"laguerre_tau_{penalty:g}_alpha_{scale:.2f}".replace(".", "p")


def prepare_geometry(
    output: dict[str, torch.Tensor], config: dict[str, object]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    foreground = (
        torch.sigmoid(output["foreground"]) >= float(config["foreground_threshold"])
    )
    centers = extract_peaks(
        torch.sigmoid(output["center"]),
        float(config["center_threshold"]),
        int(config["nms_radius"]),
    )
    if len(centers) == 0 or not bool(foreground.any()):
        raise RuntimeError("Calibration ROI has empty foreground or no predicted centres")
    indices = centers.round().long()
    normalized = output["log_area_normalized"][indices[:, 0], indices[:, 1]]
    areas = torch.exp(normalized * LOG_AREA_SCALE + LOG_AREA_MEAN).clamp(4.0, 8192.0)
    return foreground, centers, areas


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    return metrics.groupby(
        ["method", "capacity_penalty", "dual_scale"], as_index=False
    )[METRICS].mean()


def choose_configuration(summary: pd.DataFrame) -> dict[str, object]:
    baseline = summary.loc[summary["dual_scale"] == 0].iloc[0]
    positive = summary.loc[
        (summary["dual_scale"] > 0) & (summary["pq"] >= float(baseline["pq"]))
    ].copy()
    feasible = not positive.empty
    if feasible:
        ordered = positive.sort_values(
            [
                "aji_plus", "pq", "segmentation_quality",
                "dual_scale", "capacity_penalty",
            ],
            ascending=[False, False, False, True, True],
        )
        chosen = ordered.iloc[0]
        penalty = float(chosen["capacity_penalty"])
        scale = float(chosen["dual_scale"])
    else:
        penalty = 0.0
        scale = 0.0
        chosen = baseline
    return {
        "capacity_penalty": penalty,
        "dual_scale": scale,
        "transport_stride": 8,
        "transport_epsilon": 4.0,
        "transport_iterations": 200,
        "selection_rule": (
            "highest calibration mean AJI+ among positive Laguerre settings with "
            "mean PQ not below Voronoi; PQ, SQ, smaller alpha, then smaller penalty "
            "are tie-breakers; otherwise retain Voronoi"
        ),
        "voronoi_mean_pq": float(baseline["pq"]),
        "positive_laguerre_feasible": feasible,
        "selected_calibration_means": {
            metric: float(chosen[metric]) for metric in METRICS
        },
    }


def plot_calibration(summary: pd.DataFrame, selected: dict[str, object], path: Path) -> Path:
    baseline = summary.loc[summary.dual_scale == 0].iloc[0]
    positive = summary.loc[summary.dual_scale > 0].copy()
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for penalty, group in positive.groupby("capacity_penalty", sort=True):
        ordered = group.sort_values("dual_scale")
        axes[0].plot(
            ordered.dual_scale, ordered.aji_plus,
            marker="o", label=f"tau={penalty:g}",
        )
        axes[1].plot(ordered.dual_scale, ordered.pq, marker="o")
    axes[0].axhline(float(baseline.aji_plus), color="black", linestyle="--", label="Voronoi")
    axes[1].axhline(float(baseline.pq), color="black", linestyle="--", label="Voronoi")
    axes[0].set_title("Calibration AJI+")
    axes[1].set_title("Calibration PQ")
    axes[0].set_ylabel("Mean complete-ROI score")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)

    pivot = positive.pivot(index="capacity_penalty", columns="dual_scale", values="aji_plus")
    gain = pivot - float(baseline.aji_plus)
    image = axes[2].imshow(gain.to_numpy(), cmap="RdYlGn", aspect="auto")
    axes[2].set_xticks(np.arange(len(gain.columns)), [f"{value:g}" for value in gain.columns])
    axes[2].set_yticks(np.arange(len(gain.index)), [f"{value:g}" for value in gain.index])
    axes[2].set_xlabel("Dual scale alpha")
    axes[2].set_ylabel("Capacity penalty tau")
    axes[2].set_title("AJI+ gain over Voronoi")
    for row in range(gain.shape[0]):
        for column in range(gain.shape[1]):
            axes[2].text(
                column, row, f"{gain.iloc[row, column]:+.3f}",
                ha="center", va="center", fontsize=8,
            )
    figure.colorbar(image, ax=axes[2], fraction=0.046, pad=0.04)
    for axis in axes[:2]:
        axis.set_xlabel("Dual scale alpha")
        axis.grid(alpha=0.25)
    figure.suptitle(
        "PUMA split-v2 Laguerre calibration | "
        f"selected tau={selected['capacity_penalty']:g}, alpha={selected['dual_scale']:g}"
    )
    figure.tight_layout()
    return save_figure(figure, path)


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PUMA split-v2 Laguerre calibration requires CUDA")
    if (
        args.transport_stride != 8
        or args.transport_epsilon != 4.0
        or args.transport_iterations != 200
    ):
        raise ValueError("Reference transport discretization changed")
    required = [
        args.splits, args.evidence_split, args.selected_inference, args.checkpoint,
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {digest}")

    inference = json.loads(args.selected_inference.read_text(encoding="utf-8"))
    expected_inference = {
        "stride": 128,
        "foreground_threshold": 0.5,
        "center_threshold": 0.3,
        "nms_radius": 4,
    }
    for key, value in expected_inference.items():
        if inference.get(key) != value:
            raise ValueError(f"Frozen inference mismatch for {key}: {inference.get(key)}")

    splits = pd.read_csv(args.splits)
    split_counts = splits.groupby("role").size().to_dict()
    if split_counts != {"test": 41, "train": 144, "val": 21}:
        raise ValueError(f"Unexpected split-v2 counts: {split_counts}")
    evidence = pd.read_csv(args.evidence_split)
    calibration_ids = set(
        evidence.loc[evidence.evidence_role == "calibration", "id"].astype(str)
    )
    evaluation_ids = set(
        evidence.loc[evidence.evidence_role == "evaluation", "id"].astype(str)
    )
    calibration = splits.loc[
        (splits.role == "val") & splits.id.astype(str).isin(calibration_ids)
    ].sort_values("id").reset_index(drop=True)
    if (
        len(calibration) != 10
        or calibration_ids & evaluation_ids
        or set(calibration.cohort.value_counts().to_dict().values()) != {5}
    ):
        raise RuntimeError("Expected disjoint 5+5 cohort-stratified calibration ROIs")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    model = load_model(args.checkpoint, device)
    metric_rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []
    for number, sample in enumerate(calibration.itertuples(), start=1):
        image = tifffile.imread(sample.image_path)[..., :3]
        truth = tifffile.imread(sample.label_path).astype(np.int32, copy=False)
        output = infer_full_roi(
            model, image, int(inference["stride"]), args.batch_size, device
        )
        foreground, centers, areas = prepare_geometry(output, inference)
        foreground_pixels = int(foreground.sum())
        voronoi = assign_foreground(
            foreground, centers, coordinate_scale=1.0,
            additive_score=None, chunk_size=args.assignment_chunk_size,
        )
        metric_rows.append({
            "image_id": sample.id,
            "cohort": sample.cohort,
            "method": method_name(0.0, 0.0),
            "capacity_penalty": 0.0,
            "dual_scale": 0.0,
            **evaluate_instances(truth, voronoi),
        })

        stride = args.transport_stride
        points = torch.nonzero(foreground[::stride, ::stride], as_tuple=False).float()
        cost = torch.cdist(points, centers / stride).square()
        capacities = (areas / (stride ** 2)).clamp_min(0.05)
        for penalty in PENALTIES:
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            log_v, diagnostics = relaxed_dual(
                cost, capacities, args.transport_epsilon,
                penalty, args.transport_iterations,
            )
            torch.cuda.synchronize(device)
            dual_seconds = time.perf_counter() - started
            diagnostic_rows.append({
                "image_id": sample.id,
                "cohort": sample.cohort,
                "capacity_penalty": penalty,
                "predicted_centers": len(centers),
                "foreground_pixels": foreground_pixels,
                "raw_capacity_sum_ratio": float(areas.sum() / foreground_pixels),
                "transport_points": len(points),
                "dual_seconds": dual_seconds,
                **diagnostics,
            })
            for scale in DUAL_SCALES:
                torch.cuda.synchronize(device)
                assignment_started = time.perf_counter()
                prediction = assign_foreground(
                    foreground, centers, coordinate_scale=float(stride),
                    additive_score=args.transport_epsilon * log_v * scale,
                    chunk_size=args.assignment_chunk_size,
                )
                torch.cuda.synchronize(device)
                assignment_seconds = time.perf_counter() - assignment_started
                metric_rows.append({
                    "image_id": sample.id,
                    "cohort": sample.cohort,
                    "method": method_name(penalty, scale),
                    "capacity_penalty": penalty,
                    "dual_scale": scale,
                    "dual_seconds": dual_seconds,
                    "assignment_seconds": assignment_seconds,
                    **evaluate_instances(truth, prediction),
                })
        print(f"[laguerre-calibration] {number:02d}/10 {sample.id}", flush=True)

    metrics = pd.DataFrame(metric_rows)
    diagnostics = pd.DataFrame(diagnostic_rows)
    summary = summarize(metrics)
    selected = choose_configuration(summary)
    metrics.to_csv(args.output_dir / "calibration_per_roi.csv", index=False)
    diagnostics.to_csv(args.output_dir / "transport_diagnostics.csv", index=False)
    summary.to_csv(args.output_dir / "calibration_grid.csv", index=False)
    selected_path = args.output_dir / "selected_laguerre_configuration.json"
    selected_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    figure = args.output_dir / "laguerre_calibration_tradeoff.png"
    figure_pdf = plot_calibration(summary, selected, figure)

    numeric_finite = bool(
        np.isfinite(metrics.select_dtypes(include=[np.number]).dropna().to_numpy()).all()
        and np.isfinite(diagnostics.select_dtypes(include=[np.number]).to_numpy()).all()
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "dataset_commit": DATASET_COMMIT,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": digest,
        "inference_configuration": inference,
        "calibration_rois": len(calibration),
        "calibration_cohort_counts": calibration.groupby("cohort").size().to_dict(),
        "evaluation_rois_read": False,
        "sealed_test_rois": 41,
        "test_pixels_or_labels_read": False,
        "capacity_penalties": PENALTIES,
        "dual_scales": [0.0, *DUAL_SCALES],
        "selected": selected,
        "development_evidence_limitation": (
            "The checkpoint was selected using all 21 validation ROIs; the 10/11 "
            "partition isolates geometry calibration, not model selection."
        ),
        "artifacts": {
            "per_roi_metrics": str(args.output_dir / "calibration_per_roi.csv"),
            "grid": str(args.output_dir / "calibration_grid.csv"),
            "transport_diagnostics": str(args.output_dir / "transport_diagnostics.csv"),
            "selected_configuration": str(selected_path),
            "figure": str(figure),
            "figure_pdf": str(figure_pdf),
        },
        "passed": bool(
            len(metrics) == 10 * (1 + len(PENALTIES) * len(DUAL_SCALES))
            and len(diagnostics) == 10 * len(PENALTIES)
            and set(metrics.image_id.astype(str)) == calibration_ids
            and not (set(metrics.image_id.astype(str)) & evaluation_ids)
            and numeric_finite
            and digest == CHECKPOINT_SHA256
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print(
        "PUMA SPLIT-V2 LAGUERRE CALIBRATION PASSED"
        if report["passed"]
        else "PUMA SPLIT-V2 LAGUERRE CALIBRATION FAILED"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
