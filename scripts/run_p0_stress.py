"""Stress the P0 geometry reference with centre and capacity errors."""

from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cells_laguerre.geometry import (  # noqa: E402
    balanced_sinkhorn,
    power_assignment,
    squared_distance_cost,
    voronoi_assignment,
)


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
SEED = 20261021


def scores(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    ious = []
    for label in (0, 1):
        truth_mask = truth == label
        prediction_mask = prediction == label
        union = np.count_nonzero(truth_mask | prediction_mask)
        ious.append(np.count_nonzero(truth_mask & prediction_mask) / max(union, 1))
    return {
        "pixel_accuracy": float(np.mean(truth == prediction)),
        "mean_iou": float(np.mean(ious)),
        "large_iou": float(ious[0]),
        "small_iou": float(ious[1]),
    }


def sinkhorn_hard(
    points: np.ndarray, centers: np.ndarray, capacities: np.ndarray
) -> tuple[np.ndarray, dict[str, float | int]]:
    plan, diagnostics = balanced_sinkhorn(
        squared_distance_cost(points, centers),
        capacities,
        epsilon=20.0,
        iterations=4000,
        tolerance=1e-7,
    )
    return np.argmax(plan, axis=1), diagnostics


def append_record(
    records: list[dict[str, object]],
    stress: str,
    level: float,
    trial: int,
    method: str,
    truth: np.ndarray,
    prediction: np.ndarray,
    diagnostics: dict[str, float | int] | None = None,
) -> None:
    record: dict[str, object] = {
        "stress": stress,
        "level": level,
        "trial": trial,
        "method": method,
        **scores(truth, prediction),
    }
    if diagnostics:
        record.update({
            "sinkhorn_iterations": diagnostics["iterations"],
            "sinkhorn_row_error": diagnostics["row_max_abs_error"],
            "sinkhorn_capacity_error": diagnostics["capacity_max_abs_error"],
        })
    records.append(record)


def aggregate(records: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, float, str], list[dict[str, object]]] = {}
    for row in records:
        key = (str(row["stress"]), float(row["level"]), str(row["method"]))
        groups.setdefault(key, []).append(row)
    output = []
    for (stress, level, method), rows in sorted(groups.items()):
        output.append({
            "stress": stress,
            "level": level,
            "method": method,
            "trials": len(rows),
            "mean_pixel_accuracy": float(np.mean([row["pixel_accuracy"] for row in rows])),
            "mean_iou": float(np.mean([row["mean_iou"] for row in rows])),
            "mean_small_iou": float(np.mean([row["small_iou"] for row in rows])),
            "std_small_iou": float(np.std([row["small_iou"] for row in rows])),
        })
    return output


def save_plot(path: Path, summary: list[dict[str, object]]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, stress, xlabel in [
        (axes[0], "center_noise_px", "centre noise σ [px]"),
        (axes[1], "capacity_log_noise", "capacity log-noise σ"),
    ]:
        methods = sorted({row["method"] for row in summary if row["stress"] == stress})
        for method in methods:
            rows = [
                row for row in summary if row["stress"] == stress and row["method"] == method
            ]
            rows.sort(key=lambda row: float(row["level"]))
            x = [row["level"] for row in rows]
            y = [row["mean_small_iou"] for row in rows]
            error = [row["std_small_iou"] for row in rows]
            axis.errorbar(x, y, yerr=error, marker="o", capsize=3, label=method)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("small-cell IoU")
        axis.set_ylim(0, 1.03)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    axes[0].set_title("Sensitivity to predicted centres")
    axes[1].set_title("Sensitivity to predicted capacities")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    output_dir = storage / "runs/p0/geometry_stress_v1"
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    height, width = 72, 108
    yy, xx = np.mgrid[0:height, 0:width]
    centers = np.array([[36.0, 38.0], [36.0, 70.0]])
    radii = np.array([23.0, 14.0])
    all_points = np.stack([yy.ravel(), xx.ravel()], axis=1)
    distance = squared_distance_cost(all_points, centers).reshape(height, width, 2)
    union = (distance[..., 0] <= radii[0] ** 2) | (distance[..., 1] <= radii[1] ** 2)
    points = np.stack([yy[union], xx[union]], axis=1)
    truth = power_assignment(points, centers, radii**2)
    true_capacities = np.bincount(truth, minlength=2).astype(float)
    records: list[dict[str, object]] = []

    for noise in [0.0, 1.0, 2.0, 4.0, 8.0]:
        for trial in range(4):
            noisy_centers = centers + rng.normal(0.0, noise, size=centers.shape)
            append_record(
                records, "center_noise_px", noise, trial, "voronoi",
                truth, voronoi_assignment(points, noisy_centers),
            )
            append_record(
                records, "center_noise_px", noise, trial, "power_true_area",
                truth, power_assignment(points, noisy_centers, radii**2),
            )
            prediction, diagnostics = sinkhorn_hard(points, noisy_centers, true_capacities)
            append_record(
                records, "center_noise_px", noise, trial, "balanced_ot_true_capacity",
                truth, prediction, diagnostics,
            )

    for noise in [0.0, 0.1, 0.25, 0.5]:
        for trial in range(4):
            multiplier = np.exp(rng.normal(0.0, noise, size=2))
            noisy_weights = radii**2 * multiplier
            noisy_capacities = true_capacities * multiplier
            noisy_capacities *= len(points) / noisy_capacities.sum()
            append_record(
                records, "capacity_log_noise", noise, trial, "power_noisy_area",
                truth, power_assignment(points, centers, noisy_weights),
            )
            prediction, diagnostics = sinkhorn_hard(points, centers, noisy_capacities)
            append_record(
                records, "capacity_log_noise", noise, trial, "balanced_ot_noisy_capacity",
                truth, prediction, diagnostics,
            )

    local_points = points[points[:, 1] < 60]
    infeasible_window_rejected = False
    try:
        balanced_sinkhorn(
            squared_distance_cost(local_points, centers), true_capacities, epsilon=20.0
        )
    except ValueError:
        infeasible_window_rejected = True

    summary = aggregate(records)
    with (output_dir / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        trial_fields = list(dict.fromkeys(key for row in records for key in row))
        writer = csv.DictWriter(stream, fieldnames=trial_fields)
        writer.writeheader()
        writer.writerows(records)
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    save_plot(output_dir / "stress_curves.png", summary)

    exact = {
        (row["stress"], row["method"]): row
        for row in summary if float(row["level"]) == 0.0
    }
    passed = (
        np.isclose(
            exact[("center_noise_px", "power_true_area")]["mean_small_iou"], 1.0
        )
        and np.isclose(
            exact[("center_noise_px", "balanced_ot_true_capacity")]["mean_small_iou"],
            1.0,
        )
        and infeasible_window_rejected
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "p0_geometry_stress_v1",
        "seed": SEED,
        "trials_per_level": 4,
        "true_capacities": true_capacities.tolist(),
        "summary": summary,
        "infeasible_local_window_rejected": infeasible_window_rejected,
        "interpretation_rule": "robustness curves are descriptive; no method is assumed to dominate under every error",
        "passed": passed,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Figure: {output_dir / 'stress_curves.png'}")
    print("P0 GEOMETRY STRESS PASSED" if passed else "P0 GEOMETRY STRESS FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
