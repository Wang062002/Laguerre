"""Expose failure modes that the trainable model must handle after P0."""

from __future__ import annotations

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
    target_relaxed_sinkhorn,
    voronoi_assignment,
)


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def label_iou(truth: np.ndarray, prediction: np.ndarray, label: int) -> float:
    truth_mask = truth == label
    prediction_mask = prediction == label
    union = np.count_nonzero(truth_mask | prediction_mask)
    return float(np.count_nonzero(truth_mask & prediction_mask) / max(union, 1))


def main() -> int:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    output_dir = storage / "runs/p0/geometry_edge_cases_v1"
    output_dir.mkdir(parents=True, exist_ok=True)

    height, width = 88, 132
    yy, xx = np.mgrid[0:height, 0:width]
    points_all = np.stack([yy.ravel(), xx.ravel()], axis=1)

    # Three unequal nuclei form the reference scene.
    centers = np.array([[44.0, 30.0], [44.0, 66.0], [44.0, 101.0]])
    radii = np.array([22.0, 12.0, 18.0])
    distance = squared_distance_cost(points_all, centers).reshape(height, width, 3)
    foreground = np.any(distance <= radii[None, None, :] ** 2, axis=2)
    points = np.stack([yy[foreground], xx[foreground]], axis=1)
    truth = power_assignment(points, centers, radii**2)
    capacities = np.bincount(truth, minlength=3).astype(float)

    # Missing-centre case: no assignment method can recover an instance that
    # has no candidate centre.  Labels are mapped back to the original IDs.
    kept = np.array([0, 2])
    missing_prediction = kept[voronoi_assignment(points, centers[kept])]
    missing_iou = label_iou(truth, missing_prediction, 1)

    # Duplicate-centre case: balanced capacities force both duplicate queries
    # to own pixels, whereas a hard nearest-centre tie leaves one duplicate empty.
    duplicate_centers = np.vstack([centers, centers[1] + np.array([0.0, 0.5])])
    duplicate_capacities = np.array(
        [capacities[0], capacities[1] / 2, capacities[2], capacities[1] / 2]
    )
    duplicate_voronoi = voronoi_assignment(points, duplicate_centers)
    duplicate_plan, duplicate_diag = balanced_sinkhorn(
        squared_distance_cost(points, duplicate_centers),
        duplicate_capacities,
        epsilon=100.0,
        iterations=5000,
        tolerance=1e-7,
    )
    duplicate_ot = np.argmax(duplicate_plan, axis=1)
    duplicate_counts_voronoi = np.bincount(duplicate_voronoi, minlength=4)
    duplicate_counts_ot = np.bincount(duplicate_ot, minlength=4)

    # Truncated window: full-image capacities are impossible locally. Balanced
    # OT must reject; relaxed OT keeps every local pixel and records residuals.
    local = points[points[:, 1] < 72]
    balanced_rejected = False
    try:
        balanced_sinkhorn(squared_distance_cost(local, centers), capacities)
    except ValueError:
        balanced_rejected = True
    relaxed = {}
    for penalty in (1.0, 10.0, 100.0):
        _, diagnostics = target_relaxed_sinkhorn(
            squared_distance_cost(local, centers),
            capacities,
            epsilon=20.0,
            capacity_penalty=penalty,
            iterations=5000,
            tolerance=1e-7,
        )
        relaxed[str(int(penalty))] = diagnostics

    # A deliberately elongated two-nucleus scene shows the limitation of an
    # isotropic squared-distance model even with exact scalar areas.
    elongated_centers = np.array([[40.0, 53.0], [48.0, 76.0]])
    norm0 = ((yy - 40.0) / 8.0) ** 2 + ((xx - 53.0) / 28.0) ** 2
    norm1 = ((yy - 48.0) / 26.0) ** 2 + ((xx - 76.0) / 8.0) ** 2
    elongated_fg = (norm0 <= 1.0) | (norm1 <= 1.0)
    elongated_points = np.stack([yy[elongated_fg], xx[elongated_fg]], axis=1)
    elongated_truth = np.argmin(
        np.stack([norm0[elongated_fg], norm1[elongated_fg]], axis=1), axis=1
    )
    elongated_caps = np.bincount(elongated_truth, minlength=2).astype(float)
    elongated_voronoi = voronoi_assignment(elongated_points, elongated_centers)
    elongated_ot_plan, _ = balanced_sinkhorn(
        squared_distance_cost(elongated_points, elongated_centers),
        elongated_caps,
        epsilon=20.0,
        iterations=5000,
        tolerance=1e-7,
    )
    elongated_ot = np.argmax(elongated_ot_plan, axis=1)

    def canvas(labels: np.ndarray, mask: np.ndarray) -> np.ndarray:
        result = np.full(mask.shape, np.nan)
        result[mask] = labels
        return result

    figure, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0, 0].imshow(canvas(truth, foreground), cmap="tab10", interpolation="nearest")
    axes[0, 0].set_title("Reference: three unequal nuclei")
    axes[0, 1].imshow(
        canvas(missing_prediction, foreground), cmap="tab10", interpolation="nearest"
    )
    axes[0, 1].set_title("Missing centre: middle nucleus is unrecoverable")
    axes[1, 0].bar(
        ["original 1", "duplicate"],
        [duplicate_counts_ot[1], duplicate_counts_ot[3]],
        color=["tab:orange", "tab:red"],
    )
    axes[1, 0].set_title("Duplicate centre: balanced OT creates two fragments")
    axes[1, 0].set_ylabel("hard-assigned pixels")
    axes[1, 1].imshow(
        canvas(elongated_ot, elongated_fg), cmap="tab10", interpolation="nearest"
    )
    axes[1, 1].set_title("Elongated nuclei: scalar capacity cannot encode shape")
    for axis in (axes[0, 0], axes[0, 1], axes[1, 1]):
        axis.set_axis_off()
    figure.tight_layout()
    figure.savefig(output_dir / "edge_cases.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    passed = bool(
        missing_iou == 0.0
        and duplicate_counts_ot[1] > 0
        and duplicate_counts_ot[3] > 0
        and balanced_rejected
        and all(item["row_max_abs_error"] < 1e-6 for item in relaxed.values())
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "p0_geometry_edge_cases_v1",
        "reference_capacities": capacities.tolist(),
        "missing_center": {
            "missing_truth_label": 1,
            "missing_instance_iou": missing_iou,
            "conclusion": "assignment cannot recover an instance without a candidate centre",
        },
        "duplicate_center": {
            "voronoi_hard_counts": duplicate_counts_voronoi.tolist(),
            "balanced_ot_hard_counts": duplicate_counts_ot.tolist(),
            "balanced_ot_diagnostics": duplicate_diag,
            "conclusion": "a false duplicate plus positive capacities forces fragmentation",
        },
        "truncated_window": {
            "local_pixels": int(len(local)),
            "requested_capacity_sum": float(capacities.sum()),
            "balanced_ot_rejected": balanced_rejected,
            "relaxed_ot_by_capacity_penalty": relaxed,
            "conclusion": "KL relaxation remains feasible and exposes capacity residual",
        },
        "elongated_nuclei": {
            "voronoi_mean_iou": float(
                np.mean([label_iou(elongated_truth, elongated_voronoi, i) for i in (0, 1)])
            ),
            "balanced_ot_mean_iou": float(
                np.mean([label_iou(elongated_truth, elongated_ot, i) for i in (0, 1)])
            ),
            "conclusion": "isotropic distance plus scalar area cannot fully represent anisotropic shape",
        },
        "passed": passed,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Figure: {output_dir / 'edge_cases.png'}")
    print("P0 EDGE CASES PASSED" if passed else "P0 EDGE CASES FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
