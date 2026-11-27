"""Run and visualize the first pure-geometry P0 reference experiment."""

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
    voronoi_assignment,
)


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")


def main() -> int:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    output_dir = storage / "runs/p0/geometry_reference_v1"
    output_dir.mkdir(parents=True, exist_ok=True)

    height, width = 96, 144
    yy, xx = np.mgrid[0:height, 0:width]
    centers = np.array([[48.0, 50.0], [48.0, 91.0]])
    radii = np.array([29.0, 18.0])
    distance = squared_distance_cost(
        np.stack([yy.ravel(), xx.ravel()], axis=1), centers
    ).reshape(height, width, 2)
    union = (distance[..., 0] <= radii[0] ** 2) | (distance[..., 1] <= radii[1] ** 2)
    points = np.stack([yy[union], xx[union]], axis=1)
    gt_assignment = power_assignment(points, centers, radii**2)
    voronoi = voronoi_assignment(points, centers)
    power = power_assignment(points, centers, radii**2)
    capacities = np.bincount(gt_assignment, minlength=2).astype(float)
    plan, sinkhorn_diagnostics = balanced_sinkhorn(
        squared_distance_cost(points, centers),
        capacities,
        epsilon=20.0,
        iterations=5000,
        tolerance=1e-8,
    )
    sinkhorn = np.argmax(plan, axis=1)

    def canvas(assignments: np.ndarray) -> np.ndarray:
        result = np.zeros((height, width), dtype=np.uint8)
        result[union] = assignments.astype(np.uint8) + 1
        return result

    gt_map = canvas(gt_assignment)
    voronoi_map = canvas(voronoi)
    power_map = canvas(power)
    sinkhorn_map = canvas(sinkhorn)
    voronoi_error = int(np.count_nonzero(voronoi_map != gt_map))
    power_error = int(np.count_nonzero(power_map != gt_map))
    sinkhorn_error = int(np.count_nonzero(sinkhorn_map != gt_map))

    figure, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    for axis, image, title in zip(
        axes,
        [gt_map, voronoi_map, power_map, sinkhorn_map],
        [
            "GT radical-axis partition",
            f"Voronoi (errors={voronoi_error})",
            f"Power (errors={power_error})",
            f"Balanced OT hard view (errors={sinkhorn_error})",
        ],
    ):
        axis.imshow(image, cmap="viridis", vmin=0, vmax=2)
        axis.scatter(centers[:, 1], centers[:, 0], c="red", s=20, marker="x")
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_dir / "geometry_reference.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    passed = (
        voronoi_error > 0
        and power_error == 0
        and sinkhorn_diagnostics["row_max_abs_error"] < 1e-7
        and sinkhorn_diagnostics["capacity_max_abs_error"] < 1e-7
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "p0_geometry_reference_v1",
        "canvas": [height, width],
        "centers_yx": centers.tolist(),
        "radii": radii.tolist(),
        "ground_truth_capacities": capacities.tolist(),
        "voronoi_misassigned_pixels": voronoi_error,
        "power_misassigned_pixels": power_error,
        "balanced_ot_hard_view_misassigned_pixels": sinkhorn_error,
        "balanced_ot_soft_marginals": sinkhorn_diagnostics,
        "note": "Soft OT satisfies capacities; argmax is shown only as a visualization.",
        "passed": passed,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Figure: {output_dir / 'geometry_reference.png'}")
    print("P0 GEOMETRY REFERENCE PASSED" if passed else "P0 GEOMETRY REFERENCE FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
