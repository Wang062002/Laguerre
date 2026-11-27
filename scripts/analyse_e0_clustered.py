"""Image-cluster bootstrap for the exploratory E0 pair table."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
METHODS = ["unet_boundary_v1", "voronoi_oracle", "power_oracle"]


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    output_dir = storage / "runs/e0/unet_boundary_validation_v1_exploratory"
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, default=output_dir / "pairs.csv")
    parser.add_argument("--output", type=Path, default=output_dir / "clustered_summary.json")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261021)
    return parser.parse_args()


def coefficient(d: np.ndarray, reference: np.ndarray) -> float:
    denominator = np.sum(reference**2)
    return float(np.sum(d * reference) / denominator) if denominator > 0 else float("nan")


def pooled_statistics(frame: pd.DataFrame, method: str) -> tuple[float, float]:
    d = frame[f"d_{method}"].to_numpy(float)
    reference = frame["d_voronoi_oracle"].to_numpy(float)
    ratio = frame["ratio"].to_numpy(float)
    valid = np.isfinite(d) & np.isfinite(reference)
    k = coefficient(d[valid], reference[valid])
    rho = float(stats.spearmanr(ratio[valid], d[valid]).statistic) if valid.sum() > 5 else float("nan")
    return k, rho


def clustered_bootstrap(
    frame: pd.DataFrame, method: str, iterations: int, seed: int
) -> tuple[list[float], list[float]]:
    images = sorted(frame["image"].unique())
    blocks = {image: frame[frame["image"] == image] for image in images}
    rng = np.random.default_rng(seed)
    coefficients, correlations = [], []
    for _ in range(iterations):
        selected = rng.choice(images, size=len(images), replace=True)
        sampled = pd.concat([blocks[image] for image in selected], ignore_index=True)
        k, rho = pooled_statistics(sampled, method)
        if np.isfinite(k):
            coefficients.append(k)
        if np.isfinite(rho):
            correlations.append(rho)
    return coefficients, correlations


def interval(values: list[float]) -> list[float]:
    if not values:
        return [float("nan"), float("nan")]
    return [float(value) for value in np.percentile(values, [2.5, 97.5])]


def main() -> int:
    args = parse_args()
    frame = pd.read_csv(args.pairs)
    images = sorted(frame["image"].unique())
    methods = {}
    for method_index, method in enumerate(METHODS):
        valid = np.isfinite(frame[f"d_{method}"].to_numpy(float))
        subset = frame.loc[valid]
        k, rho = pooled_statistics(frame, method)
        bootstrap_k, bootstrap_rho = clustered_bootstrap(
            frame, method, args.bootstrap, args.seed + method_index
        )
        per_image = []
        for image in images:
            image_frame = frame[frame["image"] == image]
            image_k, image_rho = pooled_statistics(image_frame, method)
            per_image.append({
                "image": image,
                "touching_pairs": int(len(image_frame)),
                "resolved_pairs": int(np.isfinite(image_frame[f"d_{method}"]).sum()),
                "k": image_k if np.isfinite(image_k) else None,
                "spearman_rho": image_rho if np.isfinite(image_rho) else None,
            })
        k_ci = interval(bootstrap_k)
        rho_ci = interval(bootstrap_rho)
        methods[method] = {
            "touching_pairs": int(len(frame)),
            "resolved_pairs": int(valid.sum()),
            "resolved_fraction": float(valid.mean()),
            "voronoi_coefficient_k": k,
            "image_cluster_bootstrap_k_95ci": k_ci,
            "spearman_rho": rho,
            "image_cluster_bootstrap_rho_95ci": rho_ci,
            "mean_iou_large": float(subset[f"iou_large_{method}"].mean()),
            "mean_iou_small": float(subset[f"iou_small_{method}"].mean()),
            "positive_k_supported": bool(k_ci[0] > 0),
            "positive_rho_supported": bool(rho_ci[0] > 0),
            "per_image": per_image,
        }

    oracle_difference = (
        frame["iou_small_power_oracle"] - frame["iou_small_voronoi_oracle"]
    )
    blocks = {
        image: oracle_difference[frame["image"] == image].to_numpy(float) for image in images
    }
    rng = np.random.default_rng(args.seed + 100)
    bootstrap_difference = []
    for _ in range(args.bootstrap):
        selected = rng.choice(images, size=len(images), replace=True)
        values = np.concatenate([blocks[image] for image in selected])
        bootstrap_difference.append(float(np.nanmean(values)))
    difference_ci = interval(bootstrap_difference)

    baseline = methods["unet_boundary_v1"]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_status": "cluster-aware exploratory validation analysis",
        "images": len(images),
        "image_ids": images,
        "touching_pairs": int(len(frame)),
        "bootstrap_iterations": args.bootstrap,
        "bootstrap_unit": "whole image",
        "methods": methods,
        "power_minus_voronoi_mean_iou_small": float(np.nanmean(oracle_difference)),
        "power_minus_voronoi_iou_small_image_cluster_bootstrap_95ci": difference_ci,
        "h1_supported_for_unet": bool(
            baseline["positive_k_supported"] and baseline["positive_rho_supported"]
        ),
        "limitations": [
            "only seven validation images/clusters",
            "validation images were used for checkpoint and postprocessing selection",
            "only matched touching pairs contribute to model bias statistics",
        ],
        "sealed_test_read": False,
        "supplemental_holdout_read": False,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {args.output}")
    print("E0 CLUSTERED ANALYSIS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
