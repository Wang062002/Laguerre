"""Render locked P3 qualitative evidence and write the final configuration lock.

This is a validation-only visualization pass.  It uses the prespecified seed
20261106 checkpoint, the already selected full-ROI FP32 inference mode, and the
already locked five-iteration Laguerre reconstruction.  Test images and labels
are never opened.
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
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
import torch  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from calibrate_puma_split_v2_inference import DATASET_COMMIT  # noqa: E402
from calibrate_puma_split_v2_laguerre import prepare_geometry  # noqa: E402
from cells_laguerre.evaluation import evaluate_instances  # noqa: E402
from cells_laguerre.inference import InferenceSpec, infer_roi  # noqa: E402
from evaluate_puma_full_roi import load_model  # noqa: E402
from evaluate_puma_split_v2_laguerre import (  # noqa: E402
    reconstruct_laguerre,
    reconstruct_voronoi,
)


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
PROTOCOL = "puma_p3_paper_evidence_v1"
CHECKPOINT_SHA256 = "615bd223ce50683fbd47df2be89416ecb6cc336660a0687b074622010f128b47"
EXPECTED_LAGUERRE = {
    "capacity_penalty": 3.0,
    "dual_scale": 1.0,
    "transport_stride": 8,
    "transport_epsilon": 4.0,
    "transport_iterations": 5,
}
METRICS = ["dice", "aji_plus", "pq", "detection_quality", "segmentation_quality"]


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
        "--evidence-split", type=Path,
        default=run_root / "inference_calibration_v1/evidence_split.csv",
    )
    parser.add_argument(
        "--p3-selection", type=Path,
        default=run_root / "p3/full_roi_inference_v1/selected_configuration.json",
    )
    parser.add_argument(
        "--optimized-laguerre", type=Path,
        default=run_root / "transport_iteration_optimization_v1/selected_optimized_laguerre_configuration.json",
    )
    parser.add_argument(
        "--p3-metrics", type=Path,
        default=run_root / "p3/full_roi_laguerre_locked_v1/per_roi_metrics.csv",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=run_root / "formal_v1/seed20261106/best.pt",
    )
    parser.add_argument("--assignment-chunk-size", type=int, default=65536)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument(
        "--output-dir", type=Path,
        default=run_root / "p3/paper_evidence_v1",
    )
    return parser.parse_args()


def boundary(labels: np.ndarray) -> np.ndarray:
    foreground = labels > 0
    result = np.zeros_like(foreground)
    result[1:] |= foreground[1:] & (labels[1:] != labels[:-1])
    result[:-1] |= foreground[:-1] & (labels[:-1] != labels[1:])
    result[:, 1:] |= foreground[:, 1:] & (labels[:, 1:] != labels[:, :-1])
    result[:, :-1] |= foreground[:, :-1] & (labels[:, :-1] != labels[:, 1:])
    return result


def instance_rgb(labels: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    palette = rng.uniform(0.18, 0.90, size=(int(labels.max()) + 1, 3))
    palette[0] = 1.0
    result = palette[labels]
    result[boundary(labels)] *= 0.42
    return result


def boundary_overlay(
    image: np.ndarray, labels: np.ndarray, color: tuple[float, float, float]
) -> np.ndarray:
    result = image.astype(np.float32) / 255.0
    edge = boundary(labels)
    dilated = edge.copy()
    dilated[1:] |= edge[:-1]
    dilated[:-1] |= edge[1:]
    dilated[:, 1:] |= edge[:, :-1]
    dilated[:, :-1] |= edge[:, 1:]
    result[dilated] = color
    return result


def densest_difference_crop(
    voronoi: np.ndarray, laguerre: np.ndarray, size: int
) -> tuple[int, int, int]:
    height, width = voronoi.shape
    size = min(size, height, width)
    changed = (voronoi != laguerre) & ((voronoi > 0) | (laguerre > 0))
    integral = np.pad(changed.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    step = max(size // 16, 1)
    best_score, best_y, best_x = -1, (height - size) // 2, (width - size) // 2
    ys = list(range(0, height - size + 1, step))
    xs = list(range(0, width - size + 1, step))
    if ys[-1] != height - size:
        ys.append(height - size)
    if xs[-1] != width - size:
        xs.append(width - size)
    for y in ys:
        for x in xs:
            score = int(
                integral[y + size, x + size] - integral[y, x + size]
                - integral[y + size, x] + integral[y, x]
            )
            if score > best_score:
                best_score, best_y, best_x = score, y, x
    return best_y, best_x, size


def plot_cases(cases: list[dict[str, object]], path: Path) -> Path:
    columns = [
        "Full ROI", "H&E crop", "GT instances", "Voronoi instances",
        "Laguerre-5 instances", "GT boundary", "Voronoi boundary", "Laguerre boundary",
    ]
    figure, axes = plt.subplots(len(cases), len(columns), figsize=(24, 3.25 * len(cases)))
    for row, case in enumerate(cases):
        image = case["image"]
        truth = case["truth"]
        voronoi = case["voronoi"]
        laguerre = case["laguerre"]
        y, x, size = case["crop_y"], case["crop_x"], case["crop_size"]
        slices = np.s_[y:y + size, x:x + size]
        axes[row, 0].imshow(image)
        axes[row, 0].add_patch(Rectangle((x, y), size, size, fill=False, color="#D55E00", linewidth=2.2))
        axes[row, 1].imshow(image[slices])
        axes[row, 2].imshow(instance_rgb(truth[slices], 20261117))
        axes[row, 3].imshow(instance_rgb(voronoi[slices], 20261118))
        axes[row, 4].imshow(instance_rgb(laguerre[slices], 20261118))
        axes[row, 5].imshow(boundary_overlay(image[slices], truth[slices], (0.10, 0.45, 1.00)))
        axes[row, 6].imshow(boundary_overlay(image[slices], voronoi[slices], (1.00, 0.45, 0.05)))
        axes[row, 7].imshow(boundary_overlay(image[slices], laguerre[slices], (0.00, 0.75, 0.35)))
        axes[row, 0].set_ylabel(
            f"{case['image_id']}\n"
            f"Laguerre - Voronoi AJI+: {case['aji_plus_effect']:+.4f}",
            fontsize=8,
        )
        for column, axis in enumerate(axes[row]):
            if row == 0:
                axis.set_title(columns[column], fontsize=10)
            axis.set_xticks([])
            axis.set_yticks([])
    figure.suptitle(
        "Locked PUMA validation examples | white = non-nuclear background | "
        "blue/orange/green = GT/Voronoi/Laguerre boundaries",
        fontsize=14,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.975))
    figure.savefig(path, dpi=220, bbox_inches="tight")
    pdf_path = path.with_suffix(".pdf")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)
    return pdf_path


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("P3 paper evidence rendering requires CUDA")
    for path in [
        args.splits, args.evidence_split, args.p3_selection,
        args.optimized_laguerre, args.p3_metrics, args.checkpoint,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)
    checkpoint_digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if checkpoint_digest != CHECKPOINT_SHA256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {checkpoint_digest}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if (
        checkpoint.get("dataset_commit") != DATASET_COMMIT
        or int(checkpoint.get("seed", -1)) != 20261106
    ):
        raise ValueError("Checkpoint metadata mismatch")

    selection = json.loads(args.p3_selection.read_text(encoding="utf-8"))
    laguerre = json.loads(args.optimized_laguerre.read_text(encoding="utf-8"))
    if selection.get("selected_mode") != "full_roi_fp32":
        raise ValueError("The locked P3 mode is not full_roi_fp32")
    for key, value in EXPECTED_LAGUERRE.items():
        if laguerre.get(key) != value:
            raise ValueError(f"Locked Laguerre mismatch for {key}")

    splits = pd.read_csv(args.splits)
    if splits.groupby("role").size().to_dict() != {"test": 41, "train": 144, "val": 21}:
        raise ValueError("Unexpected split-v2 counts")
    evidence = pd.read_csv(args.evidence_split)
    evaluation_ids = set(
        evidence.loc[evidence.evidence_role == "evaluation", "id"].astype(str)
    )
    evaluation = splits.loc[
        (splits.role == "val") & splits.id.astype(str).isin(evaluation_ids)
    ].copy()
    if len(evaluation) != 11:
        raise ValueError("Expected 11 held-out validation ROIs")

    metrics = pd.read_csv(args.p3_metrics)
    pivot = metrics.pivot(index="image_id", columns="method", values="aji_plus")
    effects = (
        pivot.fullroi_laguerre5 - pivot.fullroi_voronoi
    ).sort_values().rename("aji_plus_effect")
    ranks = sorted(set(np.linspace(0, len(effects) - 1, 4).round().astype(int)))
    selected = effects.iloc[ranks]
    if len(selected) != 4 or not set(selected.index).issubset(evaluation_ids):
        raise RuntimeError("Representative-case selection failed")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = args.output_dir / "case_masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    model = load_model(args.checkpoint, device)
    specification = InferenceSpec("full_roi_fp32", None, None)
    postprocessing = selection["postprocessing"]
    cases: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []
    maximum_metric_reproduction_error = 0.0
    indexed = evaluation.set_index(evaluation.id.astype(str))
    for image_id, effect in selected.items():
        sample = indexed.loc[str(image_id)]
        image = tifffile.imread(sample.image_path)[..., :3]
        truth = tifffile.imread(sample.label_path).astype(np.int32, copy=False)
        output = infer_roi(model, image, specification, device)
        foreground, centers, areas = prepare_geometry(output, postprocessing)
        voronoi = reconstruct_voronoi(foreground, centers, args.assignment_chunk_size)
        laguerre_labels, _ = reconstruct_laguerre(
            foreground, centers, areas, laguerre, args.assignment_chunk_size
        )
        actual = {
            "fullroi_voronoi": evaluate_instances(truth, voronoi),
            "fullroi_laguerre5": evaluate_instances(truth, laguerre_labels),
        }
        for method in actual:
            expected = metrics.loc[
                (metrics.image_id.astype(str) == str(image_id)) & (metrics.method == method)
            ].iloc[0]
            maximum_metric_reproduction_error = max(
                maximum_metric_reproduction_error,
                max(abs(float(actual[method][metric]) - float(expected[metric])) for metric in METRICS),
            )
        crop_y, crop_x, crop_size = densest_difference_crop(
            voronoi, laguerre_labels, args.crop_size
        )
        np.savez_compressed(
            masks_dir / f"{image_id}.npz",
            truth=truth, voronoi=voronoi, laguerre=laguerre_labels,
            crop=np.array([crop_y, crop_x, crop_size], dtype=np.int32),
        )
        cases.append({
            "image_id": str(image_id), "cohort": str(sample.cohort), "image": image,
            "truth": truth, "voronoi": voronoi, "laguerre": laguerre_labels,
            "crop_y": crop_y, "crop_x": crop_x, "crop_size": crop_size,
            "aji_plus_effect": float(effect),
        })
        selection_rows.append({
            "image_id": str(image_id), "cohort": str(sample.cohort),
            "selection_rank": int(effects.index.get_loc(image_id)),
            "aji_plus_effect": float(effect), "crop_y": crop_y,
            "crop_x": crop_x, "crop_size": crop_size,
            "changed_pixels_in_crop": int(np.count_nonzero(
                voronoi[crop_y:crop_y + crop_size, crop_x:crop_x + crop_size]
                != laguerre_labels[crop_y:crop_y + crop_size, crop_x:crop_x + crop_size]
            )),
        })
        print(f"[p3-paper] {len(cases):02d}/04 {image_id}", flush=True)

    selection_table = pd.DataFrame(selection_rows)
    selection_table.to_csv(args.output_dir / "qualitative_case_selection.csv", index=False)
    figure_path = args.output_dir / "p3_boundary_qualitative.png"
    figure_pdf = plot_cases(cases, figure_path)
    frozen = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_p3_frozen_configuration_v1",
        "dataset_commit": DATASET_COMMIT,
        "split_counts": {"train": 144, "val": 21, "test": 41},
        "primary_checkpoint_seed": 20261106,
        "primary_checkpoint_sha256": CHECKPOINT_SHA256,
        "replication_seeds": [20261107, 20261108],
        "inference": {
            "mode": "full_roi_fp32", "foreground_threshold": 0.5,
            "center_threshold": 0.2, "nms_radius": 5,
            "include_embedding": False,
        },
        "reconstruction": {"method": "laguerre", **EXPECTED_LAGUERRE},
        "configuration_source": "calibration-only selection; three-seed validation replication passed",
        "final_test_policy": "one-time evaluation after code and configuration freeze",
        "sealed_test_rois": 41,
        "test_pixels_or_labels_read": False,
    }
    frozen_path = args.output_dir / "frozen_configuration.json"
    frozen_path.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    passed = bool(
        len(cases) == 4
        and maximum_metric_reproduction_error < 1e-6
        and selection_table.changed_pixels_in_crop.gt(0).all()
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": PROTOCOL,
        "dataset_commit": DATASET_COMMIT,
        "checkpoint_sha256": checkpoint_digest,
        "selection_policy": "four AJI+ effect quantiles (worst through best); visualization only, never parameter selection",
        "selected_cases": selection_rows,
        "maximum_metric_reproduction_error": maximum_metric_reproduction_error,
        "configuration_frozen": True,
        "sealed_test_rois": 41,
        "test_pixels_or_labels_read": False,
        "artifacts": {
            "figure": str(figure_path), "figure_pdf": str(figure_pdf),
            "case_selection": str(args.output_dir / "qualitative_case_selection.csv"),
            "case_masks": str(masks_dir), "frozen_configuration": str(frozen_path),
        },
        "passed": passed,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print("P3 PAPER EVIDENCE PASSED" if passed else "P3 PAPER EVIDENCE FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
