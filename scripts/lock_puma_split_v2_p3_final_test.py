"""Freeze the post-P3 PUMA split-v2 final-test protocol.

This script reads manifests, checkpoints, and development evidence only.  It
must run before any final-test image or label is opened.  The resulting lock is
consumed by ``evaluate_puma_split_v2_final_test.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
DATASET_COMMIT = "1e66208425f8fd45d0a0ade383ef072fd9e02362"
SEEDS = (20261106, 20261107, 20261108)
CHECKPOINT_SHA256 = {
    20261106: "615bd223ce50683fbd47df2be89416ecb6cc336660a0687b074622010f128b47",
    20261107: "83a14d42b0aa17e13f575c08a6591f4fb06e9dae6b2e51a38454a40ef2400b51",
    20261108: "db64486cd6d2c858d456658c1518551a3fb131b08f22de640726c1ccbb07e65a",
}
EXPECTED_SPLIT_COUNTS = {"train": 144, "val": 21, "test": 41}
EXPECTED_PATCH_COUNTS = {"train": 2304, "val": 336}
FINAL_FULLROI = {
    "selected_mode": "full_roi_fp32",
    "foreground_threshold": 0.5,
    "center_threshold": 0.2,
    "nms_radius": 5,
}
FINAL_OVERLAP = {
    "stride": 128,
    "foreground_threshold": 0.5,
    "center_threshold": 0.3,
    "nms_radius": 4,
}
FINAL_LAGUERRE = {
    "capacity_penalty": 3.0,
    "dual_scale": 1.0,
    "transport_stride": 8,
    "transport_epsilon": 4.0,
    "transport_iterations": 5,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    run_root = storage / "runs/puma/split_v2_70_10_20"
    manifest = storage / "datasets/manifests/puma/split_v2_70_10_20"
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=manifest / "splits_v2.csv")
    parser.add_argument("--patches", type=Path, default=manifest / "patches_v2.csv")
    parser.add_argument(
        "--overlap-configuration", type=Path,
        default=run_root / "inference_calibration_v1/selected_configuration.json",
    )
    parser.add_argument(
        "--fullroi-configuration", type=Path,
        default=run_root / "p3/full_roi_inference_v1/selected_configuration.json",
    )
    parser.add_argument(
        "--fullroi-summary", type=Path,
        default=run_root / "p3/full_roi_inference_v1/summary.json",
    )
    parser.add_argument(
        "--laguerre-configuration", type=Path,
        default=(
            run_root / "transport_iteration_optimization_v1"
            / "selected_optimized_laguerre_configuration.json"
        ),
    )
    parser.add_argument(
        "--p3-replication-summary", type=Path,
        default=(
            run_root / "p3/multiseed_full_roi_laguerre_replication_v1"
            / "summary.json"
        ),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=run_root / "final_test_v1",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    access_marker = args.output_dir / "test_access.json"
    if access_marker.exists():
        raise FileExistsError(
            f"{access_marker} already exists; do not regenerate the protocol lock "
            "after final-test access has started"
        )

    checkpoints = {
        seed: (
            Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
            / f"runs/puma/split_v2_70_10_20/formal_v1/seed{seed}/best.pt"
        )
        for seed in SEEDS
    }
    required = [
        args.splits, args.patches, args.overlap_configuration,
        args.fullroi_configuration, args.fullroi_summary,
        args.laguerre_configuration, args.p3_replication_summary,
        *checkpoints.values(),
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing final-lock inputs: {missing}")

    splits = pd.read_csv(args.splits)
    patches = pd.read_csv(args.patches, usecols=["role", "image_id"])
    split_counts = {
        str(key): int(value) for key, value in splits.role.value_counts().items()
    }
    patch_counts = {
        str(key): int(value) for key, value in patches.role.value_counts().items()
    }
    patch_sources = {
        str(key): int(value)
        for key, value in patches.groupby("role").image_id.nunique().items()
    }

    overlap = read_json(args.overlap_configuration)
    fullroi = read_json(args.fullroi_configuration)
    fullroi_summary = read_json(args.fullroi_summary)
    laguerre = read_json(args.laguerre_configuration)
    replication = read_json(args.p3_replication_summary)
    post = fullroi.get("postprocessing", {})
    spec = fullroi.get("inference_spec", {})

    code_paths = [
        PROJECT_ROOT / "scripts/lock_puma_split_v2_p3_final_test.py",
        PROJECT_ROOT / "scripts/evaluate_puma_split_v2_final_test.py",
        PROJECT_ROOT / "scripts/evaluate_p3_full_roi_laguerre.py",
        PROJECT_ROOT / "scripts/calibrate_puma_split_v2_laguerre.py",
        PROJECT_ROOT / "scripts/evaluate_puma_split_v2_laguerre.py",
        PROJECT_ROOT / "scripts/evaluate_puma_full_roi.py",
        PROJECT_ROOT / "src/cells_laguerre/evaluation/instance_metrics.py",
        PROJECT_ROOT / "src/cells_laguerre/inference/roi.py",
        PROJECT_ROOT / "src/cells_laguerre/models/p1.py",
    ]
    missing_code = [str(path) for path in code_paths if not path.is_file()]
    if missing_code:
        raise FileNotFoundError(f"Missing final-test code: {missing_code}")

    checkpoint_hashes = {seed: sha256(path) for seed, path in checkpoints.items()}
    checks = {
        "split_counts_match": split_counts == EXPECTED_SPLIT_COUNTS,
        "patch_counts_match": patch_counts == EXPECTED_PATCH_COUNTS,
        "patch_index_excludes_test": set(patch_counts) == {"train", "val"},
        "patch_source_counts_match": patch_sources == {"train": 144, "val": 21},
        "checkpoint_hashes_match": checkpoint_hashes == CHECKPOINT_SHA256,
        "overlap_configuration_matches": all(
            overlap.get(key) == value for key, value in FINAL_OVERLAP.items()
        ),
        "fullroi_mode_matches": (
            fullroi.get("selected_mode") == FINAL_FULLROI["selected_mode"]
            and spec.get("name") == "full_roi_fp32"
            and spec.get("patch_size") is None
            and spec.get("stride") is None
            and spec.get("batch_size") == 1
            and spec.get("amp") is False
        ),
        "fullroi_postprocessing_matches": all(
            post.get(key) == value
            for key, value in FINAL_FULLROI.items()
            if key != "selected_mode"
        ),
        "laguerre_configuration_matches": all(
            laguerre.get(key) == value for key, value in FINAL_LAGUERRE.items()
        ),
        "fullroi_selected_without_evaluation_leakage": (
            fullroi_summary.get("selected_mode") == "full_roi_fp32"
            and fullroi_summary.get("simultaneous_speed_quality_supported") is True
            and fullroi_summary.get("selection_used_evaluation_metrics") is False
            and fullroi_summary.get("test_pixels_or_labels_read") is False
        ),
        "three_seed_p3_replication_passed": (
            replication.get("dataset_commit") == DATASET_COMMIT
            and replication.get(
                "simultaneous_speed_boundary_quality_replication_supported"
            ) is True
            and replication.get("integrity_passed") is True
            and replication.get("test_pixels_or_labels_read") is False
            and replication.get("passed") is True
        ),
    }
    passed = all(checks.values())

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_split_v2_p3_final_test_lock_v1",
        "purpose": "freeze the post-P3 three-seed final test before any test image or label access",
        "dataset": {
            "name": "PUMA",
            "commit": DATASET_COMMIT,
            "split_counts": split_counts,
            "split_manifest": str(args.splits),
            "split_manifest_sha256": sha256(args.splits),
            "patch_index": str(args.patches),
            "patch_index_sha256": sha256(args.patches),
            "patch_counts": patch_counts,
        },
        "seeds": list(SEEDS),
        "checkpoints": {
            str(seed): {"path": str(checkpoints[seed]), "sha256": checkpoint_hashes[seed]}
            for seed in SEEDS
        },
        "methods": [
            "overlap_voronoi", "overlap_laguerre",
            "fullroi_voronoi", "fullroi_laguerre",
        ],
        "overlap_configuration": FINAL_OVERLAP,
        "fullroi_configuration": FINAL_FULLROI,
        "laguerre_configuration": FINAL_LAGUERRE,
        "timing_repetitions": 5,
        "bootstrap_repetitions": 10000,
        "bootstrap_seed": 20261120,
        "quality_noninferiority_margin": 0.002,
        "primary_contrasts": [
            "fullroi_pipeline_minus_overlap_pipeline",
            "fullroi_laguerre_minus_fullroi_voronoi",
        ],
        "restart_policy": (
            "Technical restart/resume is allowed only with the identical lock, "
            "checkpoints, code, and configuration. Test-driven parameter changes "
            "invalidate the final-test claim."
        ),
        "reporting_policy": (
            "Report all three seeds and all 41 test ROIs; no best-seed or ROI selection."
        ),
        "code_sha256": {
            str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256(path)
            for path in code_paths
        },
        "input_sha256": {
            "overlap_configuration": sha256(args.overlap_configuration),
            "fullroi_configuration": sha256(args.fullroi_configuration),
            "fullroi_summary": sha256(args.fullroi_summary),
            "laguerre_configuration": sha256(args.laguerre_configuration),
            "p3_replication_summary": sha256(args.p3_replication_summary),
        },
        "checks": checks,
        "test_rows_in_patch_index": int((patches.role == "test").sum()),
        "test_pixels_or_labels_read": False,
        "locked": passed,
        "passed": passed,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "protocol_lock.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"Lock: {output}")
    print(
        "PUMA SPLIT-V2 P3 FINAL TEST LOCKED"
        if passed else "PUMA SPLIT-V2 P3 FINAL TEST LOCK FAILED"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
