"""Freeze the final PUMA split-v2 development protocol before test access.

This script reads manifests and development artifacts only.  It deliberately
does not open any test image, label, or processed instance file.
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
PRIMARY_CHECKPOINT_SHA256 = (
    "615bd223ce50683fbd47df2be89416ecb6cc336660a0687b074622010f128b47"
)
EXPECTED_SPLIT_COUNTS = {"train": 144, "val": 21, "test": 41}
EXPECTED_PATCH_COUNTS = {"train": 2304, "val": 336}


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
        "--primary-training-summary",
        type=Path,
        default=run_root / "formal_v1/seed20261106/summary.json",
    )
    parser.add_argument(
        "--primary-checkpoint",
        type=Path,
        default=run_root / "formal_v1/seed20261106/best.pt",
    )
    parser.add_argument(
        "--inference-configuration",
        type=Path,
        default=run_root / "inference_calibration_v1/selected_configuration.json",
    )
    parser.add_argument(
        "--geometry-configuration",
        type=Path,
        default=(
            run_root
            / "transport_iteration_optimization_v1"
            / "selected_optimized_laguerre_configuration.json"
        ),
    )
    parser.add_argument(
        "--geometry-evaluation-summary",
        type=Path,
        default=run_root / "optimized_laguerre_locked_evaluation_v1/summary.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=run_root / "final_protocol_lock_v1",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    required = [
        args.splits,
        args.patches,
        args.primary_training_summary,
        args.primary_checkpoint,
        args.inference_configuration,
        args.geometry_configuration,
        args.geometry_evaluation_summary,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required lock inputs: {missing}")

    splits = pd.read_csv(args.splits)
    patches = pd.read_csv(args.patches, usecols=["role", "image_id"])
    split_counts = {
        str(key): int(value) for key, value in splits["role"].value_counts().items()
    }
    patch_counts = {
        str(key): int(value) for key, value in patches["role"].value_counts().items()
    }
    patch_source_counts = {
        str(key): int(value)
        for key, value in patches.groupby("role")["image_id"].nunique().items()
    }
    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Unexpected split counts: {split_counts}")
    if patch_counts != EXPECTED_PATCH_COUNTS:
        raise ValueError(f"Unsafe patch index counts/roles: {patch_counts}")
    if patch_source_counts != {"train": 144, "val": 21}:
        raise ValueError(f"Unexpected patch source counts: {patch_source_counts}")

    training = read_json(args.primary_training_summary)
    inference = read_json(args.inference_configuration)
    geometry = read_json(args.geometry_configuration)
    geometry_evaluation = read_json(args.geometry_evaluation_summary)
    checkpoint_hash = sha256(args.primary_checkpoint)

    expected_inference = {
        "stride": 128,
        "foreground_threshold": 0.5,
        "center_threshold": 0.3,
        "nms_radius": 4,
    }
    expected_geometry = {
        "capacity_penalty": 3.0,
        "dual_scale": 1.0,
        "transport_stride": 8,
        "transport_epsilon": 4.0,
        "transport_iterations": 5,
    }
    if any(inference.get(key) != value for key, value in expected_inference.items()):
        raise ValueError(f"Inference configuration is not frozen: {inference}")
    if any(geometry.get(key) != value for key, value in expected_geometry.items()):
        raise ValueError(f"Geometry configuration is not frozen: {geometry}")

    code_paths = [
        PROJECT_ROOT / "scripts/train_puma_formal_v2.py",
        PROJECT_ROOT / "scripts/train_puma_pilot.py",
        PROJECT_ROOT / "scripts/overfit_p1_multitask.py",
        PROJECT_ROOT / "src/cells_laguerre/models/p1.py",
        PROJECT_ROOT / "src/cells_laguerre/data/puma.py",
        PROJECT_ROOT / "src/cells_laguerre/data/targets.py",
        PROJECT_ROOT / "src/cells_laguerre/geometry/torch_transport.py",
    ]
    missing_code = [str(path) for path in code_paths if not path.is_file()]
    if missing_code:
        raise FileNotFoundError(f"Missing protocol code: {missing_code}")

    checks = {
        "dataset_commit_matches": training.get("dataset_commit") == DATASET_COMMIT,
        "split_counts_match": split_counts == EXPECTED_SPLIT_COUNTS,
        "patch_index_excludes_test": set(patch_counts) == {"train", "val"},
        "primary_checkpoint_matches": checkpoint_hash == PRIMARY_CHECKPOINT_SHA256,
        "primary_training_passed": training.get("passed") is True,
        "primary_training_test_read_false": (
            training.get("test_pixels_or_labels_read") is False
        ),
        "geometry_optimization_supported": (
            geometry_evaluation.get("optimization_supported") is True
        ),
        "laguerre_superiority_supported": (
            geometry_evaluation.get(
                "optimized_laguerre_superiority_vs_voronoi_supported"
            )
            is True
        ),
        "geometry_evaluation_test_read_false": (
            geometry_evaluation.get("test_pixels_or_labels_read") is False
        ),
    }
    passed = all(checks.values())

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_split_v2_final_protocol_lock_v1",
        "purpose": "freeze data, training, inference, and geometry before final test access",
        "dataset": {
            "name": "PUMA",
            "commit": DATASET_COMMIT,
            "split_counts": split_counts,
            "split_manifest": str(args.splits),
            "split_manifest_sha256": sha256(args.splits),
            "patch_index": str(args.patches),
            "patch_index_sha256": sha256(args.patches),
            "patch_counts": patch_counts,
            "patch_source_counts": patch_source_counts,
        },
        "training": {
            "architecture": "P1MultiHeadUNet",
            "seeds": [20261106, 20261107, 20261108],
            "maximum_epochs": 45,
            "early_stopping_patience": 6,
            "minimum_validation_improvement": 0.001,
            "batch_size": 4,
            "learning_rate": 0.001,
            "optimizer": "AdamW(weight_decay=1e-4)",
            "scheduler": "ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-5)",
            "checkpoint_selection": "minimum validation multitask loss independently per seed",
            "primary_seed": 20261106,
            "primary_checkpoint": str(args.primary_checkpoint),
            "primary_checkpoint_sha256": checkpoint_hash,
        },
        "inference": expected_inference,
        "geometry": expected_geometry,
        "reporting": {
            "random_seed_policy": "report all three independently trained seeds; no retrospective best-seed selection",
            "validation_policy": "development evidence only",
            "final_test_policy": "one evaluation per frozen seed/configuration after all development is complete",
            "external_baselines": "teammate responsibility on the identical split and test set",
        },
        "code_sha256": {
            str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256(path)
            for path in code_paths
        },
        "checks": checks,
        "test_rows_in_patch_index": int((patches["role"] == "test").sum()),
        "test_pixels_or_labels_read": False,
        "locked": passed,
        "passed": passed,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "final_protocol_lock.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Lock: {output}")
    print("PUMA SPLIT-V2 FINAL PROTOCOL LOCKED" if passed else "PUMA SPLIT-V2 FINAL PROTOCOL LOCK FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
