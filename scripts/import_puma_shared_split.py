"""Import the locked shared PUMA 7:1:2 split without reading test data."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
LOCKED_COMMIT = "1e66208425f8fd45d0a0ade383ef072fd9e02362"
EXPECTED_COUNTS = {"train": 144, "val": 21, "test": 41}
EXPECTED_COHORT_COUNTS = {
    "train": {"metastatic": 72, "primary": 72},
    "val": {"metastatic": 11, "primary": 10},
    "test": {"metastatic": 20, "primary": 21},
}


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-manifest", type=Path, required=True)
    parser.add_argument(
        "--samples",
        type=Path,
        default=storage / "datasets/manifests/puma/conversion_samples.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=storage / "datasets/manifests/puma/split_v2_70_10_20",
    )
    parser.add_argument("--source-commit", default=LOCKED_COMMIT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    shared = pd.read_csv(args.shared_manifest)
    samples = pd.read_csv(args.samples)

    required_shared = {"roi", "split", "stratum"}
    required_samples = {
        "id", "cohort", "written_instances", "border_instances",
        "area_supervision_eligible_instances", "image_path", "label_path",
    }
    if not required_shared.issubset(shared.columns):
        raise ValueError(f"Shared manifest columns: {shared.columns.tolist()}")
    if not required_samples.issubset(samples.columns):
        raise ValueError(f"Conversion sample columns: {samples.columns.tolist()}")
    if args.source_commit != LOCKED_COMMIT:
        raise ValueError(
            f"Expected locked dataset commit {LOCKED_COMMIT}, got {args.source_commit}"
        )

    shared = shared.rename(columns={"roi": "id", "split": "role"}).copy()
    if shared["id"].duplicated().any() or samples["id"].duplicated().any():
        raise ValueError("Duplicate ROI identifiers found")
    counts = shared.groupby("role").size().to_dict()
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Unexpected shared split counts: {counts}")

    shared_ids = set(shared["id"])
    sample_ids = set(samples["id"])
    missing_from_server = sorted(shared_ids - sample_ids)
    extra_on_server = sorted(sample_ids - shared_ids)
    if missing_from_server or extra_on_server:
        raise ValueError(
            f"ROI mismatch: missing={missing_from_server}, extra={extra_on_server}"
        )

    merged = shared.merge(samples, on="id", how="inner", validate="one_to_one")
    expected_stratum = merged["cohort"].map(lambda value: f"training_set_{value}")
    stratum_mismatch = merged.loc[merged["stratum"] != expected_stratum, "id"].tolist()
    if stratum_mismatch:
        raise ValueError(f"Cohort/stratum mismatch: {stratum_mismatch}")
    merged["case_id"] = merged["id"]

    cohort_counts = {
        role: (
            merged.loc[merged["role"] == role]
            .groupby("cohort").size().to_dict()
        )
        for role in ("train", "val", "test")
    }
    leakage = (
        merged.groupby("case_id")["role"]
        .nunique().loc[lambda values: values > 1].index.tolist()
    )

    columns = [
        "id", "case_id", "cohort", "role", "written_instances",
        "border_instances", "area_supervision_eligible_instances",
        "image_path", "label_path",
    ]
    role_order = pd.CategoricalDtype(["train", "val", "test"], ordered=True)
    merged["role"] = merged["role"].astype(role_order)
    splits = merged[columns].sort_values(["role", "cohort", "id"])

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_shared_split_v2_70_10_20_v1",
        "dataset_repository": "https://github.com/ZiyunCAO/Puma_Dataset",
        "dataset_commit": LOCKED_COMMIT,
        "counts": counts,
        "expected_counts": EXPECTED_COUNTS,
        "cohort_role_counts": cohort_counts,
        "unique_rois": int(merged["id"].nunique()),
        "case_leakage": leakage,
        "missing_from_server_conversion": missing_from_server,
        "extra_on_server_conversion": extra_on_server,
        "test_pixels_or_labels_read": False,
        "test_policy": (
            "sealed until architecture, checkpoint selection, thresholds and "
            "all hyperparameters are frozen"
        ),
        "validation_policy": "complete 1024x1024 ROI evaluation",
    }
    report["passed"] = bool(
        counts == EXPECTED_COUNTS
        and cohort_counts == EXPECTED_COHORT_COUNTS
        and len(merged) == 206
        and not leakage
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "splits_v2.csv"
    json_path = args.output_dir / "splits_v2_summary.json"
    splits.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    print("PUMA SHARED SPLIT V2 PASSED" if report["passed"] else "PUMA SHARED SPLIT V2 FAILED")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
