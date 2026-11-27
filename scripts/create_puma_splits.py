"""Create a deterministic cohort-balanced PUMA development split."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
SEED = 20261022


def score(sample_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{sample_id}".encode()).hexdigest()


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--samples",
        type=Path,
        default=storage / "datasets/manifests/puma/conversion_samples.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=storage / "datasets/manifests/puma"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    samples = pd.read_csv(args.samples)
    expected = {"primary": 103, "metastatic": 103}
    cohort_counts = samples.groupby("cohort").size().to_dict()
    if cohort_counts != expected:
        raise ValueError(f"Unexpected cohort counts: {cohort_counts}")

    validation_ids: set[str] = set()
    for cohort, group in samples.groupby("cohort"):
        ordered = sorted(group["id"].tolist(), key=score)
        validation_ids.update(ordered[:21])

    splits = samples.copy()
    splits["case_id"] = splits["id"]
    splits["role"] = splits["id"].map(
        lambda sample_id: "val" if sample_id in validation_ids else "train"
    )
    columns = [
        "id", "case_id", "cohort", "role", "written_instances",
        "border_instances", "area_supervision_eligible_instances",
        "image_path", "label_path",
    ]
    splits = splits[columns].sort_values(["role", "cohort", "id"])
    counts = splits.groupby("role").size().to_dict()
    by_cohort = (
        splits.groupby(["cohort", "role"]).size().unstack(fill_value=0).to_dict(orient="index")
    )
    leakage = (
        splits.groupby("case_id")["role"].nunique().loc[lambda values: values > 1].index.tolist()
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_split_v1",
        "selection_seed": SEED,
        "selection_method": "21 minimum SHA256(seed:id) values per cohort assigned to validation",
        "counts": counts,
        "expected_counts": {"train": 164, "val": 42},
        "cohort_role_counts": by_cohort,
        "validation_ids": sorted(validation_ids),
        "case_leakage": leakage,
        "hidden_challenge_test_read": False,
        "validation_policy": "complete 1024x1024 ROI evaluation; patches are training/debug units only",
        "note": "The public v5 release provides one ROI identifier per released specimen and no separate patient identifier.",
    }
    report["passed"] = (
        counts == {"train": 164, "val": 42}
        and by_cohort == {
            "metastatic": {"train": 82, "val": 21},
            "primary": {"train": 82, "val": 21},
        }
        and not leakage
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "splits_v1.csv"
    json_path = args.output_dir / "splits_v1_summary.json"
    splits.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    print("PUMA SPLIT PASSED" if report["passed"] else "PUMA SPLIT FAILED")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
