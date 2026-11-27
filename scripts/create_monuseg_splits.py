"""Create a deterministic, patient-disjoint MoNuSeg split manifest.

Protocol v1:
- 30 challenge training images: 23 train + 7 validation (one per organ).
- 7 additional images in the downloaded 37-image archive: supplemental holdout.
- 14 challenge test images: sealed final test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
SEED = 20261021

ORGANS = {
    "breast": [
        "TCGA-A7-A13E-01Z-00-DX1", "TCGA-A7-A13F-01Z-00-DX1",
        "TCGA-AR-A1AK-01Z-00-DX1", "TCGA-AR-A1AS-01Z-00-DX1",
        "TCGA-E2-A1B5-01Z-00-DX1", "TCGA-E2-A14V-01Z-00-DX1",
    ],
    "kidney": [
        "TCGA-B0-5711-01Z-00-DX1", "TCGA-HE-7128-01Z-00-DX1",
        "TCGA-HE-7129-01Z-00-DX1", "TCGA-HE-7130-01Z-00-DX1",
        "TCGA-B0-5710-01Z-00-DX1", "TCGA-B0-5698-01Z-00-DX1",
    ],
    "liver": [
        "TCGA-18-5592-01Z-00-DX1", "TCGA-38-6178-01Z-00-DX1",
        "TCGA-49-4488-01Z-00-DX1", "TCGA-50-5931-01Z-00-DX1",
        "TCGA-21-5784-01Z-00-DX1", "TCGA-21-5786-01Z-00-DX1",
    ],
    "prostate": [
        "TCGA-G9-6336-01Z-00-DX1", "TCGA-G9-6348-01Z-00-DX1",
        "TCGA-G9-6356-01Z-00-DX1", "TCGA-G9-6363-01Z-00-DX1",
        "TCGA-CH-5767-01Z-00-DX1", "TCGA-G9-6362-01Z-00-DX1",
    ],
    "bladder": ["TCGA-DK-A2I6-01A-01-TS1", "TCGA-G2-A2EK-01A-02-TSB"],
    "colon": ["TCGA-AY-A8YK-01A-01-TS1", "TCGA-NH-A8F7-01A-01-TS1"],
    "stomach": ["TCGA-KB-A93J-01A-01-TS1", "TCGA-RD-A8N9-01A-01-TS1"],
}


def patient_id(sample_id: str) -> str:
    return "-".join(sample_id.split("-")[:3])


def deterministic_score(sample_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{sample_id}".encode()).hexdigest()


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--samples",
        type=Path,
        default=storage / "datasets/manifests/monuseg/conversion_samples.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=storage / "datasets/manifests/monuseg",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    samples = pd.read_csv(args.samples)
    official_to_organ = {
        sample_id: organ for organ, ids in ORGANS.items() for sample_id in ids
    }
    official_ids = set(official_to_organ)
    actual_train = set(samples.loc[samples["split"] == "train", "id"])
    missing = sorted(official_ids - actual_train)
    if missing:
        raise ValueError(f"Missing official training images: {missing}")

    validation_ids = {
        min(ids, key=deterministic_score) for ids in ORGANS.values()
    }
    extra_ids = actual_train - official_ids
    records = []
    for row in samples.itertuples():
        if row.split == "test":
            role = "test"
            source_group = "challenge_test_14"
            organ = "unknown_test"
        elif row.id in extra_ids:
            role = "supplemental_holdout"
            source_group = "archive_extra_7"
            organ = "unknown_extra"
        elif row.id in validation_ids:
            role = "val"
            source_group = "challenge_train_30"
            organ = official_to_organ[row.id]
        else:
            role = "train"
            source_group = "challenge_train_30"
            organ = official_to_organ[row.id]
        records.append({
            "id": row.id,
            "patient_id": patient_id(row.id),
            "role": role,
            "organ": organ,
            "source_group": source_group,
            "instances": int(row.written_instances),
            "image_path": row.image_path,
            "label_path": row.label_path,
        })

    split_df = pd.DataFrame(records).sort_values(["role", "organ", "id"])
    duplicates = split_df.groupby("patient_id")["role"].nunique()
    leaked = duplicates[duplicates > 1].index.tolist()
    if leaked:
        raise ValueError(f"Patient leakage across roles: {leaked}")

    counts = split_df.groupby("role").size().to_dict()
    expected = {"train": 23, "val": 7, "supplemental_holdout": 7, "test": 14}
    passed = counts == expected and not leaked
    organ_table = (
        split_df[split_df["role"].isin(["train", "val"])]
        .groupby(["organ", "role"])
        .size()
        .unstack(fill_value=0)
        .to_dict(orient="index")
    )
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "monuseg_split_v1",
        "selection_seed": SEED,
        "selection_method": "minimum SHA256(seed:id) within each organ",
        "counts": counts,
        "expected_counts": expected,
        "organ_counts_official_30": organ_table,
        "validation_ids": sorted(validation_ids),
        "extra_archive_ids": sorted(extra_ids),
        "patient_leakage": leaked,
        "test_policy": "sealed until model and hyperparameters are frozen",
        "supplemental_holdout_policy": "not used for training or hyperparameter selection",
        "passed": passed,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "splits_v1.csv"
    json_path = args.output_dir / "splits_v1_summary.json"
    split_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
