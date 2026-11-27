# PUMA shared split-v2 protocol update

This update changes only dataset-role indexing. It does not retrain a model and
does not read test pixels or labels.

Canonical dataset:

- Repository: `https://github.com/ZiyunCAO/Puma_Dataset`
- Commit: `1e66208425f8fd45d0a0ade383ef072fd9e02362`
- Train/validation/test: 144/21/41 ROIs
- Cohort balance: train 72/72, validation 11/10, test 20/21

The server already contains the audited official PUMA v5 data. Therefore only
the small locked `manifest.csv` is downloaded from GitHub; images and masks are
referenced from the existing server conversion. This avoids duplicating the
large context images while preserving exactly the same ROI identities and roles
for both project members.

## Server commands

Run from the project repository after copying this update into it:

```bash
cd /home/Jiali_Wang/workspace/cells-laguerre
conda activate cells-laguerre
source configs/paths.server.env

SHARED_DIR=/media/Jiali_Wang/Data/cells-laguerre/datasets/shared/puma_split_7_1_2_seed42
MANIFEST_DIR=/media/Jiali_Wang/Data/cells-laguerre/datasets/manifests/puma/split_v2_70_10_20
mkdir -p "$SHARED_DIR" "$MANIFEST_DIR"

curl -L --fail \
  https://raw.githubusercontent.com/ZiyunCAO/Puma_Dataset/1e66208425f8fd45d0a0ade383ef072fd9e02362/manifest.csv \
  -o "$SHARED_DIR/manifest.csv"

python scripts/import_puma_shared_split.py \
  --shared-manifest "$SHARED_DIR/manifest.csv" \
  2>&1 | tee "$MANIFEST_DIR/import_console.log"

python scripts/prepare_puma_patches_v2.py \
  2>&1 | tee "$MANIFEST_DIR/patch_console.log"

python scripts/smoke_test_puma_loader_v2.py \
  --index "$MANIFEST_DIR/patches_v2.csv" \
  --output /media/Jiali_Wang/Data/cells-laguerre/runs/data_checks/puma_loader_smoke_split_v2.json
```

Expected terminal markers:

- `PUMA SHARED SPLIT V2 PASSED`
- `PUMA PATCH INDEX V2 PASSED`
- `PUMA LOADER SMOKE V2 PASSED`

Do not use the former `splits_v1.csv`, `patches_v1.csv`, or pre-split
checkpoints as split-v2 final results.
