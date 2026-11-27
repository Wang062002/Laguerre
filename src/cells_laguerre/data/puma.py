"""PUMA patch dataset with separate segmentation and geometry targets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .monuseg import _normalize_and_color_jitter, _read_tiff, _relabel_contiguously
from .targets import foreground_and_boundary


def _parse_labels(value: object) -> list[int]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    return [] if not text else [int(item) for item in text.split(";")]


def _augment_three(
    image: np.ndarray, instances: np.ndarray, geometry: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    transform = int(torch.randint(0, 8, ()).item())
    if transform >= 4:
        image = np.flip(image, axis=1)
        instances = np.flip(instances, axis=1)
        geometry = np.flip(geometry, axis=1)
    rotations = transform % 4
    if rotations:
        image = np.rot90(image, rotations, axes=(0, 1))
        instances = np.rot90(instances, rotations, axes=(0, 1))
        geometry = np.rot90(geometry, rotations, axes=(0, 1))
    return image.copy(), instances.copy(), geometry.copy()


class PUMAPatchDataset(Dataset):
    """Read PUMA patches without copying source images to patch files."""

    def __init__(self, index_csv: str | Path, role: str, augment: bool = False) -> None:
        if role not in {"train", "val"}:
            raise ValueError("PUMA development roles are train and val")
        frame = pd.read_csv(index_csv)
        self.rows = frame[frame["role"] == role].reset_index(drop=True)
        if self.rows.empty:
            raise ValueError(f"No PUMA rows for role={role!r}")
        self.role = role
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows.iloc[index]
        x, y = int(row.x), int(row.y)
        width, height = int(row.width), int(row.height)
        image = _read_tiff(str(row.image_path))[y:y + height, x:x + width]
        original = _read_tiff(str(row.label_path))[y:y + height, x:x + width]
        if image.shape[:2] != (height, width) or original.shape != (height, width):
            raise ValueError(f"Incomplete crop for {row.patch_id}")
        image = image[..., :3]
        geometry_ids = _parse_labels(row.geometry_instance_labels)
        geometry_original = np.where(np.isin(original, geometry_ids), original, 0)
        instances = _relabel_contiguously(original)
        geometry_instances = _relabel_contiguously(geometry_original)
        if self.augment:
            image, instances, geometry_instances = _augment_three(
                image, instances, geometry_instances
            )
        foreground, boundary = foreground_and_boundary(instances)
        return {
            "image": _normalize_and_color_jitter(image, self.augment),
            "instances": torch.from_numpy(np.ascontiguousarray(instances)).long(),
            "geometry_instances": torch.from_numpy(
                np.ascontiguousarray(geometry_instances)
            ).long(),
            "foreground": torch.from_numpy(foreground).unsqueeze(0),
            "boundary": torch.from_numpy(boundary).unsqueeze(0),
            "patch_id": row.patch_id,
            "image_id": row.image_id,
            "cohort": row.cohort,
            "x": x,
            "y": y,
        }
