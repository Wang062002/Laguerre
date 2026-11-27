"""MoNuSeg patch dataset backed by the post-split coordinate index."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
from torch.utils.data import Dataset

from .targets import foreground_and_boundary


@lru_cache(maxsize=32)
def _read_tiff(path: str) -> np.ndarray:
    """Decode each source TIFF once per DataLoader worker."""
    return tifffile.imread(path)


def _relabel_contiguously(mask: np.ndarray) -> np.ndarray:
    """Map visible positive instance IDs to 1..N while preserving background 0."""
    result = np.zeros(mask.shape, dtype=np.int64)
    for new_id, old_id in enumerate(np.unique(mask[mask > 0]), start=1):
        result[mask == old_id] = new_id
    return result


def _geometric_augmentation(
    image: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the same lossless right-angle transform to image and labels."""
    transform = int(torch.randint(0, 8, ()).item())
    if transform >= 4:
        image = np.flip(image, axis=1)
        mask = np.flip(mask, axis=1)
    rotations = transform % 4
    if rotations:
        image = np.rot90(image, rotations, axes=(0, 1))
        mask = np.rot90(mask, rotations, axes=(0, 1))
    return image.copy(), mask.copy()


def _normalize_and_color_jitter(image: np.ndarray, augment: bool) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()
    if np.issubdtype(image.dtype, np.integer):
        tensor /= float(np.iinfo(image.dtype).max)
    elif float(tensor.max()) > 1.0:
        tensor /= 255.0
    if augment:
        channel_gain = 0.90 + 0.20 * torch.rand((3, 1, 1))
        brightness = -0.04 + 0.08 * torch.rand(())
        gamma = 0.90 + 0.20 * torch.rand(())
        tensor = torch.clamp(tensor * channel_gain + brightness, 0.0, 1.0)
        tensor = torch.pow(tensor, gamma)
    return tensor


class MoNuSegPatchDataset(Dataset):
    """Read indexed train/val patches without making physical image copies."""

    def __init__(self, index_csv: str | Path, role: str, augment: bool = False) -> None:
        if role not in {"train", "val"}:
            raise ValueError("Only train and val roles are allowed by the development protocol")
        frame = pd.read_csv(index_csv)
        self.rows = frame[frame["role"] == role].reset_index(drop=True)
        if self.rows.empty:
            raise ValueError(f"No rows for role={role!r} in {index_csv}")
        forbidden = frame[frame["role"].isin(["test", "supplemental_holdout"])]
        if not forbidden.empty:
            raise ValueError("Patch index unexpectedly contains sealed or supplemental samples")
        self.role = role
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows.iloc[index]
        x, y = int(row.x), int(row.y)
        width, height = int(row.width), int(row.height)

        image = _read_tiff(str(row.image_path))
        instances = _read_tiff(str(row.label_path))
        image = image[y:y + height, x:x + width]
        instances = instances[y:y + height, x:x + width]
        if image.shape[:2] != (height, width) or instances.shape != (height, width):
            raise ValueError(f"Incomplete crop for {row.patch_id}")
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=2)
        if image.ndim != 3 or image.shape[2] < 3:
            raise ValueError(f"Unexpected image shape for {row.patch_id}: {image.shape}")
        image = image[..., :3]
        instances = _relabel_contiguously(instances)
        if self.augment:
            image, instances = _geometric_augmentation(image, instances)

        image_tensor = _normalize_and_color_jitter(image, self.augment)
        instance_tensor = torch.from_numpy(np.ascontiguousarray(instances)).long()
        foreground, boundary = foreground_and_boundary(instances)
        return {
            "image": image_tensor,
            "instances": instance_tensor,
            "foreground": torch.from_numpy(foreground).unsqueeze(0),
            "boundary": torch.from_numpy(boundary).unsqueeze(0),
            "patch_id": row.patch_id,
            "image_id": row.image_id,
            "organ": row.organ,
            "x": x,
            "y": y,
        }


class MoNuSegFullImageDataset(Dataset):
    """Load only complete validation images according to the sealed split manifest."""

    def __init__(self, split_csv: str | Path, role: str = "val") -> None:
        if role != "val":
            raise ValueError("Full-image development loader is restricted to validation")
        frame = pd.read_csv(split_csv)
        self.rows = frame[frame["role"] == role].reset_index(drop=True)
        if len(self.rows) != 7:
            raise ValueError(f"Expected 7 validation images, found {len(self.rows)}")
        self.role = role

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows.iloc[index]
        image = _read_tiff(str(row.image_path))
        instances = _read_tiff(str(row.label_path)).astype(np.int64, copy=False)
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=2)
        image = image[..., :3]
        foreground, boundary = foreground_and_boundary(instances)
        return {
            "image": _normalize_and_color_jitter(image, augment=False),
            "instances": torch.from_numpy(np.ascontiguousarray(instances)).long(),
            "foreground": torch.from_numpy(foreground).unsqueeze(0),
            "boundary": torch.from_numpy(boundary).unsqueeze(0),
            "image_id": row.id,
            "organ": row.organ,
        }
