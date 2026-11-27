"""Memory-forward inference paths for complete PUMA ROIs.

The original split-v2 evidence uses 256-pixel patches with stride 128.  This
module keeps that behavior available while adding native fully-convolutional
ROI inference and larger tiles.  Images are normalized and transferred once,
which deliberately trades additional device memory for lower Python and PCIe
overhead.
"""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F


SCALAR_HEADS = ("foreground", "center", "log_area_normalized")


@dataclass(frozen=True)
class InferenceSpec:
    """A prespecified neural-inference configuration."""

    name: str
    patch_size: int | None
    stride: int | None
    batch_size: int = 1
    amp: bool = False
    reflect_pad: int = 0
    include_embedding: bool = False

    def __post_init__(self) -> None:
        if self.patch_size is None:
            if self.stride is not None:
                raise ValueError("native full-ROI inference does not use stride")
            if self.batch_size != 1:
                raise ValueError("native full-ROI inference requires batch_size=1")
        else:
            if self.patch_size <= 0:
                raise ValueError("patch_size must be positive")
            if self.stride is None or not 0 < self.stride <= self.patch_size:
                raise ValueError("tiled inference requires 0 < stride <= patch_size")
            if self.reflect_pad:
                raise ValueError("reflect_pad is only supported for native full-ROI inference")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.reflect_pad < 0:
            raise ValueError("reflect_pad must be non-negative")


def positions_for(length: int, patch_size: int, stride: int) -> list[int]:
    """Cover an axis exactly, including a final edge-aligned tile."""
    values = list(range(0, max(length - patch_size, 0) + 1, stride))
    final = max(length - patch_size, 0)
    if not values or values[-1] != final:
        values.append(final)
    return values


def _image_tensor(image: np.ndarray, device: torch.device) -> torch.Tensor:
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(f"expected HxWxC image with at least three channels, got {image.shape}")
    rgb = np.ascontiguousarray(image[..., :3])
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float()
    if tensor.numel() and float(tensor.max()) > 1.0:
        tensor = tensor / 255.0
    return tensor.to(device, non_blocking=True)


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _selected_heads(prediction: dict[str, torch.Tensor], include_embedding: bool):
    keys = list(SCALAR_HEADS)
    if include_embedding:
        keys.append("embedding")
    missing = [key for key in keys if key not in prediction]
    if missing:
        raise KeyError(f"model prediction is missing heads: {missing}")
    return keys


def _native(
    model: torch.nn.Module,
    image: torch.Tensor,
    spec: InferenceSpec,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    height, width = image.shape[-2:]
    pad = int(spec.reflect_pad)
    model_input = image[None]
    if pad:
        if pad >= min(height, width):
            raise ValueError("reflect_pad must be smaller than both image dimensions")
        model_input = F.pad(model_input, (pad, pad, pad, pad), mode="reflect")
    with _autocast(device, spec.amp):
        prediction = model(model_input)
    keys = _selected_heads(prediction, spec.include_embedding)
    result = {}
    for key in keys:
        value = prediction[key][0]
        if pad:
            value = value[..., pad:pad + height, pad:pad + width]
        result[key] = value.float()
    if spec.include_embedding:
        result["embedding"] = F.normalize(result["embedding"], dim=0, eps=1e-6)
    return result


def _blend_window(size: int, device: torch.device) -> torch.Tensor:
    one = torch.hann_window(size, periodic=False, device=device).clamp_min(0.10)
    return one[:, None] * one[None, :]


def _tiled(
    model: torch.nn.Module,
    image: torch.Tensor,
    spec: InferenceSpec,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    assert spec.patch_size is not None and spec.stride is not None
    patch_size, stride = int(spec.patch_size), int(spec.stride)
    height, width = image.shape[-2:]
    if patch_size > min(height, width):
        raise ValueError("patch_size cannot exceed the shorter image dimension")
    positions = [
        (y, x)
        for y in positions_for(height, patch_size, stride)
        for x in positions_for(width, patch_size, stride)
    ]
    weight = (
        _blend_window(patch_size, device)
        if stride < patch_size
        else torch.ones((patch_size, patch_size), device=device)
    )
    denominator = torch.zeros((height, width), device=device)
    accumulator: dict[str, torch.Tensor] | None = None
    for start in range(0, len(positions), spec.batch_size):
        selected = positions[start:start + spec.batch_size]
        batch = torch.stack([
            image[:, y:y + patch_size, x:x + patch_size] for y, x in selected
        ])
        with _autocast(device, spec.amp):
            prediction = model(batch)
        keys = _selected_heads(prediction, spec.include_embedding)
        if accumulator is None:
            accumulator = {}
            for key in keys:
                channels = prediction[key].shape[1:-2]
                accumulator[key] = torch.zeros(
                    (*channels, height, width), device=device, dtype=torch.float32
                )
        for offset, (y, x) in enumerate(selected):
            for key in keys:
                accumulator[key][..., y:y + patch_size, x:x + patch_size] += (
                    prediction[key][offset].float() * weight
                )
            denominator[y:y + patch_size, x:x + patch_size] += weight
    if accumulator is None or bool((denominator == 0).any()):
        raise RuntimeError("tiled inference left uncovered pixels")
    result = {key: value / denominator for key, value in accumulator.items()}
    if spec.include_embedding:
        result["embedding"] = F.normalize(result["embedding"], dim=0, eps=1e-6)
    return result


@torch.inference_mode()
def infer_roi(
    model: torch.nn.Module,
    image: np.ndarray,
    spec: InferenceSpec,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Infer one ROI under a fixed native or tiled configuration."""
    normalized = _image_tensor(image, device)
    if spec.patch_size is None:
        return _native(model, normalized, spec, device)
    return _tiled(model, normalized, spec, device)
