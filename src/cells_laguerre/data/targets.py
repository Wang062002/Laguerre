"""Training targets derived from an integer instance-label image."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation


def foreground_and_boundary(
    instances: np.ndarray, boundary_dilation: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Return nuclear foreground and an inner contour separating instances.

    Boundary pixels always remain inside the foreground. A one-pixel dilation
    makes the rare contour class easier to learn without changing instances.
    """
    if instances.ndim != 2:
        raise ValueError(f"Expected a 2-D instance mask, got {instances.shape}")
    foreground = instances > 0
    boundary = np.zeros_like(foreground)

    shifted = np.zeros_like(instances)
    shifted[1:] = instances[:-1]
    boundary |= foreground & (instances != shifted)
    shifted.fill(0)
    shifted[:-1] = instances[1:]
    boundary |= foreground & (instances != shifted)
    shifted.fill(0)
    shifted[:, 1:] = instances[:, :-1]
    boundary |= foreground & (instances != shifted)
    shifted.fill(0)
    shifted[:, :-1] = instances[:, 1:]
    boundary |= foreground & (instances != shifted)

    if boundary_dilation > 0:
        boundary = binary_dilation(boundary, iterations=boundary_dilation) & foreground
    return foreground.astype(np.float32), boundary.astype(np.float32)
