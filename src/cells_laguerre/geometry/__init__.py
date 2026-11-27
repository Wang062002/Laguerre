"""Reference geometric assignment operators."""

from .assignments import (
    balanced_sinkhorn,
    power_assignment,
    squared_distance_cost,
    target_relaxed_sinkhorn,
    voronoi_assignment,
)

__all__ = [
    "balanced_sinkhorn",
    "power_assignment",
    "squared_distance_cost",
    "target_relaxed_sinkhorn",
    "voronoi_assignment",
]
