"""Differentiable target-relaxed transport used by the P1 prototype."""

from __future__ import annotations

import torch


def squared_distance_cost_torch(
    points: torch.Tensor, centers: torch.Tensor
) -> torch.Tensor:
    if points.ndim != 2 or centers.ndim != 2 or points.shape[1] != centers.shape[1]:
        raise ValueError("points and centers must be 2-D with matching coordinates")
    return torch.sum((points[:, None, :] - centers[None, :, :]) ** 2, dim=2)


def target_relaxed_sinkhorn_torch(
    cost: torch.Tensor,
    capacities: torch.Tensor,
    *,
    epsilon: float = 20.0,
    capacity_penalty: float = 20.0,
    iterations: int = 50,
) -> torch.Tensor:
    """Return a differentiable pixel-to-centre transport plan.

    Each row is normalized to one unit, while target capacities are encouraged
    through a KL-relaxed Sinkhorn update. Fixed iterations keep the training
    graph deterministic. Capacities may sum to a value different from the
    number of pixels, as required for cropped local windows.
    """
    if cost.ndim != 2 or capacities.shape != (cost.shape[1],):
        raise ValueError("cost must be [points, centres] and capacities [centres]")
    if epsilon <= 0 or capacity_penalty <= 0 or iterations <= 0:
        raise ValueError("epsilon, capacity_penalty and iterations must be positive")
    if not torch.all(torch.isfinite(cost)) or not torch.all(torch.isfinite(capacities)):
        raise ValueError("cost and capacities must be finite")
    if torch.any(capacities <= 0):
        raise ValueError("all capacities must be positive")

    log_kernel = -cost / epsilon
    log_target = torch.log(capacities)
    relaxation = capacity_penalty / (capacity_penalty + epsilon)
    log_u = torch.zeros(cost.shape[0], dtype=cost.dtype, device=cost.device)
    log_v = torch.zeros(cost.shape[1], dtype=cost.dtype, device=cost.device)
    for _ in range(iterations):
        log_u = -torch.logsumexp(log_kernel + log_v[None, :], dim=1)
        log_v = relaxation * (
            log_target - torch.logsumexp(log_kernel + log_u[:, None], dim=0)
        )
    log_u = -torch.logsumexp(log_kernel + log_v[None, :], dim=1)
    return torch.exp(log_u[:, None] + log_kernel + log_v[None, :])
