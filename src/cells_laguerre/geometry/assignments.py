"""Small, auditable CPU references for Voronoi, power and transport."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def squared_distance_cost(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    if points.ndim != 2 or centers.ndim != 2 or points.shape[1] != centers.shape[1]:
        raise ValueError("points and centers must be two-dimensional with matching coordinates")
    return np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)


def voronoi_assignment(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Assign each point to its nearest centre (equal-weight power diagram)."""
    return np.argmin(squared_distance_cost(points, centers), axis=1)


def power_assignment(
    points: np.ndarray, centers: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Assign by squared distance minus one additive weight per centre."""
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (len(centers),):
        raise ValueError("weights must contain one value per centre")
    return np.argmin(squared_distance_cost(points, centers) - weights[None, :], axis=1)


def balanced_sinkhorn(
    cost: np.ndarray,
    capacities: np.ndarray,
    epsilon: float = 1.0,
    iterations: int = 500,
    tolerance: float = 1e-9,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Solve a small entropic balanced transport problem in the log domain.

    Every point supplies one unit of mass. The requested capacities must be
    positive and sum to the number of points. This is a CPU reference, not the
    later local/windowed training implementation.
    """
    cost = np.asarray(cost, dtype=np.float64)
    capacities = np.asarray(capacities, dtype=np.float64)
    if cost.ndim != 2 or capacities.shape != (cost.shape[1],):
        raise ValueError("cost must be [points, centres] and capacities [centres]")
    if epsilon <= 0 or iterations <= 0:
        raise ValueError("epsilon and iterations must be positive")
    if np.any(capacities <= 0):
        raise ValueError("all capacities must be positive")
    if not np.isclose(capacities.sum(), cost.shape[0], rtol=0, atol=1e-8):
        raise ValueError("capacities must sum to the number of points")

    log_kernel = -cost / epsilon
    log_source = np.zeros(cost.shape[0], dtype=np.float64)
    log_target = np.log(capacities)
    log_u = np.zeros(cost.shape[0], dtype=np.float64)
    log_v = np.zeros(cost.shape[1], dtype=np.float64)
    converged_at = iterations
    for step in range(1, iterations + 1):
        log_u = log_source - logsumexp(log_kernel + log_v[None, :], axis=1)
        log_v = log_target - logsumexp(log_kernel + log_u[:, None], axis=0)
        if step % 10 == 0 or step == iterations:
            plan = np.exp(log_u[:, None] + log_kernel + log_v[None, :])
            row_error = float(np.max(np.abs(plan.sum(axis=1) - 1.0)))
            column_error = float(np.max(np.abs(plan.sum(axis=0) - capacities)))
            if max(row_error, column_error) <= tolerance:
                converged_at = step
                break
    plan = np.exp(log_u[:, None] + log_kernel + log_v[None, :])
    diagnostics = {
        "iterations": converged_at,
        "row_max_abs_error": float(np.max(np.abs(plan.sum(axis=1) - 1.0))),
        "capacity_max_abs_error": float(
            np.max(np.abs(plan.sum(axis=0) - capacities))
        ),
    }
    return plan, diagnostics


def target_relaxed_sinkhorn(
    cost: np.ndarray,
    capacities: np.ndarray,
    epsilon: float = 1.0,
    capacity_penalty: float = 10.0,
    iterations: int = 500,
    tolerance: float = 1e-9,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Transport every point while softly encouraging requested capacities.

    The source marginal remains one unit per point.  The target marginal is
    relaxed with a KL penalty, so its requested total need not equal the
    number of available points.  This is useful for truncated windows, but it
    cannot invent a missing centre and is not a substitute for centre recall.
    """
    cost = np.asarray(cost, dtype=np.float64)
    capacities = np.asarray(capacities, dtype=np.float64)
    if cost.ndim != 2 or capacities.shape != (cost.shape[1],):
        raise ValueError("cost must be [points, centres] and capacities [centres]")
    if epsilon <= 0 or capacity_penalty <= 0 or iterations <= 0:
        raise ValueError("epsilon, capacity_penalty and iterations must be positive")
    if np.any(capacities <= 0):
        raise ValueError("all capacities must be positive")

    log_kernel = -cost / epsilon
    log_target = np.log(capacities)
    relaxation = capacity_penalty / (capacity_penalty + epsilon)
    log_u = np.zeros(cost.shape[0], dtype=np.float64)
    log_v = np.zeros(cost.shape[1], dtype=np.float64)
    converged_at = iterations
    previous_target = None
    for step in range(1, iterations + 1):
        log_u = -logsumexp(log_kernel + log_v[None, :], axis=1)
        log_v = relaxation * (
            log_target - logsumexp(log_kernel + log_u[:, None], axis=0)
        )
        if step % 10 == 0 or step == iterations:
            # Recompute the source scaling so every pixel still contributes
            # exactly one unit after the latest relaxed target update.
            log_u = -logsumexp(log_kernel + log_v[None, :], axis=1)
            plan = np.exp(log_u[:, None] + log_kernel + log_v[None, :])
            target = plan.sum(axis=0)
            row_error = float(np.max(np.abs(plan.sum(axis=1) - 1.0)))
            target_change = (
                np.inf
                if previous_target is None
                else float(np.max(np.abs(target - previous_target)))
            )
            previous_target = target
            if row_error <= tolerance and target_change <= tolerance:
                converged_at = step
                break

    plan = np.exp(log_u[:, None] + log_kernel + log_v[None, :])
    achieved = plan.sum(axis=0)
    diagnostics = {
        "iterations": converged_at,
        "row_max_abs_error": float(np.max(np.abs(plan.sum(axis=1) - 1.0))),
        "capacity_max_abs_residual": float(np.max(np.abs(achieved - capacities))),
        "capacity_relative_l1_residual": float(
            np.sum(np.abs(achieved - capacities)) / capacities.sum()
        ),
        "requested_capacity_sum": float(capacities.sum()),
        "transported_mass": float(plan.sum()),
    }
    return plan, diagnostics
