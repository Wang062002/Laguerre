import numpy as np

from cells_laguerre.geometry import (
    balanced_sinkhorn,
    power_assignment,
    squared_distance_cost,
    target_relaxed_sinkhorn,
    voronoi_assignment,
)


def test_equal_weights_reduce_power_to_voronoi():
    yy, xx = np.mgrid[0:20, 0:20]
    points = np.stack([yy.ravel(), xx.ravel()], axis=1)
    centers = np.array([[6.0, 10.0], [14.0, 10.0]])
    assert np.array_equal(
        voronoi_assignment(points, centers),
        power_assignment(points, centers, np.array([4.0, 4.0])),
    )


def test_disk_weights_move_boundary_toward_smaller_disk():
    points = np.stack(np.mgrid[0:41, 0:61], axis=-1).reshape(-1, 2)
    centers = np.array([[20.0, 19.0], [20.0, 39.0]])
    radii = np.array([13.0, 8.0])
    voronoi = voronoi_assignment(points, centers)
    power = power_assignment(points, centers, radii**2)
    assert np.count_nonzero(power == 0) > np.count_nonzero(voronoi == 0)


def test_balanced_sinkhorn_satisfies_rows_and_capacities():
    yy, xx = np.mgrid[0:12, 0:12]
    points = np.stack([yy.ravel(), xx.ravel()], axis=1)
    centers = np.array([[3.0, 3.0], [8.0, 8.0]])
    capacities = np.array([55.0, len(points) - 55.0])
    plan, diagnostics = balanced_sinkhorn(
        squared_distance_cost(points, centers), capacities, epsilon=4.0
    )
    assert np.max(np.abs(plan.sum(axis=1) - 1.0)) < 1e-8
    assert np.max(np.abs(plan.sum(axis=0) - capacities)) < 1e-8
    assert diagnostics["capacity_max_abs_error"] < 1e-8


def test_invalid_capacity_total_is_rejected():
    cost = np.ones((10, 2))
    try:
        balanced_sinkhorn(cost, np.array([4.0, 5.0]))
    except ValueError as error:
        assert "sum" in str(error)
    else:
        raise AssertionError("invalid total capacity was accepted")


def test_target_relaxed_sinkhorn_accepts_infeasible_window_capacity():
    yy, xx = np.mgrid[0:8, 0:8]
    points = np.stack([yy.ravel(), xx.ravel()], axis=1)
    centers = np.array([[2.0, 2.0], [6.0, 6.0]])
    requested = np.array([60.0, 60.0])
    plan, diagnostics = target_relaxed_sinkhorn(
        squared_distance_cost(points, centers),
        requested,
        epsilon=4.0,
        capacity_penalty=20.0,
    )
    assert np.max(np.abs(plan.sum(axis=1) - 1.0)) < 1e-8
    assert np.isclose(plan.sum(), len(points))
    assert diagnostics["requested_capacity_sum"] == 120.0
    assert diagnostics["transported_mass"] == len(points)


def test_target_relaxation_strength_changes_capacity_residual():
    yy, xx = np.mgrid[0:8, 0:8]
    points = np.stack([yy.ravel(), xx.ravel()], axis=1)
    centers = np.array([[2.0, 2.0], [6.0, 6.0]])
    requested = np.array([50.0, 14.0])
    cost = squared_distance_cost(points, centers)
    _, weak = target_relaxed_sinkhorn(
        cost, requested, epsilon=4.0, capacity_penalty=1.0
    )
    _, strong = target_relaxed_sinkhorn(
        cost, requested, epsilon=4.0, capacity_penalty=100.0
    )
    assert strong["capacity_max_abs_residual"] < weak["capacity_max_abs_residual"]
