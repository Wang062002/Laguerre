import torch

from cells_laguerre.geometry.torch_transport import (
    squared_distance_cost_torch,
    target_relaxed_sinkhorn_torch,
)


def test_relaxed_transport_rows_sum_to_one():
    points = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    centers = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    plan = target_relaxed_sinkhorn_torch(
        squared_distance_cost_torch(points, centers),
        torch.tensor([5.0, 5.0]),
        epsilon=1.0,
        capacity_penalty=5.0,
        iterations=40,
    )
    assert torch.allclose(plan.sum(dim=1), torch.ones(4), atol=1e-6)
    assert torch.isclose(plan.sum(), torch.tensor(4.0), atol=1e-6)


def test_gradients_reach_centers_and_log_capacities():
    points = torch.tensor([[0.0, 0.0], [0.0, 2.0], [2.0, 0.0], [2.0, 2.0]])
    centers = torch.tensor([[0.2, 0.1], [1.8, 1.9]], requires_grad=True)
    log_capacities = torch.log(torch.tensor([2.5, 1.5])).requires_grad_()
    plan = target_relaxed_sinkhorn_torch(
        squared_distance_cost_torch(points, centers),
        torch.exp(log_capacities),
        epsilon=2.0,
        capacity_penalty=10.0,
        iterations=30,
    )
    loss = -torch.log(plan[[0, 3], [0, 1]].clamp_min(1e-8)).mean()
    loss.backward()
    assert centers.grad is not None and torch.all(torch.isfinite(centers.grad))
    assert log_capacities.grad is not None
    assert torch.all(torch.isfinite(log_capacities.grad))
    assert float(centers.grad.abs().sum()) > 0
    assert float(log_capacities.grad.abs().sum()) > 0
