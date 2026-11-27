"""Calibrate direct log-area supervision before attaching transport to a CNN."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cells_laguerre.geometry.torch_transport import (  # noqa: E402
    squared_distance_cost_torch,
    target_relaxed_sinkhorn_torch,
)


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
SEED = 20261021


def make_scene(device: torch.device) -> tuple[torch.Tensor, ...]:
    yy, xx = torch.meshgrid(
        torch.arange(64, device=device),
        torch.arange(96, device=device),
        indexing="ij",
    )
    centers = torch.tensor(
        [[31.0, 25.0], [33.0, 49.0], [30.0, 73.0]], device=device
    )
    radii = torch.tensor([17.0, 10.0, 14.0], device=device)
    all_points = torch.stack([yy.flatten(), xx.flatten()], dim=1).float()
    cost = squared_distance_cost_torch(all_points, centers)
    points = all_points[torch.any(cost <= radii.square()[None, :], dim=1)]
    truth = torch.argmin(
        squared_distance_cost_torch(points, centers) - radii.square()[None, :],
        dim=1,
    )
    capacities = torch.bincount(truth, minlength=3).float()
    return points, truth, centers, capacities


def run_trial(
    points: torch.Tensor,
    truth: torch.Tensor,
    true_centers: torch.Tensor,
    true_capacities: torch.Tensor,
    area_weight: float,
) -> dict[str, object]:
    torch.manual_seed(SEED)
    device = points.device
    centers = torch.nn.Parameter(
        true_centers + torch.tensor([[4.0, -3.0], [-3.0, 4.0], [3.0, 3.0]], device=device)
    )
    log_capacities = torch.nn.Parameter(
        torch.log(true_capacities * torch.tensor([1.25, 0.70, 1.15], device=device))
    )
    optimizer = torch.optim.Adam([centers, log_capacities], lr=0.08)
    initial_loss = None
    final_loss = None
    finite_gradients = True
    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        plan = target_relaxed_sinkhorn_torch(
            squared_distance_cost_torch(points, centers),
            torch.exp(log_capacities),
            epsilon=20.0,
            capacity_penalty=40.0,
            iterations=40,
        )
        assignment_loss = -torch.log(
            plan[torch.arange(len(points), device=device), truth].clamp_min(1e-8)
        ).mean()
        area_loss = F.smooth_l1_loss(log_capacities, torch.log(true_capacities))
        center_loss = F.smooth_l1_loss(centers, true_centers)
        loss = assignment_loss + area_weight * area_loss + 0.05 * center_loss
        loss.backward()
        finite_gradients &= bool(
            torch.all(torch.isfinite(centers.grad))
            and torch.all(torch.isfinite(log_capacities.grad))
        )
        optimizer.step()
        if initial_loss is None:
            initial_loss = float(loss.detach())
        final_loss = float(loss.detach())

    with torch.no_grad():
        capacities = torch.exp(log_capacities)
        plan = target_relaxed_sinkhorn_torch(
            squared_distance_cost_torch(points, centers),
            capacities,
            epsilon=20.0,
            capacity_penalty=40.0,
            iterations=80,
        )
        capacity_ape = torch.abs(capacities - true_capacities) / true_capacities
        return {
            "area_loss_weight": area_weight,
            "predicted_capacities": capacities.cpu().tolist(),
            "capacity_ape": capacity_ape.cpu().tolist(),
            "capacity_mape": float(capacity_ape.mean()),
            "capacity_sum_ratio": float(capacities.sum() / true_capacities.sum()),
            "center_error_px": float(
                torch.linalg.vector_norm(centers - true_centers, dim=1).mean()
            ),
            "hard_assignment_accuracy": float((plan.argmax(dim=1) == truth).float().mean()),
            "row_max_abs_error": float(torch.max(torch.abs(plan.sum(dim=1) - 1.0))),
            "loss_ratio": final_loss / initial_loss,
            "finite_gradients": finite_gradients,
        }


def main() -> int:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    output_dir = storage / "runs/p1/transport_calibration_v1"
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    points, truth, centers, capacities = make_scene(device)
    trials = [
        run_trial(points, truth, centers, capacities, weight)
        for weight in (0.1, 1.0, 5.0)
    ]
    eligible = [
        row
        for row in trials
        if row["hard_assignment_accuracy"] > 0.95
        and row["center_error_px"] < 2.0
        and row["finite_gradients"]
    ]
    selected = min(eligible, key=lambda row: row["capacity_mape"]) if eligible else None
    passed = bool(
        selected is not None
        and selected["capacity_mape"] < 0.15
        and selected["row_max_abs_error"] < 1e-5
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "p1_transport_calibration_v1",
        "purpose": "loss calibration on synthetic data; not a scientific result",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "points": len(points),
        "true_capacities": capacities.cpu().tolist(),
        "trials": trials,
        "selection_rule": "minimum capacity MAPE among trials with accuracy > 0.95, center error < 2 px, finite gradients",
        "selected": selected,
        "sealed_test_read": False,
        "supplemental_holdout_read": False,
        "passed": passed,
    }
    output = output_dir / "summary.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {output}")
    print("P1 TRANSPORT CALIBRATION PASSED" if passed else "P1 TRANSPORT CALIBRATION FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
