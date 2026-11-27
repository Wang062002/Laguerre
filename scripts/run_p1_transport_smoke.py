"""Optimize centres and capacities through the differentiable P1 transport."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cells_laguerre.geometry.torch_transport import (  # noqa: E402
    squared_distance_cost_torch,
    target_relaxed_sinkhorn_torch,
)


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
SEED = 20261021


def main() -> int:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    output_dir = storage / "runs/p1/transport_gradient_smoke_v1"
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    yy, xx = torch.meshgrid(
        torch.arange(64, device=device),
        torch.arange(96, device=device),
        indexing="ij",
    )
    true_centers = torch.tensor(
        [[31.0, 25.0], [33.0, 49.0], [30.0, 73.0]], device=device
    )
    radii = torch.tensor([17.0, 10.0, 14.0], device=device)
    all_points = torch.stack([yy.flatten(), xx.flatten()], dim=1).float()
    full_cost = squared_distance_cost_torch(all_points, true_centers)
    foreground = torch.any(full_cost <= radii.square()[None, :], dim=1)
    points = all_points[foreground]
    truth = torch.argmin(
        squared_distance_cost_torch(points, true_centers) - radii.square()[None, :],
        dim=1,
    )
    true_capacities = torch.bincount(truth, minlength=3).float()

    centers = torch.nn.Parameter(
        true_centers + torch.tensor([[4.0, -3.0], [-3.0, 4.0], [3.0, 3.0]], device=device)
    )
    log_capacities = torch.nn.Parameter(
        torch.log(true_capacities * torch.tensor([1.25, 0.70, 1.15], device=device))
    )
    optimizer = torch.optim.Adam([centers, log_capacities], lr=0.08)
    history = []
    finite_gradients = True
    initial_center_error = float(torch.linalg.vector_norm(centers - true_centers, dim=1).mean())

    for step in range(1, 121):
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
        area_loss = torch.nn.functional.smooth_l1_loss(
            log_capacities, torch.log(true_capacities)
        )
        center_loss = torch.nn.functional.smooth_l1_loss(centers, true_centers)
        loss = assignment_loss + 0.1 * area_loss + 0.05 * center_loss
        loss.backward()
        finite_gradients &= bool(
            torch.all(torch.isfinite(centers.grad))
            and torch.all(torch.isfinite(log_capacities.grad))
        )
        optimizer.step()
        if step == 1 or step % 20 == 0:
            record = {
                "step": step,
                "loss": float(loss.detach()),
                "assignment_loss": float(assignment_loss.detach()),
                "area_loss": float(area_loss.detach()),
                "center_loss": float(center_loss.detach()),
            }
            history.append(record)
            print(
                f"step={step:03d} loss={record['loss']:.6f} "
                f"assignment={record['assignment_loss']:.6f} "
                f"area={record['area_loss']:.6f} center={record['center_loss']:.6f}"
            )

    with torch.no_grad():
        plan = target_relaxed_sinkhorn_torch(
            squared_distance_cost_torch(points, centers),
            torch.exp(log_capacities),
            epsilon=20.0,
            capacity_penalty=40.0,
            iterations=80,
        )
        prediction = torch.argmax(plan, dim=1)
        accuracy = float(torch.mean((prediction == truth).float()))
        row_error = float(torch.max(torch.abs(plan.sum(dim=1) - 1.0)))
        final_center_error = float(
            torch.linalg.vector_norm(centers - true_centers, dim=1).mean()
        )

    loss_ratio = history[-1]["loss"] / history[0]["loss"]
    passed = bool(
        finite_gradients
        and row_error < 1e-5
        and loss_ratio < 0.7
        and accuracy > 0.95
        and final_center_error < initial_center_error
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "p1_transport_gradient_smoke_v1",
        "purpose": "differentiability and optimization smoke test; not a scientific result",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "points": len(points),
        "true_capacities": true_capacities.detach().cpu().tolist(),
        "predicted_capacities": torch.exp(log_capacities).detach().cpu().tolist(),
        "initial_center_error_px": initial_center_error,
        "final_center_error_px": final_center_error,
        "hard_assignment_accuracy": accuracy,
        "row_max_abs_error": row_error,
        "finite_gradients": finite_gradients,
        "loss_ratio": loss_ratio,
        "history": history,
        "sealed_test_read": False,
        "supplemental_holdout_read": False,
        "passed": passed,
    }
    output = output_dir / "summary.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {output}")
    print("P1 TRANSPORT GRADIENT SMOKE PASSED" if passed else "P1 TRANSPORT GRADIENT SMOKE FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
