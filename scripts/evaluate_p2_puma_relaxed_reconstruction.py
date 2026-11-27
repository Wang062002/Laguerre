"""Held-out development evaluation of frozen KL-relaxed PUMA reconstruction."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
import tifffile  # noqa: E402
import torch  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from calibrate_puma_full_roi_inference import infer_full_roi  # noqa: E402
from cells_laguerre.evaluation import evaluate_instances  # noqa: E402
from evaluate_puma_full_roi import load_model, save_figure  # noqa: E402
from run_p2_predicted_centers_smoke import extract_peaks  # noqa: E402
from run_p2_puma_reconstruction_pilot import (  # noqa: E402
    LOG_AREA_MEAN,
    LOG_AREA_SCALE,
    assign_foreground,
    overlay,
)
from run_p2_puma_relaxed_reconstruction_pilot import relaxed_dual  # noqa: E402


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
METHODS = ["predicted_voronoi", "frozen_kl_relaxed_laguerre"]
METHOD_LABELS = {
    "predicted_voronoi": "Predicted Voronoi",
    "frozen_kl_relaxed_laguerre": "KL-relaxed Laguerre",
}
METRICS = [
    ("dice", "Dice", "higher"),
    ("aji_plus", "AJI+", "higher"),
    ("pq", "PQ", "higher"),
    ("detection_quality", "Detection quality", "higher"),
    ("segmentation_quality", "Segmentation quality", "higher"),
]


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    manifest = storage / "datasets/manifests/puma"
    calibration = storage / "runs/puma/evidence/inference_calibration_v1"
    pilot = storage / "runs/puma/p2/relaxed_reconstruction_pilot_v1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=manifest / "splits_v1.csv")
    parser.add_argument("--evidence-split", type=Path, default=calibration / "evidence_split.csv")
    parser.add_argument(
        "--selected-configuration", type=Path,
        default=calibration / "selected_configuration.json",
    )
    parser.add_argument("--pilot-summary", type=Path, default=pilot / "summary.json")
    parser.add_argument(
        "--checkpoint", type=Path,
        default=storage / "runs/puma/formal_v1/seed20261022/best.pt",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--transport-stride", type=int, default=8)
    parser.add_argument("--transport-epsilon", type=float, default=4.0)
    parser.add_argument("--transport-iterations", type=int, default=200)
    parser.add_argument("--assignment-chunk-size", type=int, default=8192)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261029)
    parser.add_argument(
        "--output-dir", type=Path,
        default=storage / "runs/puma/p2/relaxed_reconstruction_evaluation_v1",
    )
    return parser.parse_args()


def reconstruct(
    output: dict[str, torch.Tensor],
    config: dict[str, object],
    capacity_penalty: float,
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    foreground = torch.sigmoid(output["foreground"]) >= float(config["foreground_threshold"])
    centers = extract_peaks(
        torch.sigmoid(output["center"]),
        float(config["center_threshold"]), int(config["nms_radius"]),
    )
    if len(centers) == 0 or not bool(foreground.any()):
        raise RuntimeError("Evaluation ROI unexpectedly has empty foreground or no predicted centres")

    center_indices = centers.round().long()
    normalized = output["log_area_normalized"][center_indices[:, 0], center_indices[:, 1]]
    predicted_areas = torch.exp(normalized * LOG_AREA_SCALE + LOG_AREA_MEAN).clamp(4.0, 8192.0)
    foreground_pixels = int(foreground.sum())
    voronoi = assign_foreground(
        foreground, centers, coordinate_scale=1.0,
        additive_score=None, chunk_size=args.assignment_chunk_size,
    )

    stride = args.transport_stride
    points = torch.nonzero(foreground[::stride, ::stride], as_tuple=False).float()
    centers_scaled = centers / stride
    capacities = (predicted_areas / (stride**2)).clamp_min(0.05)
    cost = torch.cdist(points, centers_scaled).square()
    log_v, diagnostics = relaxed_dual(
        cost, capacities, args.transport_epsilon,
        capacity_penalty, args.transport_iterations,
    )
    laguerre = assign_foreground(
        foreground, centers, coordinate_scale=float(stride),
        additive_score=args.transport_epsilon * log_v,
        chunk_size=args.assignment_chunk_size,
    )
    hard_counts = np.bincount(laguerre.ravel(), minlength=len(centers) + 1)[1:]
    diagnostics.update({
        "capacity_penalty": capacity_penalty,
        "predicted_centers": len(centers),
        "foreground_pixels": foreground_pixels,
        "raw_capacity_sum_ratio": float(predicted_areas.sum() / foreground_pixels),
        "requested_capacity_sum": float(capacities.sum()),
        "transport_points": len(points),
        "hard_empty_cells": int(np.count_nonzero(hard_counts == 0)),
    })
    return {
        "predicted_voronoi": voronoi,
        "frozen_kl_relaxed_laguerre": laguerre,
    }, diagnostics


def bootstrap_mean(
    values: np.ndarray, repetitions: int, rng: np.random.Generator
) -> tuple[float, float, float]:
    indices = rng.integers(0, len(values), size=(repetitions, len(values)))
    draws = values[indices].mean(axis=1)
    return float(values.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def summarize(
    metrics: pd.DataFrame, repetitions: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    method_rows, effect_rows = [], []
    groups = [("overall", metrics)] + [
        (cohort, metrics.loc[metrics["cohort"] == cohort])
        for cohort in ["metastatic", "primary"]
    ]
    for group_name, group in groups:
        for key, label, direction in METRICS:
            pivot = group.pivot(index="image_id", columns="method", values=key).dropna()
            for method in METHODS:
                mean, low, high = bootstrap_mean(
                    pivot[method].to_numpy(float), repetitions, rng
                )
                method_rows.append({
                    "group": group_name, "metric": key, "metric_label": label,
                    "direction": direction, "method": method, "n_rois": len(pivot),
                    "mean": mean, "ci_low": low, "ci_high": high,
                })
            before = pivot["predicted_voronoi"].to_numpy(float)
            after = pivot["frozen_kl_relaxed_laguerre"].to_numpy(float)
            difference = after - before
            _, low, high = bootstrap_mean(difference, repetitions, rng)
            try:
                p_value = float(wilcoxon(after, before).pvalue)
            except ValueError:
                p_value = 1.0
            effect_rows.append({
                "group": group_name, "metric": key, "metric_label": label,
                "direction": direction, "contrast": "KL-relaxed Laguerre minus Voronoi",
                "n_rois": len(pivot), "paired_difference": float(difference.mean()),
                "ci_low": low, "ci_high": high, "wilcoxon_p_value": p_value,
            })
    return pd.DataFrame(method_rows), pd.DataFrame(effect_rows)


def plot_paired(metrics: pd.DataFrame, path: Path) -> Path:
    figure, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    for axis, (key, label, _) in zip(axes.flat, METRICS):
        pivot = metrics.pivot(index="image_id", columns="method", values=key).dropna()
        for _, row in pivot.iterrows():
            axis.plot(
                [0, 1], [row["predicted_voronoi"], row["frozen_kl_relaxed_laguerre"]],
                color="0.72", alpha=0.55, linewidth=0.8,
            )
        axis.scatter(np.zeros(len(pivot)), pivot["predicted_voronoi"], s=16, alpha=0.7)
        axis.scatter(np.ones(len(pivot)), pivot["frozen_kl_relaxed_laguerre"], s=16, alpha=0.7)
        axis.plot(
            [0, 1], [pivot["predicted_voronoi"].mean(), pivot["frozen_kl_relaxed_laguerre"].mean()],
            color="black", marker="D", linewidth=2,
        )
        axis.set_xticks([0, 1], ["Voronoi", "KL-relaxed\nLaguerre"])
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
    axes.flat[-1].axis("off")
    figure.suptitle("PUMA frozen reconstruction comparison on 22 evaluation ROIs")
    figure.tight_layout()
    return save_figure(figure, path)


def plot_qualitative(cases: list[dict[str, object]], path: Path) -> Path:
    figure, axes = plt.subplots(len(cases), 4, figsize=(13, 3.25 * len(cases)))
    for row, case in enumerate(cases):
        axes[row, 0].imshow(case["image"])
        axes[row, 0].set_title(f"{case['cohort']}\n{case['image_id']}", fontsize=8)
        axes[row, 1].imshow(overlay(case["image"], case["truth"]))
        axes[row, 1].set_title(f"Ground truth: {int(case['truth'].max())}", fontsize=8)
        for column, method in enumerate(METHODS, start=2):
            metric = case["metrics"][method]
            axes[row, column].imshow(overlay(case["image"], case["predictions"][method]))
            axes[row, column].set_title(
                f"{METHOD_LABELS[method]}\nAJI+={metric['aji_plus']:.3f}, PQ={metric['pq']:.3f}",
                fontsize=8,
            )
        for axis in axes[row]:
            axis.axis("off")
    figure.suptitle("Frozen P2 reconstruction: deterministic evaluation examples")
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    return save_figure(figure, path)


def write_tables(effects: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    overall = effects.loc[effects["group"] == "overall"]
    markdown = output_dir / "paired_effects.md"
    latex = output_dir / "paired_effects.tex"
    md_lines = [
        "| Metric | Laguerre - Voronoi [ROI-bootstrap 95% CI] | Wilcoxon p |",
        "|---|---:|---:|",
    ]
    tex_lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Frozen KL-relaxed Laguerre reconstruction versus Voronoi on 22 PUMA evaluation ROIs.}",
        r"\label{tab:p2-relaxed-evaluation}", r"\begin{tabular}{lrr}", r"\toprule",
        r"Metric & Paired difference (95\% CI) & $p$ \\", r"\midrule",
    ]
    for row in overall.itertuples():
        effect = f"{row.paired_difference:+.4f} [{row.ci_low:+.4f}, {row.ci_high:+.4f}]"
        md_lines.append(f"| {row.metric_label} | {effect} | {row.wilcoxon_p_value:.4g} |")
        tex_lines.append(f"{row.metric_label} & {effect} & {row.wilcoxon_p_value:.4g} \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    markdown.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    latex.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    return markdown, latex


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("P2 held-out reconstruction evaluation requires CUDA")
    if args.bootstrap_repetitions < 1000:
        raise ValueError("Use at least 1000 bootstrap repetitions")
    for path in [
        args.splits, args.evidence_split, args.selected_configuration,
        args.pilot_summary, args.checkpoint,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads(args.selected_configuration.read_text(encoding="utf-8"))
    pilot = json.loads(args.pilot_summary.read_text(encoding="utf-8"))
    if pilot.get("protocol") != "p2_puma_kl_relaxed_reconstruction_pilot_v1":
        raise ValueError("Unexpected pilot protocol; refusing to infer a tuning choice")
    capacity_penalty = float(pilot["selected_capacity_penalty"])
    splits = pd.read_csv(args.splits)
    evidence = pd.read_csv(args.evidence_split)
    evaluation_ids = set(
        evidence.loc[evidence["evidence_role"] == "evaluation", "id"].astype(str)
    )
    evaluation = splits.loc[
        (splits["role"] == "val") & splits["id"].astype(str).isin(evaluation_ids)
    ].sort_values("id").reset_index(drop=True)
    if len(evaluation) != 22:
        raise RuntimeError(f"Expected 22 frozen evaluation ROIs, found {len(evaluation)}")

    qualitative_indices = {0, len(evaluation) // 3, 2 * len(evaluation) // 3, len(evaluation) - 1}
    device = torch.device("cuda:0")
    model = load_model(args.checkpoint, device)
    metric_rows, diagnostic_rows, cases = [], [], []
    for number, sample in enumerate(evaluation.itertuples(), start=1):
        image = tifffile.imread(sample.image_path)[..., :3]
        truth = tifffile.imread(sample.label_path).astype(np.int32, copy=False)
        output = infer_full_roi(model, image, int(config["stride"]), args.batch_size, device)
        predictions, diagnostics = reconstruct(output, config, capacity_penalty, args)
        case_metrics = {}
        for method, prediction in predictions.items():
            values = evaluate_instances(truth, prediction)
            case_metrics[method] = values
            metric_rows.append({
                "image_id": sample.id, "cohort": sample.cohort,
                "method": method, **values,
            })
        diagnostic_rows.append({
            "image_id": sample.id, "cohort": sample.cohort, **diagnostics,
        })
        if number - 1 in qualitative_indices:
            cases.append({
                "image_id": sample.id, "cohort": sample.cohort, "image": image,
                "truth": truth, "predictions": predictions, "metrics": case_metrics,
            })
        print(f"[p2-evaluation] {number:02d}/22 {sample.id}", flush=True)

    metrics = pd.DataFrame(metric_rows)
    diagnostics = pd.DataFrame(diagnostic_rows)
    means, effects = summarize(metrics, args.bootstrap_repetitions, args.bootstrap_seed)
    metrics.to_csv(args.output_dir / "per_roi_metrics.csv", index=False)
    diagnostics.to_csv(args.output_dir / "transport_diagnostics.csv", index=False)
    means.to_csv(args.output_dir / "method_summary.csv", index=False)
    effects.to_csv(args.output_dir / "paired_effects.csv", index=False)
    md_path, tex_path = write_tables(effects, args.output_dir)
    paired_path = args.output_dir / "paired_reconstruction_metrics.png"
    paired_pdf = plot_paired(metrics, paired_path)
    qualitative_path = args.output_dir / "qualitative_reconstruction_examples.png"
    qualitative_pdf = plot_qualitative(cases, qualitative_path)

    overall = effects.loc[effects["group"] == "overall"].set_index("metric")
    aji = overall.loc["aji_plus"]
    primary_supported = bool(aji["ci_low"] > 0 and aji["wilcoxon_p_value"] < 0.05)
    numeric_finite = bool(
        np.isfinite(metrics.select_dtypes(include=[np.number]).to_numpy()).all()
        and np.isfinite(diagnostics.select_dtypes(include=[np.number]).to_numpy()).all()
    )
    passed = bool(
        len(metrics) == 44 and len(diagnostics) == 22 and len(cases) == 4
        and numeric_finite and (diagnostics["row_max_abs_error"] < 1e-4).all()
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "p2_puma_frozen_kl_relaxed_reconstruction_evaluation_v1",
        "evaluation_unit": "complete 1024x1024 ROI",
        "evaluation_rois": len(evaluation),
        "evidence_role": "held out from inference and capacity-penalty calibration",
        "development_evidence_limitation": (
            "checkpoint selection previously used all 42 development-validation ROIs; "
            "this is not an independent model test"
        ),
        "frozen_inference": config,
        "frozen_capacity_penalty": capacity_penalty,
        "primary_metric": "AJI+",
        "secondary_metrics": ["PQ", "detection_quality", "segmentation_quality", "Dice"],
        "bootstrap": {
            "unit": "ROI", "paired": True,
            "repetitions": args.bootstrap_repetitions, "seed": args.bootstrap_seed,
        },
        "paired_test": "two-sided Wilcoxon signed-rank; AJI+ is the prespecified primary contrast",
        "primary_superiority_supported": primary_supported,
        "primary_effect": {
            "paired_difference": float(aji["paired_difference"]),
            "ci_low": float(aji["ci_low"]), "ci_high": float(aji["ci_high"]),
            "wilcoxon_p_value": float(aji["wilcoxon_p_value"]),
        },
        "hidden_challenge_test_read": False,
        "artifacts": {
            "per_roi_metrics": str(args.output_dir / "per_roi_metrics.csv"),
            "method_summary": str(args.output_dir / "method_summary.csv"),
            "paired_effects": str(args.output_dir / "paired_effects.csv"),
            "paper_table_markdown": str(md_path), "paper_table_latex": str(tex_path),
            "paired_figure": str(paired_path), "paired_figure_pdf": str(paired_pdf),
            "qualitative_figure": str(qualitative_path),
            "qualitative_figure_pdf": str(qualitative_pdf),
        },
        "passed": passed,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print(
        "P2 FROZEN RECONSTRUCTION EVALUATION PASSED"
        if passed else "P2 FROZEN RECONSTRUCTION EVALUATION FAILED"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
