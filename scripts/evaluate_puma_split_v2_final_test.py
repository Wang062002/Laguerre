"""Resumable PUMA split-v2 final-test and explicitly labelled test tuning.

Two modes are deliberately separated:

``frozen-final``
    Uses the post-P3 protocol lock without any adjustable scientific setting.

``exploratory-tuning``
    Allows explicit threshold/Laguerre overrides.  Its outputs are permanently
    labelled test-adaptive exploratory evidence and must not be reported as an
    unbiased final-test result.

Both modes are restartable with ``--resume``.  A restart must use the identical
configuration hash and never overwrites a completed run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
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

from calibrate_puma_split_v2_laguerre import prepare_geometry  # noqa: E402
from cells_laguerre.evaluation import evaluate_instances  # noqa: E402
from cells_laguerre.inference import InferenceSpec, infer_roi  # noqa: E402
from evaluate_puma_full_roi import load_model, save_figure  # noqa: E402
from evaluate_puma_split_v2_laguerre import (  # noqa: E402
    reconstruct_laguerre,
    reconstruct_voronoi,
    synchronized_repeats,
)


DEFAULT_STORAGE = Path("/media/Jiali_Wang/Data/cells-laguerre")
DATASET_COMMIT = "1e66208425f8fd45d0a0ade383ef072fd9e02362"
SEEDS = (20261106, 20261107, 20261108)
CHECKPOINT_SHA256 = {
    20261106: "615bd223ce50683fbd47df2be89416ecb6cc336660a0687b074622010f128b47",
    20261107: "83a14d42b0aa17e13f575c08a6591f4fb06e9dae6b2e51a38454a40ef2400b51",
    20261108: "db64486cd6d2c858d456658c1518551a3fb131b08f22de640726c1ccbb07e65a",
}
METHODS = [
    "overlap_voronoi", "overlap_laguerre",
    "fullroi_voronoi", "fullroi_laguerre",
]
METRICS = ["dice", "aji_plus", "pq", "detection_quality", "segmentation_quality"]
CONTRASTS = [
    ("fullroi_pipeline_minus_overlap_pipeline", "overlap_laguerre", "fullroi_laguerre"),
    ("fullroi_laguerre_minus_fullroi_voronoi", "fullroi_voronoi", "fullroi_laguerre"),
]
FINAL_OVERLAP = {
    "stride": 128,
    "foreground_threshold": 0.5,
    "center_threshold": 0.3,
    "nms_radius": 4,
}
FINAL_FULLROI = {
    "foreground_threshold": 0.5,
    "center_threshold": 0.2,
    "nms_radius": 5,
}
FINAL_LAGUERRE = {
    "capacity_penalty": 3.0,
    "dual_scale": 1.0,
    "transport_stride": 8,
    "transport_epsilon": 4.0,
    "transport_iterations": 5,
}
TIMING_REPETITIONS = 5
BOOTSTRAP_REPETITIONS = 10000
BOOTSTRAP_SEED = 20261120
QUALITY_NONINFERIORITY_MARGIN = 0.002
ASSIGNMENT_CHUNK_SIZE = 65536


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))
    run_root = storage / "runs/puma/split_v2_70_10_20"
    manifest = storage / "datasets/manifests/puma/split_v2_70_10_20"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["frozen-final", "exploratory-tuning"],
        default="frozen-final",
    )
    parser.add_argument("--run-name")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--acknowledge-test-adaptation", action="store_true")
    parser.add_argument("--splits", type=Path, default=manifest / "splits_v2.csv")
    parser.add_argument(
        "--protocol-lock", type=Path,
        default=run_root / "final_test_v1/protocol_lock.json",
    )
    parser.add_argument(
        "--output-root", type=Path, default=run_root / "final_test_v1",
    )
    # Only exploratory-tuning may use these overrides.
    parser.add_argument("--foreground-threshold", type=float)
    parser.add_argument("--center-threshold", type=float)
    parser.add_argument("--nms-radius", type=int)
    parser.add_argument("--capacity-penalty", type=float)
    parser.add_argument("--dual-scale", type=float)
    parser.add_argument("--transport-stride", type=int)
    parser.add_argument("--transport-epsilon", type=float)
    parser.add_argument("--transport-iterations", type=int)
    return parser.parse_args()


def resolve_configuration(args: argparse.Namespace) -> tuple[Path, dict, dict, str]:
    fullroi = dict(FINAL_FULLROI)
    laguerre = dict(FINAL_LAGUERRE)
    override_values = {
        "foreground_threshold": args.foreground_threshold,
        "center_threshold": args.center_threshold,
        "nms_radius": args.nms_radius,
        "capacity_penalty": args.capacity_penalty,
        "dual_scale": args.dual_scale,
        "transport_stride": args.transport_stride,
        "transport_epsilon": args.transport_epsilon,
        "transport_iterations": args.transport_iterations,
    }
    supplied = {key: value for key, value in override_values.items() if value is not None}

    if args.mode == "frozen-final":
        if args.run_name or args.acknowledge_test_adaptation or supplied:
            raise ValueError("frozen-final does not accept run names or scientific overrides")
        output_dir = args.output_root / "frozen_final"
        status = "unbiased_frozen_final_test"
    else:
        if not args.acknowledge_test_adaptation:
            raise ValueError(
                "exploratory-tuning requires --acknowledge-test-adaptation"
            )
        if not args.run_name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", args.run_name):
            raise ValueError(
                "exploratory-tuning requires a safe --run-name (letters, digits, ._- only)"
            )
        for key in ["foreground_threshold", "center_threshold", "nms_radius"]:
            if key in supplied:
                fullroi[key] = supplied[key]
        for key in FINAL_LAGUERRE:
            if key in supplied:
                laguerre[key] = supplied[key]
        output_dir = args.output_root / "exploratory_tuning" / args.run_name
        status = "test_adaptive_exploratory_not_final"

    if not (0 < float(fullroi["foreground_threshold"]) < 1):
        raise ValueError("foreground threshold must be in (0, 1)")
    if not (0 < float(fullroi["center_threshold"]) < 1):
        raise ValueError("center threshold must be in (0, 1)")
    if int(fullroi["nms_radius"]) <= 0:
        raise ValueError("nms radius must be positive")
    if float(laguerre["capacity_penalty"]) <= 0:
        raise ValueError("capacity penalty must be positive")
    if not (0 <= float(laguerre["dual_scale"]) <= 2):
        raise ValueError("dual scale must be in [0, 2]")
    if int(laguerre["transport_stride"]) <= 0:
        raise ValueError("transport stride must be positive")
    if float(laguerre["transport_epsilon"]) <= 0:
        raise ValueError("transport epsilon must be positive")
    if int(laguerre["transport_iterations"]) <= 0:
        raise ValueError("transport iterations must be positive")
    return output_dir, fullroi, laguerre, status


def load_frame(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def bootstrap(values: np.ndarray, repetitions: int, seed: int):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(repetitions, len(values)))
    draws = values[indices].mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def summarize_effects(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    effect_rows, per_seed_roi_frames = [], []
    for contrast_index, (contrast, before, after) in enumerate(CONTRASTS):
        for metric_index, metric in enumerate(METRICS):
            pivot = metrics.pivot(
                index=["seed", "image_id"], columns="method", values=metric
            )
            effect = (pivot[after] - pivot[before]).rename("paired_difference").reset_index()
            effect.insert(2, "contrast", contrast)
            effect.insert(3, "metric", metric)
            per_seed_roi_frames.append(effect)
            seed_means = effect.groupby("seed").paired_difference.mean()
            per_roi = effect.groupby("image_id").paired_difference.mean().to_numpy(float)
            mean, low, high = bootstrap(
                per_roi, BOOTSTRAP_REPETITIONS,
                BOOTSTRAP_SEED + 100 * contrast_index + metric_index,
            )
            p_value = None if np.all(per_roi == 0) else float(wilcoxon(per_roi).pvalue)
            effect_rows.append({
                "contrast": contrast,
                "metric": metric,
                "n_seeds": len(SEEDS),
                "n_rois": len(per_roi),
                "paired_difference": mean,
                "ci_low": low,
                "ci_high": high,
                "wilcoxon_p_value": p_value,
                "all_seed_mean_effects_positive": bool((seed_means > 0).all()),
                "minimum_seed_mean_effect": float(seed_means.min()),
                "maximum_seed_mean_effect": float(seed_means.max()),
            })
    return pd.DataFrame(effect_rows), pd.concat(per_seed_roi_frames, ignore_index=True)


def plot_summary(
    method_summary: pd.DataFrame,
    timing_summary: pd.DataFrame,
    effects: pd.DataFrame,
    path: Path,
) -> Path:
    method_summary = method_summary.set_index("method").reindex(METHODS)
    timing_summary = timing_summary.set_index("method").reindex(METHODS)
    labels = ["Overlap\nVoronoi", "Overlap\nLaguerre", "Full ROI\nVoronoi", "Full ROI\nLaguerre"]
    colors_ = ["#9AA5B1", "#4C78A8", "#F2A541", "#009E73"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    bars = axes[0].bar(labels, timing_summary.end_to_end_compute_ms_mean, color=colors_)
    axes[0].bar_label(bars, fmt="%.1f ms", padding=3, fontsize=8)
    axes[0].set_title("Final-test latency")
    axes[0].set_ylabel("Mean compute / ROI")
    x = np.arange(4)
    width = 0.36
    axes[1].bar(x - width/2, method_summary.aji_plus, width, label="AJI+", color="#0072B2")
    axes[1].bar(x + width/2, method_summary.pq, width, label="PQ", color="#E69F00")
    axes[1].set_xticks(x, labels)
    axes[1].set_title("Instance quality")
    axes[1].legend(fontsize=8)
    subset = effects[
        (effects.contrast == "fullroi_laguerre_minus_fullroi_voronoi")
        & effects.metric.isin(["aji_plus", "segmentation_quality"])
    ].set_index("metric")
    axes[2].bar(
        ["AJI+", "SQ"],
        subset.loc[["aji_plus", "segmentation_quality"], "paired_difference"],
        color=["#0072B2", "#009E73"],
    )
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_title("Laguerre - Voronoi")
    axes[2].set_ylabel("Three-seed paired effect")
    for axis in axes:
        axis.grid(axis="y", alpha=0.22)
    figure.tight_layout()
    return save_figure(figure, path)


def completed_keys(
    metrics: pd.DataFrame, timing: pd.DataFrame, diagnostics: pd.DataFrame
) -> set[tuple[int, str]]:
    if metrics.empty or timing.empty or diagnostics.empty:
        return set()
    metric_counts = metrics.groupby(["seed", "image_id"]).method.nunique()
    timing_counts = timing.groupby(["seed", "image_id"]).method.nunique()
    diagnostic_counts = diagnostics.groupby(["seed", "image_id"]).method.nunique()
    keys = set(metric_counts[metric_counts == len(METHODS)].index)
    keys &= set(timing_counts[timing_counts == len(METHODS)].index)
    keys &= set(diagnostic_counts[diagnostic_counts == 2].index)
    return {(int(seed), str(image_id)) for seed, image_id in keys}


@torch.no_grad()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Final-test evaluation requires CUDA")
    output_dir, fullroi_config, laguerre_config, scientific_status = resolve_configuration(args)
    lock = json.loads(args.protocol_lock.read_text(encoding="utf-8"))
    if (
        lock.get("protocol") != "puma_split_v2_p3_final_test_lock_v1"
        or lock.get("dataset", {}).get("commit") != DATASET_COMMIT
        or lock.get("locked") is not True
        or lock.get("passed") is not True
        or lock.get("test_pixels_or_labels_read") is not False
    ):
        raise ValueError("Missing or invalid post-P3 final-test protocol lock")
    expected_code_hash = lock.get("code_sha256", {}).get(
        "scripts/evaluate_puma_split_v2_final_test.py"
    )
    if expected_code_hash != sha256(Path(__file__).resolve()):
        raise ValueError("Final-test evaluator changed after protocol lock")
    if sha256(args.splits) != lock["dataset"]["split_manifest_sha256"]:
        raise ValueError("Split manifest changed after protocol lock")

    if args.mode == "frozen-final":
        if fullroi_config != FINAL_FULLROI or laguerre_config != FINAL_LAGUERRE:
            raise ValueError("Frozen final configuration changed")

    configuration = {
        "mode": args.mode,
        "scientific_status": scientific_status,
        "overlap": FINAL_OVERLAP,
        "fullroi": fullroi_config,
        "laguerre": laguerre_config,
        "timing_repetitions": TIMING_REPETITIONS,
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "assignment_chunk_size": ASSIGNMENT_CHUNK_SIZE,
        "quality_noninferiority_margin": QUALITY_NONINFERIORITY_MARGIN,
    }
    config_hash = canonical_hash(configuration)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    access_path = output_dir / "test_access.json"
    if summary_path.is_file():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if existing.get("completed") is True:
            print(json.dumps(existing, indent=2, allow_nan=False))
            print("RUN ALREADY COMPLETED; NO TEST DATA WERE RECOMPUTED")
            return 0
    exploratory_registry = args.output_root / "exploratory_tuning_registry.jsonl"
    if (
        args.mode == "frozen-final"
        and exploratory_registry.is_file()
        and exploratory_registry.stat().st_size > 0
    ):
        raise RuntimeError(
            "Exploratory test adaptation has already started.  This test split can "
            "no longer yield a new unbiased frozen-final result; keep subsequent "
            "runs in --mode exploratory-tuning."
        )
    if access_path.exists():
        access = json.loads(access_path.read_text(encoding="utf-8"))
        if not args.resume:
            raise FileExistsError(
                f"{access_path} exists; use --resume for the identical interrupted run"
            )
        if access.get("configuration_sha256") != config_hash:
            raise ValueError("Resume configuration does not match the interrupted run")
        access["resume_count"] = int(access.get("resume_count", 0)) + 1
        access["last_resumed_utc"] = datetime.now(timezone.utc).isoformat()
    else:
        if args.resume:
            raise FileNotFoundError("--resume requested but no test_access.json exists")
        access = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "mode": args.mode,
            "scientific_status": scientific_status,
            "configuration": configuration,
            "configuration_sha256": config_hash,
            "protocol_lock": str(args.protocol_lock),
            "protocol_lock_sha256": sha256(args.protocol_lock),
            "resume_count": 0,
            "status": "running",
        }
        if args.mode == "exploratory-tuning":
            registry = args.output_root / "exploratory_tuning_registry.jsonl"
            with registry.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "started_utc": access["started_utc"],
                    "run_name": args.run_name,
                    "configuration_sha256": config_hash,
                    "configuration": configuration,
                    "scientific_status": scientific_status,
                }, ensure_ascii=False) + "\n")
    atomic_json(access_path, access)
    atomic_json(output_dir / "configuration.json", configuration)

    # This root marker is deliberately created before the first test TIFF is
    # opened.  The protocol-lock script checks it and can therefore never be
    # regenerated after any frozen or exploratory test access has begun.
    root_access_marker = args.output_root / "test_access.json"
    if not root_access_marker.exists():
        atomic_json(root_access_marker, {
            "first_access_started_utc": access["started_utc"],
            "first_mode": args.mode,
            "first_scientific_status": scientific_status,
            "first_run_directory": str(output_dir),
            "first_configuration_sha256": config_hash,
            "test_pixels_or_labels_read": True,
            "note": (
                "Created immediately before the first test image is opened; "
                "prevents regeneration of the pre-test protocol lock."
            ),
        })

    splits = pd.read_csv(args.splits)
    if splits.groupby("role").size().to_dict() != {"test": 41, "train": 144, "val": 21}:
        raise ValueError("Unexpected split-v2 counts")
    test = splits[splits.role == "test"].sort_values("id").reset_index(drop=True)
    if len(test) != 41:
        raise ValueError("Expected exactly 41 final-test ROIs")

    metrics_path = output_dir / "per_seed_roi_metrics.partial.csv"
    timing_path = output_dir / "per_seed_roi_timing.partial.csv"
    diagnostics_path = output_dir / "transport_diagnostics.partial.csv"
    metrics = load_frame(metrics_path)
    timing = load_frame(timing_path)
    diagnostics = load_frame(diagnostics_path)
    done = completed_keys(metrics, timing, diagnostics)

    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    overlap_spec = InferenceSpec("overlap_preloaded_b8", 256, 128, batch_size=8)
    fullroi_spec = InferenceSpec("full_roi_fp32", None, None)
    storage = Path(os.environ.get("CELLS_LAGUERRE_STORAGE_ROOT", DEFAULT_STORAGE))

    for seed in SEEDS:
        checkpoint = storage / f"runs/puma/split_v2_70_10_20/formal_v1/seed{seed}/best.pt"
        if sha256(checkpoint) != CHECKPOINT_SHA256[seed]:
            raise ValueError(f"Checkpoint hash mismatch for seed {seed}")
        model = load_model(checkpoint, device)

        # Warm-up uses the first test image after the access marker is written.
        warm_image = tifffile.imread(test.iloc[0].image_path)[..., :3]
        warm_full = infer_roi(model, warm_image, fullroi_spec, device)
        warm_geometry = prepare_geometry(warm_full, fullroi_config)
        _ = reconstruct_laguerre(
            *warm_geometry, laguerre_config, ASSIGNMENT_CHUNK_SIZE
        )
        del warm_full, warm_geometry, warm_image
        torch.cuda.synchronize(device)

        for roi_index, sample in enumerate(test.itertuples()):
            key = (seed, str(sample.id))
            if key in done:
                print(f"[final-test] seed={seed} {roi_index + 1:02d}/41 {sample.id} SKIP", flush=True)
                continue

            # Remove an incomplete key left by a process interruption.
            for name, frame in [("metrics", metrics), ("timing", timing), ("diagnostics", diagnostics)]:
                if not frame.empty:
                    keep = ~((frame.seed.astype(int) == seed) & (frame.image_id.astype(str) == str(sample.id)))
                    if name == "metrics":
                        metrics = frame.loc[keep].copy()
                    elif name == "timing":
                        timing = frame.loc[keep].copy()
                    else:
                        diagnostics = frame.loc[keep].copy()

            image = tifffile.imread(sample.image_path)[..., :3]
            truth = tifffile.imread(sample.label_path).astype(np.int32, copy=False)
            outputs, inference_timings, inference_peaks = {}, {}, {}
            for family, spec in [("overlap", overlap_spec), ("fullroi", fullroi_spec)]:
                output, seconds, peak, _ = synchronized_repeats(
                    lambda spec=spec: infer_roi(model, image, spec, device),
                    TIMING_REPETITIONS, device,
                )
                outputs[family] = output
                inference_timings[family] = seconds
                inference_peaks[family] = peak

            geometries, candidate_timings, candidate_peaks = {}, {}, {}
            for family, config in [("overlap", FINAL_OVERLAP), ("fullroi", fullroi_config)]:
                geometry, seconds, peak, _ = synchronized_repeats(
                    lambda family=family, config=config: prepare_geometry(outputs[family], config),
                    TIMING_REPETITIONS, device,
                )
                geometries[family] = geometry
                candidate_timings[family] = seconds
                candidate_peaks[family] = peak

            functions = {
                "overlap_voronoi": lambda: reconstruct_voronoi(
                    geometries["overlap"][0], geometries["overlap"][1], ASSIGNMENT_CHUNK_SIZE
                ),
                "overlap_laguerre": lambda: reconstruct_laguerre(
                    *geometries["overlap"], laguerre_config, ASSIGNMENT_CHUNK_SIZE
                ),
                "fullroi_voronoi": lambda: reconstruct_voronoi(
                    geometries["fullroi"][0], geometries["fullroi"][1], ASSIGNMENT_CHUNK_SIZE
                ),
                "fullroi_laguerre": lambda: reconstruct_laguerre(
                    *geometries["fullroi"], laguerre_config, ASSIGNMENT_CHUNK_SIZE
                ),
            }
            rotation = (roi_index + SEEDS.index(seed)) % len(METHODS)
            order = METHODS[rotation:] + METHODS[:rotation]
            metric_rows, timing_rows, diagnostic_rows = [], [], []
            for method in order:
                family = "fullroi" if method.startswith("fullroi") else "overlap"
                result, geometry_seconds, geometry_peak, repeats = synchronized_repeats(
                    functions[method], TIMING_REPETITIONS, device
                )
                if method.endswith("laguerre"):
                    labels, values = result
                    diagnostic_rows.append({
                        "seed": seed, "image_id": sample.id, "cohort": sample.cohort,
                        "method": method, **values,
                    })
                else:
                    labels = result
                metric_rows.append({
                    "seed": seed, "image_id": sample.id, "cohort": sample.cohort,
                    "method": method, **evaluate_instances(truth, labels),
                })
                compute_ms = 1000.0 * (
                    inference_timings[family] + candidate_timings[family] + geometry_seconds
                )
                timing_rows.append({
                    "seed": seed, "image_id": sample.id, "cohort": sample.cohort,
                    "method": method, "timing_order": order.index(method) + 1,
                    "inference_ms": 1000.0 * inference_timings[family],
                    "candidate_ms": 1000.0 * candidate_timings[family],
                    "geometry_ms": 1000.0 * geometry_seconds,
                    "end_to_end_compute_ms": compute_ms,
                    "peak_allocated_mib": max(
                        inference_peaks[family], candidate_peaks[family], geometry_peak
                    ),
                    "geometry_repeat_seconds": json.dumps(repeats),
                })

            metrics = pd.concat([metrics, pd.DataFrame(metric_rows)], ignore_index=True)
            timing = pd.concat([timing, pd.DataFrame(timing_rows)], ignore_index=True)
            diagnostics = pd.concat([diagnostics, pd.DataFrame(diagnostic_rows)], ignore_index=True)
            atomic_csv(metrics_path, metrics)
            atomic_csv(timing_path, timing)
            atomic_csv(diagnostics_path, diagnostics)
            done.add(key)
            atomic_json(output_dir / "progress.json", {
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "configuration_sha256": config_hash,
                "completed_seed_roi_pairs": len(done),
                "expected_seed_roi_pairs": len(SEEDS) * len(test),
                "test_pixels_or_labels_read": True,
            })
            print(f"[final-test] seed={seed} {roi_index + 1:02d}/41 {sample.id}", flush=True)
            del outputs, geometries, image, truth
        del model
        torch.cuda.empty_cache()

    expected_pairs = len(SEEDS) * len(test)
    done = completed_keys(metrics, timing, diagnostics)
    if len(done) != expected_pairs:
        raise RuntimeError(f"Incomplete final-test run: {len(done)}/{expected_pairs} seed-ROI pairs")
    if len(metrics) != expected_pairs * len(METHODS):
        raise RuntimeError("Unexpected final metric row count")
    if len(timing) != expected_pairs * len(METHODS):
        raise RuntimeError("Unexpected final timing row count")
    if len(diagnostics) != expected_pairs * 2:
        raise RuntimeError("Unexpected transport diagnostic row count")

    effects, per_seed_roi_effects = summarize_effects(metrics)
    method_summary = metrics.groupby("method", as_index=False)[METRICS].mean()
    per_seed_method = metrics.groupby(["seed", "method"], as_index=False)[METRICS].mean()
    timing_summary = timing.groupby("method", as_index=False).agg(
        seed_roi_rows=("image_id", "count"),
        inference_ms_mean=("inference_ms", "mean"),
        candidate_ms_mean=("candidate_ms", "mean"),
        geometry_ms_mean=("geometry_ms", "mean"),
        end_to_end_compute_ms_mean=("end_to_end_compute_ms", "mean"),
        end_to_end_compute_ms_median=("end_to_end_compute_ms", "median"),
        end_to_end_compute_ms_p95=("end_to_end_compute_ms", lambda x: x.quantile(0.95)),
        peak_allocated_mib_max=("peak_allocated_mib", "max"),
    )
    per_seed_timing = timing.groupby(["seed", "method"], as_index=False).agg(
        end_to_end_compute_ms=("end_to_end_compute_ms", "mean"),
        peak_allocated_mib=("peak_allocated_mib", "max"),
    )
    timing_pivot = per_seed_timing.pivot(
        index="seed", columns="method", values="end_to_end_compute_ms"
    )
    speedups = (
        timing_pivot.overlap_laguerre / timing_pivot.fullroi_laguerre
    ).rename("speedup").reset_index()
    speedups["latency_reduction_fraction"] = 1.0 - 1.0 / speedups.speedup

    final_files = {
        "metrics": output_dir / "per_seed_roi_metrics.csv",
        "timing": output_dir / "per_seed_roi_timing.csv",
        "diagnostics": output_dir / "transport_diagnostics.csv",
        "effects": output_dir / "joint_effects.csv",
        "per_seed_roi_effects": output_dir / "per_seed_roi_effects.csv",
        "method_summary": output_dir / "method_summary.csv",
        "per_seed_method_summary": output_dir / "per_seed_method_summary.csv",
        "timing_summary": output_dir / "timing_summary.csv",
        "per_seed_timing_summary": output_dir / "per_seed_timing_summary.csv",
        "speedups": output_dir / "per_seed_speedups.csv",
    }
    for frame, key in [
        (metrics, "metrics"), (timing, "timing"), (diagnostics, "diagnostics"),
        (effects, "effects"), (per_seed_roi_effects, "per_seed_roi_effects"),
        (method_summary, "method_summary"), (per_seed_method, "per_seed_method_summary"),
        (timing_summary, "timing_summary"), (per_seed_timing, "per_seed_timing_summary"),
        (speedups, "speedups"),
    ]:
        atomic_csv(final_files[key], frame)

    figure = output_dir / "final_test_summary.png"
    figure_pdf = plot_summary(method_summary, timing_summary, effects, figure)
    effect_lookup = effects.set_index(["contrast", "metric"])
    pipeline_aji = effect_lookup.loc[("fullroi_pipeline_minus_overlap_pipeline", "aji_plus")]
    pipeline_sq = effect_lookup.loc[("fullroi_pipeline_minus_overlap_pipeline", "segmentation_quality")]
    laguerre_aji = effect_lookup.loc[("fullroi_laguerre_minus_fullroi_voronoi", "aji_plus")]
    laguerre_sq = effect_lookup.loc[("fullroi_laguerre_minus_fullroi_voronoi", "segmentation_quality")]
    pipeline_noninferior = bool(
        pipeline_aji.ci_low >= -QUALITY_NONINFERIORITY_MARGIN
        and pipeline_sq.ci_low >= -QUALITY_NONINFERIORITY_MARGIN
    )
    laguerre_primary_supported = bool(
        laguerre_aji.ci_low > 0
        and laguerre_sq.ci_low > 0
        and laguerre_aji.wilcoxon_p_value < 0.05
        and laguerre_sq.wilcoxon_p_value < 0.05
    )
    simultaneous_supported = bool(
        (speedups.speedup > 1).all()
        and pipeline_noninferior
        and laguerre_primary_supported
    )
    finite = all(
        np.isfinite(frame.select_dtypes(include=[np.number]).dropna().to_numpy()).all()
        for frame in [metrics, timing, diagnostics, effects, method_summary, timing_summary]
    )
    workflow_passed = bool(
        finite and len(done) == expected_pairs
        and metrics.image_id.nunique() == 41
        and set(metrics.seed.astype(int)) == set(SEEDS)
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "puma_split_v2_final_test_v1",
        "mode": args.mode,
        "scientific_status": scientific_status,
        "dataset_commit": DATASET_COMMIT,
        "test_rois": 41,
        "seeds": list(SEEDS),
        "configuration": configuration,
        "configuration_sha256": config_hash,
        "method_summary": method_summary.to_dict("records"),
        "timing_summary": timing_summary.to_dict("records"),
        "joint_effects": json.loads(effects.to_json(orient="records")),
        "per_seed_speedups": speedups.to_dict("records"),
        "minimum_speedup": float(speedups.speedup.min()),
        "mean_speedup": float(speedups.speedup.mean()),
        "pipeline_quality_noninferior": pipeline_noninferior,
        "laguerre_primary_hypothesis_supported": laguerre_primary_supported,
        "simultaneous_speed_boundary_quality_supported": simultaneous_supported,
        "result_interpretation_rule": (
            "Performance support is reported separately from workflow integrity; "
            "a negative scientific result is still a valid completed test."
        ),
        "test_adaptation_warning": (
            None if args.mode == "frozen-final" else
            "This configuration was chosen or adjusted using test data and is not an unbiased final-test result."
        ),
        "test_pixels_or_labels_read": True,
        "completed": workflow_passed,
        "integrity_passed": workflow_passed,
        "passed": workflow_passed,
        "artifacts": {
            **{key: str(path) for key, path in final_files.items()},
            "figure": str(figure),
            "figure_pdf": str(figure_pdf),
            "test_access": str(access_path),
            "configuration": str(output_dir / "configuration.json"),
        },
    }
    atomic_json(summary_path, report)
    access.update({
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "summary": str(summary_path),
        "summary_sha256": sha256(summary_path),
    })
    atomic_json(access_path, access)
    print(json.dumps(report, indent=2, allow_nan=False))
    print(
        "PUMA SPLIT-V2 FINAL TEST WORKFLOW COMPLETED"
        if workflow_passed else "PUMA SPLIT-V2 FINAL TEST WORKFLOW FAILED"
    )
    return 0 if workflow_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
