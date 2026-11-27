"""Turn baseline probability maps into instances and evaluate them."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage.morphology import remove_small_objects
from skimage.segmentation import relabel_sequential, watershed


def reconstruct_instances(
    foreground_probability: np.ndarray,
    boundary_probability: np.ndarray,
    foreground_threshold: float = 0.5,
    boundary_threshold: float = 0.5,
    minimum_size: int = 10,
) -> np.ndarray:
    """Create instance labels using predicted interiors as watershed markers."""
    foreground = foreground_probability >= foreground_threshold
    foreground = remove_small_objects(foreground, min_size=minimum_size)
    interiors = foreground & (boundary_probability < boundary_threshold)
    interiors = remove_small_objects(interiors, min_size=minimum_size)
    markers, _ = ndi.label(interiors)
    if markers.max() == 0:
        return np.zeros(foreground.shape, dtype=np.int32)
    distance = ndi.distance_transform_edt(foreground)
    instances = watershed(-distance, markers=markers, mask=foreground)
    instances = remove_small_objects(instances, min_size=minimum_size)
    instances, _, _ = relabel_sequential(instances)
    return instances.astype(np.int32, copy=False)


def _overlap_tables(
    truth: np.ndarray, prediction: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    truth = truth.astype(np.int64, copy=False)
    prediction = prediction.astype(np.int64, copy=False)
    n_truth, n_prediction = int(truth.max()), int(prediction.max())
    flat_index = truth.ravel() * (n_prediction + 1) + prediction.ravel()
    contingency = np.bincount(
        flat_index, minlength=(n_truth + 1) * (n_prediction + 1)
    ).reshape(n_truth + 1, n_prediction + 1)
    intersections = contingency[1:, 1:].astype(np.float64)
    truth_area = contingency[1:, :].sum(axis=1).astype(np.float64)
    prediction_area = contingency[:, 1:].sum(axis=0).astype(np.float64)
    unions = truth_area[:, None] + prediction_area[None, :] - intersections
    iou = np.divide(intersections, unions, out=np.zeros_like(intersections), where=unions > 0)
    return intersections, unions, iou, truth_area, prediction_area


def evaluate_instances(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """Return foreground Dice, AJI+ and panoptic quality (PQ)."""
    truth_foreground = truth > 0
    prediction_foreground = prediction > 0
    intersection_pixels = np.count_nonzero(truth_foreground & prediction_foreground)
    dice = (2.0 * intersection_pixels) / max(
        np.count_nonzero(truth_foreground) + np.count_nonzero(prediction_foreground), 1
    )
    intersections, unions, iou, truth_area, prediction_area = _overlap_tables(
        truth, prediction
    )
    if iou.size:
        truth_index, prediction_index = linear_sum_assignment(-iou)
        overlaps = intersections[truth_index, prediction_index] > 0
        matched_truth = truth_index[overlaps]
        matched_prediction = prediction_index[overlaps]
    else:
        matched_truth = np.array([], dtype=int)
        matched_prediction = np.array([], dtype=int)
    numerator = intersections[matched_truth, matched_prediction].sum()
    denominator = unions[matched_truth, matched_prediction].sum()
    denominator += np.delete(truth_area, matched_truth).sum()
    denominator += np.delete(prediction_area, matched_prediction).sum()
    aji_plus = float(numerator / denominator) if denominator else 1.0

    if iou.size:
        pq_truth, pq_prediction = linear_sum_assignment(-iou)
        accepted = iou[pq_truth, pq_prediction] > 0.5
        matched_iou = iou[pq_truth[accepted], pq_prediction[accepted]]
    else:
        matched_iou = np.array([], dtype=float)
    true_positive = int(len(matched_iou))
    false_positive = int(prediction.max()) - true_positive
    false_negative = int(truth.max()) - true_positive
    detection_quality = true_positive / max(
        true_positive + 0.5 * false_positive + 0.5 * false_negative, 1
    )
    segmentation_quality = float(matched_iou.mean()) if true_positive else 0.0
    return {
        "dice": float(dice),
        "aji_plus": aji_plus,
        "pq": float(detection_quality * segmentation_quality),
        "detection_quality": float(detection_quality),
        "segmentation_quality": segmentation_quality,
        "predicted_instances": int(prediction.max()),
        "true_instances": int(truth.max()),
    }
