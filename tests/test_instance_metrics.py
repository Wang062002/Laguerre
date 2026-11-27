import numpy as np

from cells_laguerre.evaluation import evaluate_instances, reconstruct_instances


def test_perfect_instance_metrics_are_one():
    labels = np.zeros((32, 32), dtype=np.int32)
    labels[3:12, 3:12] = 1
    labels[18:28, 17:29] = 2
    metrics = evaluate_instances(labels, labels.copy())
    assert metrics["dice"] == 1.0
    assert metrics["aji_plus"] == 1.0
    assert metrics["pq"] == 1.0


def test_missing_instance_reduces_instance_metrics():
    truth = np.zeros((32, 32), dtype=np.int32)
    truth[3:12, 3:12] = 1
    truth[18:28, 17:29] = 2
    prediction = np.zeros_like(truth)
    prediction[3:12, 3:12] = 1
    metrics = evaluate_instances(truth, prediction)
    assert 0.0 < metrics["aji_plus"] < 1.0
    assert 0.0 < metrics["pq"] < 1.0


def test_watershed_reconstructs_two_marked_objects():
    foreground = np.zeros((40, 40), dtype=np.float32)
    foreground[8:32, 6:34] = 1.0
    boundary = np.zeros_like(foreground)
    boundary[:, 19:21] = 1.0
    prediction = reconstruct_instances(
        foreground, boundary, foreground_threshold=0.5, boundary_threshold=0.5
    )
    assert prediction.max() == 2
