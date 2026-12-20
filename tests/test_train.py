import numpy as np

from src.train import MISSING, compute_metrics


def test_metrics_ignore_missing_labels():
    labels = np.array([[1, MISSING, 0, 1, 0, 1], [0, 1, 1, 0, 1, 0]], dtype=np.float32)
    logits = np.where(labels == 1, 5.0, -5.0)
    logits[0, 1] = 5.0  # a prediction on a missing (English disgust) cell must not count
    assert compute_metrics((logits, labels))["macro_f1"] == 1.0
