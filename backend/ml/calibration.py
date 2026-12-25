"""
Multi-class probability quality metrics: Log Loss, Brier score, and ECE.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss


def multiclass_brier_score(y_true: np.ndarray, y_proba: np.ndarray, num_classes: int) -> float:
    one_hot = np.zeros((len(y_true), num_classes), dtype=float)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((y_proba - one_hot) ** 2, axis=1)))


def expected_calibration_error(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(y_proba, axis=1)
    predictions = np.argmax(y_proba, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(accuracies[mask]) - np.mean(confidences[mask]))
    return float(ece)


def compute_probability_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    labels: list[int],
    model_classes: list[int] | None = None,
) -> dict[str, float]:
    raw_probs = np.asarray(y_proba, dtype=float)
    if model_classes is not None and raw_probs.shape[1] != len(labels):
        aligned = np.full((raw_probs.shape[0], len(labels)), 1e-12, dtype=float)
        idx_map = {int(c): j for j, c in enumerate(labels)}
        for col_i, cls_val in enumerate(model_classes):
            if int(cls_val) in idx_map:
                aligned[:, idx_map[int(cls_val)]] = raw_probs[:, col_i]
        raw_probs = aligned
    elif raw_probs.shape[1] != len(labels):
        # Fallback: cannot align unknown columns -> report safe null metrics
        return {"log_loss": None, "brier_score": None, "ece": None}

    probs = np.clip(raw_probs, 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return {
        "log_loss": round(float(log_loss(y_true, probs, labels=labels)), 4),
        "brier_score": round(multiclass_brier_score(y_true, probs, len(labels)), 4),
        "ece": round(expected_calibration_error(y_true, probs), 4),
    }
