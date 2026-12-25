"""
Evaluation helper for 11-class Desktop Activity Classification.
Reports overall classification metrics separately from runtime-aligned decision
metrics computed via the single shared `decide_activity_status` contract.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from backend.ml.calibration import compute_probability_metrics
from backend.ml.dataset_schema import ACTIVITY_CLASSES
from backend.policy.decision_engine import ActivityDecision, decide_activity_status

ALL_LABELS = sorted(ACTIVITY_CLASSES.keys())
ALL_NAMES = [ACTIVITY_CLASSES[i] for i in ALL_LABELS]


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_proba: np.ndarray | None = None,
    confidence_threshold: float = 0.60,
    *,
    user_overrides: Sequence[Any] | None = None,
    is_idle: Sequence[bool] | None = None,
    is_excluded: Sequence[bool] | None = None,
    process_names: Sequence[str | None] | None = None,
    domains: Sequence[str | None] | None = None,
    excluded_apps: Collection[str] | None = None,
    excluded_domains: Collection[str] | None = None,
) -> dict:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    n = int(len(yt))

    rep = classification_report(
        yt,
        yp,
        labels=ALL_LABELS,
        target_names=ALL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": round(float(rep[name]["precision"]), 4),
            "recall": round(float(rep[name]["recall"]), 4),
            "f1": round(float(rep[name]["f1-score"]), 4),
            "support": int(rep[name]["support"]),
        }
        for name in ALL_NAMES
    }

    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(yt, yp, average="weighted", zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(yt, yp, labels=ALL_LABELS).tolist(),
        "labels": ALL_NAMES,
    }
    if y_proba is not None:
        probs = np.asarray(y_proba, dtype=float)
        if probs.ndim == 2 and probs.shape[0] == n and np.all(np.isfinite(probs)):
            metrics.update(compute_probability_metrics(yt, probs, ALL_LABELS))
        else:
            metrics.update({"log_loss": None, "brier_score": None, "ece": None})

        # Evaluate EVERY row through the exact shared runtime decision contract
        decisions: list[ActivityDecision] = []
        for i in range(n):
            pred_name = ACTIVITY_CLASSES.get(int(yp[i]), None)
            row_prob = probs[i] if (probs.ndim == 2 and probs.shape[0] == n) else None
            dec = decide_activity_status(
                predicted_activity=pred_name,
                probabilities=row_prob,
                confidence_threshold=confidence_threshold,
                user_override=user_overrides[i] if user_overrides is not None else None,
                is_idle=bool(is_idle[i]) if is_idle is not None else False,
                is_excluded=bool(is_excluded[i]) if is_excluded is not None else False,
                process_name=process_names[i] if process_names is not None else None,
                domain=domains[i] if domains is not None else None,
                excluded_apps=excluded_apps,
                excluded_domains=excluded_domains,
            )
            decisions.append(dec)

        counts = {"automatic": 0, "needs_review": 0, "user_confirmed": 0, "excluded": 0}
        auto_correct = 0
        auto_incorrect = 0
        review_tp = 0  # predicted wrong OR truly uncertain_or_mixed
        uncertain_pred_count = 0

        for i, dec in enumerate(decisions):
            counts[dec.decision_status] += 1
            true_name = ACTIVITY_CLASSES.get(int(yt[i]))
            if dec.predicted_activity == "uncertain_or_mixed":
                uncertain_pred_count += 1
            if dec.decision_status == "automatic":
                if dec.final_activity == true_name:
                    auto_correct += 1
                else:
                    auto_incorrect += 1
            elif dec.decision_status == "needs_review":
                if dec.predicted_activity != true_name or true_name == "uncertain_or_mixed":
                    review_tp += 1

        non_excluded = n - counts["excluded"]
        auto_n = counts["automatic"]
        rev_n = counts["needs_review"]

        auto_acc = round(float(auto_correct / auto_n), 4) if auto_n > 0 else None
        auto_err = round(float(auto_incorrect / auto_n), 4) if auto_n > 0 else None
        rev_rate = round(float(rev_n / non_excluded), 4) if non_excluded > 0 else 0.0
        rev_rate_total = round(float(rev_n / n), 4) if n > 0 else 0.0
        auto_cov = round(float(auto_n / non_excluded), 4) if non_excluded > 0 else 0.0
        auto_cov_total = round(float(auto_n / n), 4) if n > 0 else 0.0
        usr_cov = round(float(counts["user_confirmed"] / non_excluded), 4) if non_excluded > 0 else 0.0
        rev_prec = round(float(review_tp / rev_n), 4) if rev_n > 0 else None

        metrics["review_rate"] = rev_rate
        metrics["review_rate_over_total"] = rev_rate_total
        metrics["high_conf_accuracy"] = auto_acc
        metrics["decision_metrics"] = {
            "confidence_threshold": float(confidence_threshold),
            "review_rate_definition": "needs_review / (automatic + needs_review + user_confirmed)",
            "total_rows": n,
            "non_excluded_rows": non_excluded,
            "excluded_count": counts["excluded"],
            "decision_counts": counts,
            "automatic_coverage": auto_cov,
            "automatic_coverage_over_total": auto_cov_total,
            "review_rate": rev_rate,
            "review_rate_over_total": rev_rate_total,
            "user_confirmed_coverage": usr_cov,
            "uncertain_or_mixed_predicted_count": uncertain_pred_count,
            "uncertain_or_mixed_predicted_rate": round(float(uncertain_pred_count / n), 4) if n > 0 else 0.0,
            "automatic_correct": auto_correct,
            "automatic_accuracy": auto_acc,
            "automatic_error_rate": auto_err,
            "high_conf_incorrect_automatic": auto_incorrect,
            "review_precision": rev_prec,
        }
    return metrics
