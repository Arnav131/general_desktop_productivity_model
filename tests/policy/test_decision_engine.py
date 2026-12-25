"""
Unit tests for the shared activity decision contract (`decide_activity_status`)
and its alignment across runtime (`predict.py` / `decision_engine.py`) and
offline evaluation (`evaluate.py`).
"""

from __future__ import annotations

import math

import numpy as np

from backend.ml.dataset_schema import ACTIVITY_CLASSES
from backend.ml.evaluate import compute_metrics
from backend.policy.decision_engine import decide_activity_status, decide_productivity


def _probs(target: str, conf: float) -> dict[str, float]:
    others = [v for v in ACTIVITY_CLASSES.values() if v != target]
    rem = (1.0 - conf) / len(others)
    out = {k: rem for k in others}
    out[target] = conf
    return out


def test_high_confidence_normal_activity_is_automatic():
    d = decide_activity_status(
        predicted_activity="software_development",
        probabilities=_probs("software_development", 0.85),
        confidence_threshold=0.60,
    )
    assert d.decision_status == "automatic"
    assert d.predicted_activity == "software_development"
    assert d.final_activity == "software_development"
    assert d.requires_review is False
    assert d.decision_reason == "high_confidence_automatic"
    assert abs(d.confidence - 0.85) < 1e-9


def test_low_confidence_normal_activity_needs_review():
    d = decide_activity_status(
        predicted_activity="software_development",
        probabilities=_probs("software_development", 0.42),
        confidence_threshold=0.60,
    )
    assert d.decision_status == "needs_review"
    assert d.final_activity == "software_development"
    assert d.requires_review is True
    assert d.decision_reason == "low_confidence"


def test_high_confidence_uncertain_or_mixed_needs_review():
    d = decide_activity_status(
        predicted_activity="uncertain_or_mixed",
        probabilities=_probs("uncertain_or_mixed", 0.95),
        confidence_threshold=0.60,
    )
    assert d.decision_status == "needs_review"
    assert d.final_activity == "uncertain_or_mixed"
    assert d.requires_review is True
    assert d.decision_reason == "uncertain_or_mixed"

    # Runtime productivity engine must apply the same policy
    p = decide_productivity(
        activity_class="uncertain_or_mixed",
        activity_confidence=0.95,
        probabilities=_probs("uncertain_or_mixed", 0.95),
    )
    assert p.personal_productivity == "needs_review"
    assert p.decision_source == "uncertain_or_mixed"


def test_low_confidence_uncertain_or_mixed_needs_review():
    d = decide_activity_status(
        predicted_activity="uncertain_or_mixed",
        probabilities=_probs("uncertain_or_mixed", 0.31),
        confidence_threshold=0.60,
    )
    assert d.decision_status == "needs_review"
    assert d.requires_review is True
    assert d.decision_reason == "uncertain_or_mixed"


def test_user_confirmed_activity_not_overwritten_by_model():
    d = decide_activity_status(
        predicted_activity="social_media",
        probabilities=_probs("social_media", 0.97),
        user_override={"activity_label": "research_and_reading", "label_status": "user_confirmed"},
    )
    assert d.decision_status == "user_confirmed"
    assert d.predicted_activity == "social_media"
    assert d.final_activity == "research_and_reading"
    assert d.requires_review is False
    assert d.decision_reason == "user_confirmed"


def test_user_override_string_and_rejected_override():
    d_ok = decide_activity_status(
        predicted_activity="entertainment",
        probabilities=_probs("entertainment", 0.92),
        user_override="technical_learning",
    )
    assert d_ok.decision_status == "user_confirmed"
    assert d_ok.final_activity == "technical_learning"
    assert d_ok.requires_review is False

    # Rejected override must NOT override model prediction
    d_rej = decide_activity_status(
        predicted_activity="entertainment",
        probabilities=_probs("entertainment", 0.92),
        user_override={"activity_label": "technical_learning", "label_status": "rejected"},
    )
    assert d_rej.decision_status == "automatic"
    assert d_rej.final_activity == "entertainment"


def test_excluded_activities_and_idle_handling():
    d_flag = decide_activity_status(
        predicted_activity="software_development",
        probabilities=_probs("software_development", 0.99),
        is_excluded=True,
    )
    assert d_flag.decision_status == "excluded"
    assert d_flag.final_activity is None
    assert d_flag.requires_review is False
    assert d_flag.decision_reason == "privacy_excluded"

    d_app = decide_activity_status(
        predicted_activity="software_development",
        probabilities=_probs("software_development", 0.99),
        process_name="KeePass.exe",
        excluded_apps=["keepass.exe"],
    )
    assert d_app.decision_status == "excluded"
    assert d_app.decision_reason == "privacy_excluded"

    d_dom = decide_activity_status(
        predicted_activity="communication",
        probabilities=_probs("communication", 0.95),
        domain="sub.mail.google.com",
        excluded_domains=["mail.google.com"],
    )
    assert d_dom.decision_status == "excluded"
    assert d_dom.decision_reason == "privacy_excluded"

    d_idle = decide_activity_status(
        predicted_activity="system_and_idle",
        probabilities=_probs("system_and_idle", 0.25),
    )
    assert d_idle.decision_status == "excluded"
    assert d_idle.final_activity == "system_and_idle"
    assert d_idle.requires_review is False
    assert d_idle.decision_reason == "idle_excluded"


def test_missing_or_malformed_probabilities_fail_closed():
    bad_inputs = [
        None,
        {},
        [],
        [0.0] * 11,
        [math.nan, 0.5, 0.5],
        [math.inf, 0.0, 0.0],
        [-0.2, 0.7, 0.5],
        ["bad", 0.5, 0.5],
        [True, False],
        {"entertainment": 1.0},  # predicted key missing
    ]
    for bad in bad_inputs:
        d = decide_activity_status(
            predicted_activity="software_development",
            probabilities=bad,
        )
        assert d.decision_status == "needs_review", f"Failed on {bad!r}"
        assert d.requires_review is True
        assert d.confidence == 0.0
        assert d.decision_reason == "invalid_probabilities"


def test_confidence_exact_threshold_and_just_below_unrounded():
    d_exact = decide_activity_status(
        predicted_activity="technical_learning",
        probabilities=_probs("technical_learning", 0.60),
        confidence_threshold=0.60,
    )
    assert d_exact.decision_status == "automatic"
    assert d_exact.requires_review is False

    # Unrounded 0.59996 would round to 0.6000 if rounded before comparing!
    d_below_round = decide_activity_status(
        predicted_activity="technical_learning",
        probabilities=_probs("technical_learning", 0.59996),
        confidence_threshold=0.60,
    )
    assert d_below_round.decision_status == "needs_review"
    assert d_below_round.requires_review is True
    assert d_below_round.decision_reason == "low_confidence"


def test_offline_evaluation_uses_same_decision_contract():
    # 5 rows:
    # 0: software_development pred=0 conf=0.90 -> automatic (correct)
    # 1: social_media         pred=0 conf=0.80 -> automatic (incorrect!)
    # 2: uncertain_or_mixed   pred=10 conf=0.92 -> needs_review (uncertain_or_mixed!)
    # 3: system_and_idle      pred=9 conf=0.30 -> excluded (idle_excluded!)
    # 4: academic_study       pred=2 conf=0.59996 -> user_confirmed override
    def vec(idx: int, conf: float) -> np.ndarray:
        arr = np.full(11, (1.0 - conf) / 10.0, dtype=float)
        arr[idx] = conf
        return arr

    y_true = [0, 7, 10, 9, 2]
    y_pred = [0, 0, 10, 9, 2]
    y_proba = np.vstack(
        [
            vec(0, 0.90),
            vec(0, 0.80),
            vec(10, 0.92),
            vec(9, 0.30),
            vec(2, 0.59996),
        ]
    )
    m = compute_metrics(
        y_true,
        y_pred,
        y_proba,
        confidence_threshold=0.60,
        user_overrides=[None, None, None, None, {"activity_label": "academic_study"}],
    )
    dm = m["decision_metrics"]
    assert dm["decision_counts"] == {
        "automatic": 2,
        "needs_review": 1,
        "user_confirmed": 1,
        "excluded": 1,
    }
    assert dm["non_excluded_rows"] == 4
    assert dm["excluded_count"] == 1
    assert dm["automatic_coverage"] == 0.5
    assert dm["review_rate"] == 0.25  # 1 / 4 non-excluded (NOT 2/5!)
    assert dm["review_rate_over_total"] == 0.2  # 1 / 5
    assert dm["user_confirmed_coverage"] == 0.25
    assert dm["automatic_accuracy"] == 0.5  # 1 of 2 automatic correct
    assert dm["automatic_error_rate"] == 0.5
    assert dm["high_conf_incorrect_automatic"] == 1
    assert dm["uncertain_or_mixed_predicted_count"] == 1
    assert dm["review_precision"] == 1.0  # the 1 review row was truly uncertain_or_mixed
    # Overall accuracy MUST reflect all 5 rows (4/5 = 0.8), NOT automatic-only (0.5)!
    assert m["accuracy"] == 0.8
    assert m["high_conf_accuracy"] == 0.5
