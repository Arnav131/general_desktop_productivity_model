"""
Shared Activity Review Decision Contract & Deterministic Personal Productivity Engine.

Activity-level decision (`decide_activity_status`) is pure, SQLite-free, and used
identically by runtime prediction, runtime policy, and offline evaluation.
It NEVER infers personal productivity ('productive' / 'unproductive').

Activity-level precedence:
1. Privacy-excluded app/domain or explicit `is_excluded` -> 'excluded'
2. Idle / lock screen / `system_and_idle` -> 'excluded'
3. Explicit user-confirmed activity override -> 'user_confirmed'
4. Missing or malformed probabilities (fail-closed) -> 'needs_review'
5. `uncertain_or_mixed` prediction (at any confidence) -> 'needs_review'
6. Unrounded confidence < threshold (default 0.60) -> 'needs_review'
7. Otherwise -> 'automatic'

Personal productivity precedence (`decide_productivity`):
1. Idle / lock screen / `system_and_idle` -> 'excluded'
2. Privacy-excluded app/domain -> 'excluded'
3. Explicit user-confirmed override for this session_id
4. Explicit domain rule (SQLite domain_rules)
5. Explicit application rule (SQLite application_rules)
6. Optional personal binary ML model hook (Phase 7)
7. Shared activity review gate (`invalid_probabilities`, `uncertain_or_mixed`,
   or unrounded confidence < threshold) -> 'needs_review'
8. Policy category defaults from config/taxonomy_and_policy.json

Never conflates activity_confidence with personal productivity probability.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from backend.config import load_taxonomy_config
from backend.policy.productivity_rules import get_application_rule, get_domain_rule

VALID_ACTIVITY_DECISION_STATUSES = frozenset(
    {"automatic", "needs_review", "user_confirmed", "excluded"}
)


@dataclass(frozen=True)
class ActivityDecision:
    predicted_activity: str | None
    final_activity: str | None
    decision_status: str  # automatic | needs_review | user_confirmed | excluded
    confidence: float
    requires_review: bool
    decision_reason: str


@dataclass(frozen=True)
class ProductivityDecision:
    personal_productivity: str  # productive | unproductive | needs_review | excluded
    decision_source: str
    reason: str
    personal_model_version: str | None = None


def _is_valid_prob_value(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f) and f >= 0.0


def _matches_exclusion(
    process_name: str | None,
    domain: str | None,
    excluded_apps: Collection[str] | None,
    excluded_domains: Collection[str] | None,
) -> bool:
    if process_name and excluded_apps:
        proc_key = process_name.strip().lower()
        if proc_key in {a.strip().lower() for a in excluded_apps if a}:
            return True
    if domain and excluded_domains:
        dom_key = domain.strip().lower().removeprefix("www.")
        excl_set = {d.strip().lower().removeprefix("www.") for d in excluded_domains if d}
        if dom_key in excl_set:
            return True
        if any(dom_key.endswith(f".{excl}") for excl in excl_set if excl):
            return True
    return False


def _extract_user_confirmed_activity(user_override: Mapping[str, Any] | str | None) -> str | None:
    if user_override is None:
        return None
    if isinstance(user_override, str):
        val = user_override.strip()
        return val or None
    if isinstance(user_override, Mapping):
        if user_override.get("label_status") == "rejected":
            return None
        for key in ("activity_label", "activity_class", "final_activity"):
            raw = user_override.get(key)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    return None


def _resolve_confidence(
    predicted_activity: str | None,
    probabilities: Mapping[str, float] | Sequence[float] | np.ndarray | None,
) -> tuple[str | None, float | None]:
    """
    Validate and normalize probabilities without rounding.
    Returns (resolved_predicted_activity, unrounded_confidence), or (predicted_activity, None)
    when probabilities are missing or malformed (fail-closed).
    """
    if probabilities is None:
        return predicted_activity, None

    if isinstance(probabilities, Mapping):
        if not probabilities:
            return predicted_activity, None
        clean: dict[str, float] = {}
        for k, v in probabilities.items():
            if not _is_valid_prob_value(v):
                return predicted_activity, None
            clean[str(k)] = float(v)
        total = sum(clean.values())
        if not math.isfinite(total) or total <= 0.0:
            return predicted_activity, None
        norm = {k: v / total for k, v in clean.items()}
        if predicted_activity is None:
            resolved = max(norm.items(), key=lambda kv: kv[1])[0]
            return resolved, float(norm[resolved])
        if predicted_activity not in norm:
            return predicted_activity, None
        return predicted_activity, float(norm[predicted_activity])

    # Sequence / ndarray path
    if isinstance(probabilities, (str, bytes)):
        return predicted_activity, None
    try:
        arr = np.asarray(probabilities, dtype=object)
    except Exception:
        return predicted_activity, None
    if arr.ndim != 1 or arr.size == 0:
        return predicted_activity, None
    vals = []
    for item in arr.tolist():
        if not _is_valid_prob_value(item):
            return predicted_activity, None
        vals.append(float(item))
    total = sum(vals)
    if not math.isfinite(total) or total <= 0.0:
        return predicted_activity, None
    conf = max(vals) / total
    return predicted_activity, float(conf)


def decide_activity_status(
    *,
    predicted_activity: str | None = None,
    probabilities: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    confidence_threshold: float = 0.60,
    user_override: Mapping[str, Any] | str | None = None,
    is_idle: bool = False,
    is_excluded: bool = False,
    process_name: str | None = None,
    domain: str | None = None,
    excluded_apps: Collection[str] | None = None,
    excluded_domains: Collection[str] | None = None,
) -> ActivityDecision:
    """
    Single shared activity-level review decision contract used identically by
    runtime inference, policy engine, and offline evaluation.
    """
    # 1. Privacy exclusion
    if is_excluded or _matches_exclusion(process_name, domain, excluded_apps, excluded_domains):
        return ActivityDecision(
            predicted_activity=predicted_activity,
            final_activity=None,
            decision_status="excluded",
            confidence=0.0,
            requires_review=False,
            decision_reason="privacy_excluded",
        )

    # 2. Idle / lock / system_and_idle exclusion
    if is_idle or predicted_activity == "system_and_idle":
        return ActivityDecision(
            predicted_activity=predicted_activity,
            final_activity="system_and_idle",
            decision_status="excluded",
            confidence=0.0,
            requires_review=False,
            decision_reason="idle_excluded",
        )

    # 3. User-confirmed activity override never gets overwritten by the model
    confirmed_activity = _extract_user_confirmed_activity(user_override)
    if confirmed_activity is not None:
        _, conf_opt = _resolve_confidence(predicted_activity, probabilities)
        return ActivityDecision(
            predicted_activity=predicted_activity,
            final_activity=confirmed_activity,
            decision_status="user_confirmed",
            confidence=float(conf_opt) if conf_opt is not None else 0.0,
            requires_review=False,
            decision_reason="user_confirmed",
        )

    # 4. Validate probabilities (fail-closed)
    resolved_pred, conf = _resolve_confidence(predicted_activity, probabilities)
    if conf is None or not resolved_pred:
        return ActivityDecision(
            predicted_activity=resolved_pred,
            final_activity=None,
            decision_status="needs_review",
            confidence=0.0,
            requires_review=True,
            decision_reason="invalid_probabilities",
        )

    # 5. Explicit uncertain_or_mixed review policy (regardless of confidence)
    if resolved_pred == "uncertain_or_mixed":
        return ActivityDecision(
            predicted_activity=resolved_pred,
            final_activity=resolved_pred,
            decision_status="needs_review",
            confidence=conf,
            requires_review=True,
            decision_reason="uncertain_or_mixed",
        )

    # 6. Unrounded confidence threshold gate (exact threshold == automatic)
    if conf < float(confidence_threshold):
        return ActivityDecision(
            predicted_activity=resolved_pred,
            final_activity=resolved_pred,
            decision_status="needs_review",
            confidence=conf,
            requires_review=True,
            decision_reason="low_confidence",
        )

    # 7. High-confidence automatic acceptance
    return ActivityDecision(
        predicted_activity=resolved_pred,
        final_activity=resolved_pred,
        decision_status="automatic",
        confidence=conf,
        requires_review=False,
        decision_reason="high_confidence_automatic",
    )


def decide_productivity(
    *,
    activity_class: str,
    activity_confidence: float,
    process_name: str | None = None,
    domain: str | None = None,
    is_idle: bool = False,
    is_excluded: bool = False,
    user_override: dict[str, Any] | None = None,
    personal_model_fn: Callable[[], tuple[str, float, str] | None] | None = None,
    probabilities: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    confidence_threshold: float | None = None,
    excluded_apps: Collection[str] | None = None,
    excluded_domains: Collection[str] | None = None,
) -> ProductivityDecision:
    policy_cfg = load_taxonomy_config().get("policy_defaults", {})
    threshold = float(
        confidence_threshold
        if confidence_threshold is not None
        else policy_cfg.get("confidence_threshold", 0.60)
    )

    # Build a lossless probability input when callers only supply scalar activity_confidence
    prob_input: Mapping[str, float] | Sequence[float] | np.ndarray | None = probabilities
    if prob_input is None:
        if _is_valid_prob_value(activity_confidence) and float(activity_confidence) <= 1.0:
            c = float(activity_confidence)
            prob_input = {activity_class: c, "__other__": 1.0 - c}
        else:
            prob_input = None

    # 1 & 2. Idle / privacy exclusions via shared decision contract
    pre = decide_activity_status(
        predicted_activity=activity_class,
        probabilities=prob_input,
        confidence_threshold=threshold,
        is_idle=is_idle,
        is_excluded=is_excluded,
        process_name=process_name,
        domain=domain,
        excluded_apps=excluded_apps,
        excluded_domains=excluded_domains,
    )
    if pre.decision_status == "excluded":
        if pre.decision_reason == "idle_excluded":
            return ProductivityDecision(
                personal_productivity="excluded",
                decision_source="idle_excluded",
                reason="Idle or system screen excluded from active productivity totals.",
            )
        return ProductivityDecision(
            personal_productivity="excluded",
            decision_source="privacy_excluded",
            reason="Excluded app or domain.",
        )

    # 3. User-confirmed override ALWAYS wins
    if user_override and user_override.get("personal_productivity") in {
        "productive",
        "unproductive",
        "needs_review",
        "excluded",
    }:
        return ProductivityDecision(
            personal_productivity=user_override["personal_productivity"],
            decision_source="user_override",
            reason=user_override.get("reason") or "Confirmed by user review.",
        )

    # 4. Domain rule
    dom_rule = get_domain_rule(domain)
    if dom_rule:
        return ProductivityDecision(
            personal_productivity=dom_rule,
            decision_source="domain_rule",
            reason=f"Matched domain rule for '{domain}'.",
        )

    # 5. Application rule
    app_rule = get_application_rule(process_name)
    if app_rule:
        return ProductivityDecision(
            personal_productivity=app_rule,
            decision_source="application_rule",
            reason=f"Matched application rule for '{process_name}'.",
        )

    # 6. Optional personal binary ML classifier (Phase 7 hook)
    if personal_model_fn is not None:
        pm = personal_model_fn()
        if pm is not None:
            label, conf, version = pm
            if label in {"productive", "unproductive"} and conf >= threshold:
                return ProductivityDecision(
                    personal_productivity=label,
                    decision_source="personal_model",
                    reason=f"Personal binary model ({version}) confidence={conf:.2f}.",
                    personal_model_version=version,
                )

    # 7. Shared activity review gate (invalid_probabilities / uncertain_or_mixed / low_confidence)
    if pre.requires_review:
        reason_text = {
            "invalid_probabilities": "Missing or malformed model probabilities.",
            "uncertain_or_mixed": "Activity predicted as 'uncertain_or_mixed'; manual review required.",
            "low_confidence": f"Activity confidence {pre.confidence:.2f} below threshold {threshold:.2f}.",
        }.get(pre.decision_reason, f"Activity requires review ({pre.decision_reason}).")
        return ProductivityDecision(
            personal_productivity="needs_review",
            decision_source=pre.decision_reason,
            reason=reason_text,
        )

    # 8. Category defaults
    if activity_class in set(policy_cfg.get("always_productive", [])):
        return ProductivityDecision(
            personal_productivity="productive",
            decision_source="policy_engine",
            reason=f"Default policy for activity '{activity_class}'.",
        )
    if activity_class in set(policy_cfg.get("always_unproductive", [])):
        return ProductivityDecision(
            personal_productivity="unproductive",
            decision_source="policy_engine",
            reason=f"Default policy for activity '{activity_class}'.",
        )
    if activity_class in set(policy_cfg.get("excluded", [])):
        return ProductivityDecision(
            personal_productivity="excluded",
            decision_source="policy_engine",
            reason=f"Default excluded policy for '{activity_class}'.",
        )
    return ProductivityDecision(
        personal_productivity="needs_review",
        decision_source="policy_engine",
        reason=f"Activity '{activity_class}' requires personal confirmation.",
    )
