"""
Phase 9: Unified Productivity Ensemble Fusion Engine (Desktop + YouTube).

Hard precedence (Plan Section 12):
1. Idle / lock / privacy-excluded -> 'excluded'
2. Explicit user-confirmed override -> 'user_confirmed' / 'user_override'
3. Explicit domain/app productivity rules -> personal productivity override
4. Specialist routing:
   - ONLY foreground `youtube.com` / `m.youtube.com` video pages
     (`/watch`, `/shorts`, `/live`; NEVER `music.youtube.com`!) invoke YouTube specialist.
   - If YouTube specialist is confident (>= threshold), YouTube leads.
   - If YouTube specialist is uncertain (< threshold), confidence-weighted fallback/fusion
     with Desktop, routing to `needs_review` if still < threshold.
   - If YouTube specialist is unreachable/offline, gracefully falls back to Desktop.
5. All other apps & sites -> Desktop classifier leads.

Anti-double-counting guarantee:
- `merge_unified_timeline()` links overlapping YouTube watch records onto the matching
  foreground browser session instead of summing both durations.
"""

from __future__ import annotations

from typing import Any, Callable

from backend.config import SCHEMA_VERSION, load_taxonomy_config
from backend.ingestion.normalizer import lookup_app_category, lookup_domain_category, parse_utc_datetime
from backend.integration.youtube_client import (
    call_youtube_classifier,
    is_youtube_video_session,
    map_youtube_class_to_activity,
)
from backend.ml.predict import ModelUnavailableError, get_desktop_predictor
from backend.policy.decision_engine import decide_activity_status, decide_productivity


def _extract_video_id(url_path: str | None, fallback: str) -> str:
    path = (url_path or "").strip()
    if path.startswith("/shorts/") or path.startswith("/live/"):
        parts = [p for p in path.split("/") if p]
        if len(parts) >= 2:
            return parts[1][:32]
    return fallback


def classify_unified(
    record: dict[str, Any],
    *,
    user_override: dict[str, Any] | None = None,
    youtube_classify_fn: Callable[..., dict[str, Any] | None] | None = call_youtube_classifier,
    desktop_predictor=None,
) -> dict[str, Any]:
    """
    Fuse Desktop General Classifier (:8001) and YouTube Specialist (:8000) under a
    single common contract (`schema_version = "1.0"`).
    """
    cfg = load_taxonomy_config()
    priv = cfg.get("privacy_defaults", {})
    threshold = float(cfg.get("policy_defaults", {}).get("confidence_threshold", 0.60))

    proc = record.get("process_name")
    domain = record.get("domain")
    url_path = record.get("url_path") or ""
    title = record.get("page_title") or record.get("window_title") or ""
    is_idle = bool(record.get("is_idle", False))
    is_excluded = bool(record.get("is_excluded", False))

    # 1 & 2. Check exclusions and user override FIRST (before any model call!)
    pre = decide_activity_status(
        predicted_activity=None,
        probabilities=None,
        confidence_threshold=threshold,
        user_override=user_override,
        is_idle=is_idle,
        is_excluded=is_excluded,
        process_name=proc,
        domain=domain,
        excluded_apps=priv.get("excluded_apps"),
        excluded_domains=priv.get("excluded_domains"),
    )
    if pre.decision_status == "excluded":
        return {
            "schema_version": SCHEMA_VERSION,
            "session_id": record.get("session_id"),
            "source_models": [],
            "leading_model": "policy_guard",
            "fallback_used": False,
            "activity_class": pre.final_activity or "excluded",
            "activity_confidence": 0.0,
            "decision_status": "excluded",
            "requires_review": False,
            "personal_productivity": "excluded",
            "decision_source": pre.decision_reason,
            "decision_reason": "Excluded idle or privacy-protected session.",
            "desktop_prediction": None,
            "youtube_prediction": None,
            "duration_seconds": int(record.get("duration_seconds") or record.get("active_seconds") or 0),
        }

    # Build enriched record for desktop classifier
    desk_input = {
        **record,
        "app_category": record.get("app_category") or lookup_app_category(proc),
        "domain_category": record.get("domain_category") or lookup_domain_category(domain),
        "page_title": record.get("page_title") or record.get("window_title") or "",
        "url_path": url_path,
    }

    # Call desktop classifier (local, fast)
    desk_pred_obj = None
    desk_payload = None
    predictor = desktop_predictor or get_desktop_predictor()
    try:
        desk_pred_obj = predictor.predict(desk_input)
        desk_payload = {
            "activity_class": desk_pred_obj.activity_class,
            "confidence": desk_pred_obj.activity_confidence,
            "decision_status": desk_pred_obj.decision_status,
            "model_version": desk_pred_obj.model_version,
        }
    except ModelUnavailableError:
        desk_payload = None

    # Specialist routing ONLY for YouTube video pages (NEVER music.youtube.com!)
    yt_eligible = is_youtube_video_session(domain, url_path)
    yt_raw = None
    yt_payload = None
    source_models = ["desktop_general"] if desk_payload else []
    fallback_used = False

    if yt_eligible and youtube_classify_fn is not None:
        yt_raw = youtube_classify_fn(
            video_id=_extract_video_id(url_path, str(record.get("video_id") or record.get("session_id") or "yt_live")),
            title=title,
            channel=str(record.get("channel") or ""),
            video_url=f"https://{domain}{url_path}" if domain else "",
        )
        if yt_raw is not None:
            mapped_act = map_youtube_class_to_activity(yt_raw)
            yt_conf = float(yt_raw.get("confidence") or 0.0)
            yt_payload = {
                "content_class": yt_raw.get("content_class") or yt_raw.get("content_category"),
                "mapped_activity_class": mapped_act,
                "confidence": round(yt_conf, 4),
                "personal_productivity": yt_raw.get("personal_productivity"),
                "decision_source": yt_raw.get("decision_source"),
                "model_version": yt_raw.get("model_version"),
            }
            source_models.append("youtube_specialist")
        else:
            fallback_used = True

    # Fusion logic: YouTube leads video pages when available; Desktop leads all else
    leading_model = "desktop_general"
    chosen_activity = desk_pred_obj.activity_class if desk_pred_obj else "uncertain_or_mixed"
    chosen_conf = (
        float(desk_pred_obj.raw_probabilities.get(chosen_activity, 0.0))
        if (desk_pred_obj and desk_pred_obj.raw_probabilities)
        else (desk_pred_obj.activity_confidence if desk_pred_obj else 0.0)
    )
    chosen_probs = desk_pred_obj.raw_probabilities if desk_pred_obj else None

    if yt_payload and yt_payload["mapped_activity_class"]:
        yt_conf = float(yt_raw.get("confidence") or 0.0)
        yt_act = yt_payload["mapped_activity_class"]
        if yt_conf >= threshold:
            leading_model = "youtube_specialist"
            chosen_activity = yt_act
            chosen_conf = yt_conf
            chosen_probs = {yt_act: yt_conf, "__other__": max(0.0, 1.0 - yt_conf)}
        elif desk_pred_obj is not None:
            # Soft confidence-weighted fusion when specialist is below threshold
            desk_conf = chosen_conf
            if yt_conf >= desk_conf:
                leading_model = "ensemble_youtube_soft"
                chosen_activity = yt_act
                chosen_conf = yt_conf
                chosen_probs = {yt_act: yt_conf, "__other__": max(0.0, 1.0 - yt_conf)}
            else:
                leading_model = "ensemble_desktop_soft"
    elif not desk_payload:
        leading_model = "unavailable"
        chosen_probs = None

    act_dec = decide_activity_status(
        predicted_activity=chosen_activity,
        probabilities=chosen_probs,
        confidence_threshold=threshold,
        user_override=user_override,
        is_idle=is_idle,
        is_excluded=is_excluded,
        process_name=proc,
        domain=domain,
        excluded_apps=priv.get("excluded_apps"),
        excluded_domains=priv.get("excluded_domains"),
    )

    prod_dec = decide_productivity(
        activity_class=act_dec.final_activity or chosen_activity,
        activity_confidence=act_dec.confidence,
        process_name=proc,
        domain=domain,
        is_idle=is_idle,
        is_excluded=is_excluded,
        user_override=user_override,
        probabilities=chosen_probs,
        confidence_threshold=threshold,
        excluded_apps=priv.get("excluded_apps"),
        excluded_domains=priv.get("excluded_domains"),
    )

    # Respect YouTube specialist's personal productivity label only if policy didn't hit a user/domain/app rule
    final_prod = prod_dec.personal_productivity
    final_source = prod_dec.decision_source
    final_reason = prod_dec.reason
    if (
        leading_model == "youtube_specialist"
        and prod_dec.decision_source == "policy_engine"
        and yt_payload
        and yt_payload.get("personal_productivity") in {"productive", "unproductive", "needs_review"}
    ):
        final_prod = yt_payload["personal_productivity"]
        final_source = f"youtube_specialist:{yt_payload.get('decision_source') or 'model'}"
        final_reason = f"YouTube specialist ({yt_payload.get('model_version')}) led foreground video session."

    return {
        "schema_version": SCHEMA_VERSION,
        "session_id": record.get("session_id"),
        "source_models": source_models,
        "leading_model": leading_model,
        "fallback_used": fallback_used,
        "youtube_route_eligible": yt_eligible,
        "activity_class": act_dec.final_activity or chosen_activity,
        "activity_confidence": round(float(act_dec.confidence), 4),
        "decision_status": act_dec.decision_status,
        "requires_review": act_dec.requires_review,
        "personal_productivity": final_prod,
        "decision_source": final_source,
        "decision_reason": final_reason,
        "desktop_prediction": desk_payload,
        "youtube_prediction": yt_payload,
        "duration_seconds": int(record.get("duration_seconds") or record.get("active_seconds") or 0),
    }


def merge_unified_timeline(
    desktop_sessions: list[dict[str, Any]],
    youtube_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Link overlapping YouTube watch records onto foreground browser sessions so
    real elapsed time is NEVER double-counted across Desktop + YouTube.
    """
    merged: list[dict[str, Any]] = []
    for sess in desktop_sessions:
        s_copy = dict(sess)
        s_start = parse_utc_datetime(s_copy["start_time"])
        s_end = parse_utc_datetime(s_copy["end_time"])
        linked_yt = []
        if not s_copy.get("is_idle") and not s_copy.get("is_excluded"):
            for yt in youtube_events:
                yt_ts_raw = yt.get("timestamp")
                if not yt_ts_raw:
                    continue
                yt_ts = parse_utc_datetime(yt_ts_raw)
                if s_start <= yt_ts <= s_end and is_youtube_video_session(
                    s_copy.get("domain") or "youtube.com",
                    s_copy.get("url_path") or "/watch",
                ):
                    if s_copy.get("domain") and "music.youtube.com" in str(s_copy["domain"]).lower():
                        continue
                    linked_yt.append(yt)
        s_copy["linked_youtube_events"] = linked_yt
        # Duration comes strictly from the single foreground session (zero double-counting!)
        s_copy["duration_seconds"] = int(s_copy.get("active_seconds") or s_copy.get("duration_seconds") or 0)
        merged.append(s_copy)
    return merged
