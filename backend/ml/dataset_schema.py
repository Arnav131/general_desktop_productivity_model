"""
Strict schema & validation for reviewed desktop/browser activity training samples.

Design guarantee:
- Stores dual independent labels: activity_label (11 classes) and personal_productivity (4 states).
- Explicitly tags label_status ('user_confirmed', 'external_imported', 'synthetic_bootstrap')
  so synthetic or external records are NEVER confused with real user-confirmed ground truth.
"""

from __future__ import annotations

from typing import Any

ACTIVITY_CLASSES = {
    0: "software_development",
    1: "technical_learning",
    2: "academic_study",
    3: "research_and_reading",
    4: "writing_and_planning",
    5: "communication",
    6: "entertainment",
    7: "social_media",
    8: "shopping_and_browsing",
    9: "system_and_idle",
    10: "uncertain_or_mixed",
}
ACTIVITY_NAME_TO_ID = {v: k for k, v in ACTIVITY_CLASSES.items()}
VALID_PERSONAL_LABELS = frozenset({"productive", "unproductive", "needs_review", "excluded"})
VALID_LABEL_STATUSES = frozenset({"user_confirmed", "external_imported", "synthetic_bootstrap"})


def validate_sample(record: dict[str, Any]) -> dict[str, Any]:
    required = ["sample_id", "session_id", "app_name", "activity_label", "personal_productivity", "label_status"]
    missing = [k for k in required if not record.get(k)]
    if missing:
        raise ValueError(f"Missing required sample fields: {missing}")

    act = record["activity_label"]
    if act not in ACTIVITY_NAME_TO_ID:
        raise ValueError(f"Invalid activity_label: {act}")

    pers = record["personal_productivity"]
    if pers not in VALID_PERSONAL_LABELS:
        raise ValueError(f"Invalid personal_productivity: {pers}")

    status = record["label_status"]
    if status not in VALID_LABEL_STATUSES:
        raise ValueError(f"Invalid label_status: {status}")

    return {
        "sample_id": str(record["sample_id"]),
        "session_id": str(record["session_id"]),
        "timestamp": str(record.get("timestamp") or "2026-12-25T00:00:00Z"),
        "app_name": str(record.get("app_name") or ""),
        "process_name": record.get("process_name"),
        "app_category": str(record.get("app_category") or "unknown"),
        "window_title": str(record.get("window_title") or ""),
        "domain": record.get("domain"),
        "domain_category": record.get("domain_category"),
        "page_title": record.get("page_title"),
        "url_path": record.get("url_path"),
        "duration_seconds": max(0, int(record.get("duration_seconds") or 0)),
        "prev_app_category": record.get("prev_app_category"),
        "hour_utc": int(record.get("hour_utc", 12)) % 24,
        "activity_label": act,
        "activity_class_id": ACTIVITY_NAME_TO_ID[act],
        "personal_productivity": pers,
        "label_status": status,
        "source": str(record.get("source") or status),
        "reviewed_at": record.get("reviewed_at"),
        "notes": str(record.get("notes") or ""),
    }
