"""
Dual-label annotation & append-only JSONL review store.

Pulls unreviewed activity sessions from SQLite and saves explicit user-confirmed
records into data/reviewed/reviewed_activities.jsonl (or evaluation/golden_test.jsonl).
Never converts automatic model predictions into confirmed labels.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import get_data_dir, ROOT
from backend.ingestion.normalizer import parse_utc_datetime
from backend.ml.dataset_schema import validate_sample
from backend.storage.database import list_sessions


def reviewed_path() -> Path:
    return get_data_dir() / "reviewed" / "reviewed_activities.jsonl"


def golden_test_path() -> Path:
    return ROOT / "evaluation" / "golden_test.jsonl"


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    return rows


def load_golden_records(path: Path | None = None) -> list[dict[str, Any]]:
    return read_jsonl(path or golden_test_path())


def load_reviewed_records(
    path: Path | None = None,
    *,
    confirmed_only: bool = False,
    exclude_excluded: bool = False,
) -> list[dict[str, Any]]:
    rows = read_jsonl(path or reviewed_path())
    # Latest review per session_id wins while keeping append-only history on disk
    by_session: dict[str, dict[str, Any]] = {}
    for r in rows:
        sid = r.get("session_id")
        if sid:
            by_session[sid] = r
    out = list(by_session.values())
    if confirmed_only:
        out = [r for r in out if r.get("label_status") == "user_confirmed"]
    if exclude_excluded:
        out = [
            r
            for r in out
            if r.get("personal_productivity") != "excluded" and r.get("label_status") != "excluded"
        ]
    return out


def save_annotated_session(
    session: dict[str, Any],
    *,
    activity_label: str,
    personal_productivity: str,
    notes: str = "",
    to_golden: bool = False,
    target_path: Path | None = None,
    action: str | None = None,
    label_status: str | None = None,
    original_predicted_activity: str | None = None,
    original_prediction_confidence: float | None = None,
    original_model_version: str | None = None,
) -> dict[str, Any]:
    start_ts = session.get("start_time") or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    try:
        hour_utc = parse_utc_datetime(start_ts).hour
    except ValueError:
        hour_utc = 12

    effective_status = label_status or (
        "user_confirmed" if personal_productivity != "excluded" else "user_confirmed"
    )
    if personal_productivity == "excluded" and label_status is None:
        effective_status = "user_confirmed"  # schema-valid; excluded filtered explicitly by export

    pred_act = original_predicted_activity or session.get("predicted_activity")
    pred_conf = (
        original_prediction_confidence
        if original_prediction_confidence is not None
        else session.get("prediction_confidence")
    )
    model_ver = original_model_version or session.get("model_version")
    resolved_action = action or (
        "excluded"
        if personal_productivity == "excluded"
        else ("corrected" if (pred_act and pred_act != activity_label) else "confirmed")
    )

    sample = validate_sample(
        {
            "sample_id": f"sample_{uuid.uuid4().hex[:10]}",
            "session_id": session["session_id"],
            "timestamp": start_ts,
            "app_name": session.get("app_name") or "Unknown",
            "process_name": session.get("process_name"),
            "app_category": session.get("app_category") or "unknown",
            "window_title": session.get("window_title") or "",
            "domain": session.get("domain"),
            "domain_category": session.get("domain_category"),
            "page_title": session.get("page_title"),
            "url_path": session.get("url_path"),
            "duration_seconds": session.get("active_seconds") or session.get("duration_seconds") or 0,
            "prev_app_category": session.get("prev_app_category"),
            "hour_utc": hour_utc,
            "activity_label": activity_label,
            "personal_productivity": personal_productivity,
            "label_status": effective_status,
            "source": "local_reviewed",
            "reviewed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "notes": notes,
        }
    )
    # Preserve immutable provenance metadata alongside validated schema fields
    sample["annotation_action"] = resolved_action
    sample["original_predicted_activity"] = pred_act
    sample["original_prediction_confidence"] = pred_conf
    sample["original_model_version"] = model_ver
    sample["activity_source"] = session.get("activity_source") or "desktop"

    out_path = target_path or (golden_test_path() if to_golden else reviewed_path())
    if to_golden:
        existing_sids = {r.get("session_id") for r in read_jsonl(out_path)}
        if sample["session_id"] in existing_sids:
            return {"status": "duplicate_ignored", "sample": sample}

    _append_jsonl(out_path, sample)
    return {"status": "saved", "path": str(out_path), "sample": sample}


def get_unreviewed_sessions(limit: int = 50) -> list[dict[str, Any]]:
    reviewed_ids = {r.get("session_id") for r in read_jsonl(reviewed_path())}
    golden_ids = {r.get("session_id") for r in load_golden_records()}
    excluded = reviewed_ids | golden_ids
    _, sessions = list_sessions(limit=limit * 3, offset=0)
    out = [
        s
        for s in sessions
        if s["session_id"] not in excluded and not s.get("is_excluded")
    ]
    return out[:limit]
