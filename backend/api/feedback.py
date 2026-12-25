from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from backend.api.desktop import require_local_access
from backend.ml.annotation import (
    get_unreviewed_sessions,
    load_reviewed_records,
    save_annotated_session,
)
from backend.ml.dataset_schema import ACTIVITY_NAME_TO_ID
from backend.ml.predict import ModelUnavailableError, get_desktop_predictor
from backend.policy.productivity_rules import (
    delete_application_rule,
    delete_domain_rule,
    list_all_rules,
    set_application_rule,
    set_domain_rule,
)
from backend.storage.database import (
    delete_session,
    get_connection,
    get_session_by_id,
    init_db,
    insert_annotation_history,
    list_annotation_history,
    update_session_annotation,
)

router = APIRouter(prefix="/api/v1", tags=["feedback & rules"])


class FeedbackIn(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=100)
    activity_label: str | None = Field(default=None, max_length=60)
    personal_productivity: Literal["productive", "unproductive", "needs_review", "excluded"] = "needs_review"
    action: Literal["confirm", "correct", "mark_uncertain", "exclude", "skip"] | None = None
    reason: str | None = Field(default="", max_length=400)
    to_golden: bool = False


class RuleUpdateIn(BaseModel):
    target_type: Literal["domain", "application"]
    target_value: str = Field(..., min_length=2, max_length=200)
    action: Literal["set", "delete"] = "set"
    rule_label: Literal["productive", "unproductive", "needs_review", "excluded"] = "excluded"


def get_latest_feedback_for_session(session_id: str) -> dict | None:
    init_db()
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT * FROM user_feedback
            WHERE session_id = ? AND label_status = 'user_confirmed'
            ORDER BY reviewed_at DESC
            LIMIT 1
            """,
            (session_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def _latest_prediction_for_session(session_id: str) -> dict | None:
    init_db()
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT * FROM predictions
            WHERE session_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (session_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


@router.post("/feedback")
def submit_feedback(req: FeedbackIn, request: Request):
    require_local_access(request)

    action = req.action
    activity_label = req.activity_label
    personal_prod = req.personal_productivity

    if action == "mark_uncertain":
        activity_label = "uncertain_or_mixed"
    elif action == "exclude":
        personal_prod = "excluded"

    if activity_label and activity_label not in ACTIVITY_NAME_TO_ID:
        raise HTTPException(status_code=422, detail=f"Invalid activity_label: {activity_label}")

    matched = get_session_by_id(req.session_id)
    prev_pred = _latest_prediction_for_session(req.session_id)
    orig_pred_act = (
        prev_pred["activity_class"]
        if prev_pred
        else (matched.get("predicted_activity") if matched else None)
    )
    orig_pred_conf = (
        prev_pred["activity_confidence"]
        if prev_pred
        else (matched.get("prediction_confidence") if matched else None)
    )
    orig_model_ver = (
        prev_pred["model_version"]
        if prev_pred
        else (matched.get("model_version") if matched else None)
    )

    if action is None:
        if personal_prod == "excluded":
            action = "exclude"
        elif activity_label == "uncertain_or_mixed":
            action = "mark_uncertain"
        elif orig_pred_act and activity_label and activity_label != orig_pred_act:
            action = "correct"
        else:
            action = "confirm"

    if action == "skip":
        label_status = "skipped"
    elif action == "exclude":
        label_status = "excluded"
    else:
        label_status = "user_confirmed"

    ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    hist_id = f"ah_{uuid.uuid4().hex[:12]}"

    # Always append immutable annotation history (preserves original prediction!)
    insert_annotation_history(
        {
            "history_id": hist_id,
            "session_id": req.session_id,
            "action": action,
            "original_predicted_activity": orig_pred_act,
            "original_prediction_confidence": orig_pred_conf,
            "original_model_version": orig_model_ver,
            "user_activity_label": activity_label,
            "personal_productivity_label": personal_prod if action != "skip" else None,
            "label_status": label_status,
            "reason": req.reason or "",
            "annotated_at": ts,
        }
    )

    fb_id = None
    jsonl_status = None
    if action != "skip":
        fb_id = f"fb_{uuid.uuid4().hex[:12]}"
        init_db()
        conn = get_connection()
        try:
            conn.execute(
                """
                INSERT INTO user_feedback (
                    feedback_id, session_id, activity_label, personal_productivity,
                    label_status, reason, reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fb_id,
                    req.session_id,
                    activity_label,
                    personal_prod,
                    "user_confirmed",
                    req.reason or "",
                    ts,
                ),
            )
            conn.commit()
        finally:
            conn.close()

        if matched:
            update_session_annotation(
                req.session_id,
                user_confirmed_activity=activity_label,
                personal_productivity_label=personal_prod,
                label_status=label_status,
                decision_status="excluded" if action == "exclude" else "user_confirmed",
                is_excluded=(True if action == "exclude" else None),
            )
            if activity_label:
                res = save_annotated_session(
                    matched,
                    activity_label=activity_label,
                    personal_productivity=personal_prod,
                    notes=req.reason or "",
                    to_golden=req.to_golden,
                    action=action,
                    label_status="user_confirmed",
                    original_predicted_activity=orig_pred_act,
                    original_prediction_confidence=orig_pred_conf,
                    original_model_version=orig_model_ver,
                )
                jsonl_status = res["status"]
    elif matched:
        update_session_annotation(
            req.session_id,
            user_confirmed_activity=None,
            personal_productivity_label=None,
            label_status="skipped",
        )

    return {
        "status": "saved",
        "history_id": hist_id,
        "feedback_id": fb_id,
        "session_id": req.session_id,
        "action": action,
        "personal_productivity": personal_prod if action != "skip" else None,
        "activity_label": activity_label,
        "original_predicted_activity": orig_pred_act,
        "original_prediction_confidence": orig_pred_conf,
        "label_status": label_status,
        "jsonl_status": jsonl_status,
        "reviewed_at": ts,
    }


@router.get("/feedback/review-queue")
def review_queue(
    limit: int = Query(default=25, ge=1, le=100),
    include_skipped: bool = Query(default=False),
):
    items = get_unreviewed_sessions(limit=limit)
    init_db()
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT DISTINCT session_id FROM user_feedback WHERE label_status = 'user_confirmed'"
        ).fetchall()
        reviewed_ids = {r["session_id"] for r in rows}
        skipped_ids: set[str] = set()
        if not include_skipped:
            s_rows = conn.execute(
                """
                SELECT session_id, action FROM annotation_history
                ORDER BY annotated_at ASC
                """
            ).fetchall()
            latest_action = {r["session_id"]: r["action"] for r in s_rows}
            skipped_ids = {sid for sid, act in latest_action.items() if act == "skip"}
    finally:
        conn.close()

    enriched = []
    for s in items:
        sid = s["session_id"]
        if sid in reviewed_ids or sid in skipped_ids:
            continue
        item = dict(s)
        pred_row = _latest_prediction_for_session(sid)
        if pred_row:
            item["predicted_activity"] = pred_row["activity_class"]
            item["prediction_confidence"] = pred_row["activity_confidence"]
            item["model_version"] = pred_row["model_version"]
            item["decision_reason"] = pred_row["decision_source"]
        elif not item.get("predicted_activity"):
            try:
                p = get_desktop_predictor().predict(item)
                item["predicted_activity"] = p.activity_class
                item["prediction_confidence"] = p.activity_confidence
                item["decision_status"] = p.decision_status
                item["decision_reason"] = p.decision_reason
                item["model_version"] = p.model_version
            except ModelUnavailableError:
                pass
        enriched.append(item)
    return {"total": len(enriched), "items": enriched}


@router.get("/feedback/history")
def feedback_history(
    session_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
):
    rows = list_annotation_history(session_id=session_id, limit=limit)
    return {"total": len(rows), "items": rows}


@router.delete("/sessions/{session_id}")
def privacy_delete_session(session_id: str, request: Request):
    require_local_access(request)
    deleted = delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "deleted", "session_id": session_id}


@router.get("/privacy/export")
def privacy_export_reviewed(request: Request):
    require_local_access(request)
    records = load_reviewed_records(confirmed_only=False, exclude_excluded=False)
    return {"total": len(records), "items": records}


@router.get("/settings/rules")
def get_rules():
    return list_all_rules()


@router.post("/settings/exclusions")
def manage_rule(req: RuleUpdateIn, request: Request):
    require_local_access(request)
    if req.target_type == "domain":
        if req.action == "delete":
            return {"status": "deleted" if delete_domain_rule(req.target_value) else "not_found"}
        return {"status": "updated", **set_domain_rule(req.target_value, req.rule_label)}

    if req.action == "delete":
        return {"status": "deleted" if delete_application_rule(req.target_value) else "not_found"}
    return {"status": "updated", **set_application_rule(req.target_value, req.rule_label)}
