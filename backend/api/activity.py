from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.api.feedback import get_latest_feedback_for_session
from backend.config import load_taxonomy_config
from backend.ingestion.normalizer import lookup_app_category, lookup_domain_category
from backend.ml.predict import ModelUnavailableError, get_desktop_predictor
from backend.ml.registry import get_personal_predictor
from backend.policy.decision_engine import decide_activity_status, decide_productivity
from backend.storage.database import (
    get_connection,
    get_latest_session,
    init_db,
    list_events,
    list_sessions,
    update_session_prediction,
)

router = APIRouter(prefix="/api/v1/activity", tags=["activity"])


class ClassifyActivityRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=100)
    app_name: str = Field(..., min_length=1, max_length=120)
    process_name: str | None = Field(default=None, max_length=120)
    window_title: str | None = Field(default="", max_length=300)
    domain: str | None = Field(default=None, max_length=200)
    page_title: str | None = Field(default=None, max_length=250)
    url_path: str | None = Field(default=None, max_length=180)
    duration_seconds: int = Field(default=60, ge=0, le=86400)
    prev_app_category: str | None = Field(default=None, max_length=60)
    hour_utc: int = Field(default=12, ge=0, le=23)


@router.get("/current")
def get_current_activity():
    latest = get_latest_session()
    return {"active": latest is not None and not latest["is_idle"], "session": latest}


@router.get("/history")
def get_activity_history(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    total, items = list_events(limit=limit, offset=offset)
    return {"total": total, "limit": limit, "offset": offset, "items": items}


@router.get("/sessions")
def get_activity_sessions(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    total, items = list_sessions(limit=limit, offset=offset)
    return {"total": total, "limit": limit, "offset": offset, "items": items}


@router.post("/classify")
def classify_activity(req: ClassifyActivityRequest):
    record = {
        "app_name": req.app_name,
        "process_name": req.process_name,
        "app_category": lookup_app_category(req.process_name),
        "window_title": req.window_title or "",
        "domain": req.domain,
        "domain_category": lookup_domain_category(req.domain),
        "page_title": req.page_title or req.window_title or "",
        "url_path": req.url_path or "",
        "duration_seconds": req.duration_seconds,
        "prev_app_category": req.prev_app_category,
        "hour_utc": req.hour_utc,
    }
    try:
        pred = get_desktop_predictor().predict(record)
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    cfg = load_taxonomy_config()
    priv = cfg.get("privacy_defaults", {})
    threshold = float(cfg.get("policy_defaults", {}).get("confidence_threshold", 0.60))
    user_override = get_latest_feedback_for_session(req.session_id) if req.session_id else None

    act_decision = decide_activity_status(
        predicted_activity=pred.activity_class,
        probabilities=pred.raw_probabilities,
        confidence_threshold=threshold,
        user_override=user_override,
        is_idle=(pred.activity_class == "system_and_idle"),
        process_name=req.process_name,
        domain=req.domain,
        excluded_apps=priv.get("excluded_apps"),
        excluded_domains=priv.get("excluded_domains"),
    )
    decision = decide_productivity(
        activity_class=pred.activity_class,
        activity_confidence=pred.activity_confidence,
        process_name=req.process_name,
        domain=req.domain,
        is_idle=(pred.activity_class == "system_and_idle"),
        is_excluded=(act_decision.decision_reason == "privacy_excluded"),
        user_override=user_override,
        personal_model_fn=lambda: get_personal_predictor().predict(record),
        probabilities=pred.raw_probabilities,
        confidence_threshold=threshold,
        excluded_apps=priv.get("excluded_apps"),
        excluded_domains=priv.get("excluded_domains"),
    )

    if req.session_id:
        init_db()
        conn = get_connection()
        try:
            conn.execute(
                """
                INSERT INTO predictions (
                    prediction_id, session_id, activity_class, activity_confidence,
                    personal_productivity, decision_source, model_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"pred_{uuid.uuid4().hex[:12]}",
                    req.session_id,
                    pred.activity_class,
                    pred.activity_confidence,
                    decision.personal_productivity,
                    decision.decision_source,
                    pred.model_version,
                    datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                ),
            )
            conn.commit()
        finally:
            conn.close()
        # Store derived prediction metadata on activity_sessions (raw events & user labels untouched)
        update_session_prediction(
            req.session_id,
            predicted_activity=pred.activity_class,
            prediction_confidence=pred.activity_confidence,
            decision_status=act_decision.decision_status,
            model_version=pred.model_version,
        )

    return {
        "session_id": req.session_id,
        "activity_class_id": pred.activity_class_id,
        "activity_class": pred.activity_class,
        "final_activity": act_decision.final_activity,
        "decision_status": act_decision.decision_status,
        "activity_decision_reason": act_decision.decision_reason,
        "requires_review": act_decision.requires_review,
        "activity_confidence": pred.activity_confidence,
        "class_probabilities": pred.class_probabilities,
        "personal_productivity": decision.personal_productivity,
        "decision_source": decision.decision_source,
        "decision_reason": decision.reason,
        "needs_review": decision.personal_productivity == "needs_review",
        "model_version": pred.model_version,
        "personal_model_version": decision.personal_model_version,
    }
