"""Phase 9: Unified Productivity Intelligence API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from backend.api.feedback import get_latest_feedback_for_session
from backend.config import SCHEMA_VERSION
from backend.integration.ensemble import classify_unified
from backend.integration.youtube_client import check_youtube_health
from backend.ml.predict import get_desktop_predictor
from backend.storage.database import list_sessions

router = APIRouter(prefix="/api/v1/unified", tags=["unified ensemble"])


class UnifiedClassifyRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=100)
    app_name: str = Field(..., min_length=1, max_length=120)
    process_name: str | None = Field(default=None, max_length=120)
    window_title: str | None = Field(default="", max_length=300)
    domain: str | None = Field(default=None, max_length=200)
    page_title: str | None = Field(default=None, max_length=250)
    url_path: str | None = Field(default=None, max_length=180)
    channel: str | None = Field(default="", max_length=120)
    video_id: str | None = Field(default=None, max_length=64)
    duration_seconds: int = Field(default=60, ge=0, le=86400)
    prev_app_category: str | None = Field(default=None, max_length=60)
    hour_utc: int = Field(default=12, ge=0, le=23)
    is_idle: bool = False
    is_excluded: bool = False


@router.get("/status")
def unified_status():
    return {
        "schema_version": SCHEMA_VERSION,
        "desktop_model": get_desktop_predictor().status(),
        "youtube_specialist": check_youtube_health(),
        "routing_rule": "YouTube specialist leads ONLY foreground youtube.com/m.youtube.com (/watch, /shorts, /live); music.youtube.com stays on Desktop model.",
    }


@router.post("/classify")
def unified_classify(req: UnifiedClassifyRequest):
    user_override = get_latest_feedback_for_session(req.session_id) if req.session_id else None
    return classify_unified(req.model_dump(), user_override=user_override)


@router.get("/timeline")
def unified_timeline(limit: int = Query(default=50, ge=1, le=200)):
    total, sessions = list_sessions(limit=limit, offset=0)
    items = []
    for s in sessions:
        override = get_latest_feedback_for_session(s["session_id"])
        fused = classify_unified(s, user_override=override, youtube_classify_fn=None)
        items.append(
            {
                "session_id": s["session_id"],
                "start_time": s["start_time"],
                "end_time": s["end_time"],
                "duration_seconds": s.get("duration_seconds", s.get("active_seconds", 0)),
                "app_name": s.get("app_name"),
                "process_name": s.get("process_name"),
                "domain": s.get("domain"),
                "activity_source": s.get("activity_source"),
                "activity_class": fused["activity_class"],
                "activity_confidence": fused["activity_confidence"],
                "decision_status": fused["decision_status"],
                "personal_productivity": fused["personal_productivity"],
                "leading_model": fused["leading_model"],
                "schema_version": SCHEMA_VERSION,
            }
        )
    return {"schema_version": SCHEMA_VERSION, "total": total, "items": items}
