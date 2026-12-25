"""
Phase 9: Unified Productivity Intelligence (Desktop + YouTube Ensemble) Tests.
Runs 100% offline with injectable mock YouTube specialist responses.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.integration.ensemble import classify_unified, merge_unified_timeline
from backend.integration.youtube_client import is_youtube_video_session
from backend.main import app
from backend.sessions.builder import get_session_builder
from backend.storage.database import init_db


@pytest.fixture()
def unified_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    db_path = data_dir / "unified.sqlite3"
    monkeypatch.setenv("DPC_DATA_DIR", str(data_dir))
    monkeypatch.setenv("DPC_DB_PATH", str(db_path))
    monkeypatch.delenv("DPC_LOCAL_TOKEN", raising=False)
    get_session_builder().reset_memory()
    init_db(db_path)
    return TestClient(app)


def test_youtube_routing_strictly_excludes_music_and_search():
    assert is_youtube_video_session("youtube.com", "/watch") is True
    assert is_youtube_video_session("www.youtube.com", "/watch/abc") is True
    assert is_youtube_video_session("m.youtube.com", "/shorts/xyz") is True
    assert is_youtube_video_session("youtube.com", "/live/stream1") is True
    # MUST stay on Desktop classifier!
    assert is_youtube_video_session("music.youtube.com", "/watch") is False
    assert is_youtube_video_session("music.youtube.com", "/@Realalkayagnik") is False
    assert is_youtube_video_session("studio.youtube.com", "/video/123") is False
    assert is_youtube_video_session("youtube.com", "/results") is False
    assert is_youtube_video_session("youtube.com", "/") is False
    assert is_youtube_video_session("pytorch.org", "/watch") is False


def test_unified_routes_tech_and_entertainment_youtube_videos():
    def fake_yt(**kwargs):
        if "Graph" in kwargs["title"] or "C++" in kwargs["title"]:
            return {
                "content_class": "tech",
                "confidence": 0.94,
                "personal_productivity": "productive",
                "decision_source": "policy_default",
                "model_version": "general_v1",
            }
        return {
            "content_class": "ent",
            "confidence": 0.91,
            "personal_productivity": "unproductive",
            "decision_source": "policy_default",
            "model_version": "general_v1",
        }

    tech_res = classify_unified(
        {
            "app_name": "Brave",
            "process_name": "brave.exe",
            "domain": "youtube.com",
            "url_path": "/watch",
            "page_title": "G-13. Distance of nearest cell having 1 | 0/1 Matrix | C++",
            "duration_seconds": 600,
        },
        youtube_classify_fn=fake_yt,
    )
    assert tech_res["schema_version"] == "1.0"
    assert tech_res["leading_model"] == "youtube_specialist"
    assert tech_res["activity_class"] == "technical_learning"
    assert tech_res["personal_productivity"] == "productive"
    assert tech_res["decision_status"] == "automatic"
    assert tech_res["fallback_used"] is False

    ent_res = classify_unified(
        {
            "app_name": "Brave",
            "process_name": "brave.exe",
            "domain": "youtube.com",
            "url_path": "/watch",
            "page_title": "Funny Prank Compilation",
            "duration_seconds": 300,
        },
        youtube_classify_fn=fake_yt,
    )
    assert ent_res["leading_model"] == "youtube_specialist"
    assert ent_res["activity_class"] == "entertainment"
    assert ent_res["personal_productivity"] == "unproductive"


def test_music_youtube_stays_on_desktop_and_never_calls_youtube_model():
    called = {"count": 0}

    def must_not_call(**kwargs):
        called["count"] += 1
        return {"content_class": "ent", "confidence": 0.99, "personal_productivity": "unproductive"}

    res = classify_unified(
        {
            "app_name": "Brave",
            "process_name": "brave.exe",
            "domain": "music.youtube.com",
            "url_path": "/watch",
            "page_title": "Yeh Dua Hai Meri | YouTube Music",
            "duration_seconds": 180,
        },
        youtube_classify_fn=must_not_call,
    )
    assert called["count"] == 0
    assert res["youtube_route_eligible"] is False
    assert res["leading_model"] == "desktop_general"
    assert res["youtube_prediction"] is None


def test_youtube_outage_falls_back_gracefully_to_desktop():
    res = classify_unified(
        {
            "app_name": "Brave",
            "process_name": "brave.exe",
            "domain": "youtube.com",
            "url_path": "/watch",
            "page_title": "PyTorch Transformers Tutorial",
            "duration_seconds": 240,
        },
        youtube_classify_fn=lambda **kwargs: None,
    )
    assert res["youtube_route_eligible"] is True
    assert res["fallback_used"] is True
    assert res["leading_model"] == "desktop_general"
    assert res["desktop_prediction"] is not None


def test_exclusions_user_override_and_low_conf_review():
    # Idle excluded always
    ex = classify_unified(
        {
            "app_name": "Brave",
            "process_name": "brave.exe",
            "domain": "youtube.com",
            "url_path": "/watch",
            "is_idle": True,
            "duration_seconds": 60,
        },
        youtube_classify_fn=lambda **kwargs: {"content_class": "tech", "confidence": 0.99},
    )
    assert ex["decision_status"] == "excluded"
    assert ex["personal_productivity"] == "excluded"

    # User override wins over YouTube specialist
    ovr = classify_unified(
        {
            "app_name": "Brave",
            "process_name": "brave.exe",
            "domain": "youtube.com",
            "url_path": "/watch",
            "page_title": "Coding Tutorial",
            "duration_seconds": 120,
        },
        user_override={
            "activity_label": "academic_study",
            "personal_productivity": "productive",
            "reason": "Exam revision",
        },
        youtube_classify_fn=lambda **kwargs: {
            "content_class": "ent",
            "confidence": 0.95,
            "personal_productivity": "unproductive",
        },
    )
    assert ovr["decision_status"] == "user_confirmed"
    assert ovr["activity_class"] == "academic_study"
    assert ovr["personal_productivity"] == "productive"

    # Low-confidence specialist routes to needs_review when both uncertain
    low = classify_unified(
        {
            "app_name": "Brave",
            "process_name": "brave.exe",
            "domain": "youtube.com",
            "url_path": "/watch",
            "page_title": "Mystery Clip",
            "duration_seconds": 60,
        },
        youtube_classify_fn=lambda **kwargs: {
            "content_class": "ent",
            "confidence": 0.42,
            "personal_productivity": "needs_review",
        },
    )
    assert low["requires_review"] is True
    assert low["decision_status"] == "needs_review"


def test_merge_unified_timeline_prevents_double_counting():
    desktop_sessions = [
        {
            "session_id": "s_yt",
            "start_time": "2026-12-25T10:00:00Z",
            "end_time": "2026-12-25T10:02:00Z",
            "active_seconds": 120,
            "domain": "youtube.com",
            "url_path": "/watch",
            "is_idle": False,
            "is_excluded": False,
        },
        {
            "session_id": "s_music",
            "start_time": "2026-12-25T10:02:00Z",
            "end_time": "2026-12-25T10:04:00Z",
            "active_seconds": 120,
            "domain": "music.youtube.com",
            "url_path": "/watch",
            "is_idle": False,
            "is_excluded": False,
        },
    ]
    yt_events = [
        {"video_id": "vid1", "timestamp": "2026-12-25T10:01:00Z", "duration_seconds": 120},
        {"video_id": "mus1", "timestamp": "2026-12-25T10:03:00Z", "duration_seconds": 120},
    ]
    merged = merge_unified_timeline(desktop_sessions, yt_events)
    assert len(merged) == 2
    assert len(merged[0]["linked_youtube_events"]) == 1
    assert len(merged[1]["linked_youtube_events"]) == 0  # music.youtube.com NEVER linked!
    # Total elapsed real time == 240s EXACTLY (NOT 480s!)
    assert sum(s["duration_seconds"] for s in merged) == 240


def test_unified_api_endpoints(unified_client):
    c = unified_client
    st = c.get("/api/v1/unified/status")
    assert st.status_code == 200
    assert st.json()["schema_version"] == "1.0"
    assert st.json()["desktop_model"]["loaded"] is True

    c.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "u_d1",
            "timestamp": "2026-12-25T11:00:00Z",
            "app_name": "Visual Studio Code",
            "process_name": "Code.exe",
            "window_title": "train.py - desktop-classifier",
        },
    )
    tl = c.get("/api/v1/unified/timeline").json()
    assert tl["schema_version"] == "1.0"
    assert tl["total"] == 1
    assert tl["items"][0]["leading_model"] == "desktop_general"

    cls = c.post(
        "/api/v1/unified/classify",
        json={
            "app_name": "Visual Studio Code",
            "process_name": "Code.exe",
            "window_title": "train.py - desktop-classifier",
        },
    ).json()
    assert cls["schema_version"] == "1.0"
    assert cls["activity_class"] == "software_development"
    assert cls["personal_productivity"] == "productive"
