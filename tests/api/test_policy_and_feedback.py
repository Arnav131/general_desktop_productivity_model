from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.policy.decision_engine import decide_productivity
from backend.sessions.builder import get_session_builder
from backend.storage.database import init_db


@pytest.fixture()
def isolated_policy_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    db_path = data_dir / "policy.sqlite3"
    monkeypatch.setenv("DPC_DATA_DIR", str(data_dir))
    monkeypatch.setenv("DPC_DB_PATH", str(db_path))
    monkeypatch.delenv("DPC_LOCAL_TOKEN", raising=False)
    get_session_builder().reset_memory()
    init_db(db_path)
    return TestClient(app), data_dir


def test_decision_engine_precedence_and_confidence_separation(isolated_policy_api):
    client, _ = isolated_policy_api

    # 1. Idle -> excluded always
    d_idle = decide_productivity(activity_class="software_development", activity_confidence=0.99, is_idle=True)
    assert d_idle.personal_productivity == "excluded"
    assert d_idle.decision_source == "idle_excluded"

    # 2. Low confidence -> needs_review
    d_low = decide_productivity(activity_class="software_development", activity_confidence=0.45)
    assert d_low.personal_productivity == "needs_review"
    assert d_low.decision_source == "low_confidence"

    # 3. Domain rule overrides default category policy
    client.post(
        "/api/v1/settings/exclusions",
        json={"target_type": "domain", "target_value": "music.youtube.com", "rule_label": "productive"},
    )
    d_dom = decide_productivity(
        activity_class="entertainment",
        activity_confidence=0.95,
        domain="music.youtube.com",
    )
    assert d_dom.personal_productivity == "productive"
    assert d_dom.decision_source == "domain_rule"

    # 4. User override beats domain rule
    d_usr = decide_productivity(
        activity_class="entertainment",
        activity_confidence=0.95,
        domain="music.youtube.com",
        user_override={"personal_productivity": "unproductive", "reason": "Lyrics distracted me"},
    )
    assert d_usr.personal_productivity == "unproductive"
    assert d_usr.decision_source == "user_override"


def test_feedback_clears_review_queue_and_overrides_live_classify(isolated_policy_api):
    client, _ = isolated_policy_api

    # Ingest a real session
    evt = client.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "fb_evt_1",
            "timestamp": "2026-12-25T12:00:00Z",
            "app_name": "Brave",
            "process_name": "brave.exe",
            "window_title": "Attention Survey Paper - arXiv",
        },
    ).json()
    sid = evt["session_id"]

    # Initially appears in review queue
    rq1 = client.get("/api/v1/feedback/review-queue").json()
    assert any(item["session_id"] == sid for item in rq1["items"])

    # Invalid activity_label -> 422
    bad = client.post(
        "/api/v1/feedback",
        json={"session_id": sid, "activity_label": "not_real", "personal_productivity": "productive"},
    )
    assert bad.status_code == 422

    # Save valid dual-label feedback
    ok = client.post(
        "/api/v1/feedback",
        json={
            "session_id": sid,
            "activity_label": "research_and_reading",
            "personal_productivity": "productive",
            "reason": "Paper for ML project",
        },
    )
    assert ok.status_code == 200
    assert ok.json()["label_status"] == "user_confirmed"

    # Cleared from review queue
    rq2 = client.get("/api/v1/feedback/review-queue").json()
    assert all(item["session_id"] != sid for item in rq2["items"])

    # Re-classify same session_id returns user_override immediately!
    cls = client.post(
        "/api/v1/activity/classify",
        json={
            "session_id": sid,
            "app_name": "Brave",
            "process_name": "brave.exe",
            "domain": "arxiv.org",
            "window_title": "Attention Survey Paper - arXiv",
        },
    ).json()
    assert cls["personal_productivity"] == "productive"
    assert cls["decision_source"] == "user_override"
