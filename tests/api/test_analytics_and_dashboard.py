from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.sessions.builder import get_session_builder
from backend.storage.database import init_db


@pytest.fixture()
def iso_dash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    db_path = data_dir / "dash.sqlite3"
    monkeypatch.setenv("DPC_DATA_DIR", str(data_dir))
    monkeypatch.setenv("DPC_DB_PATH", str(db_path))
    monkeypatch.delenv("DPC_LOCAL_TOKEN", raising=False)
    get_session_builder().reset_memory()
    init_db(db_path)
    return TestClient(app)


def test_dashboard_and_demo_serve_offline(iso_dash):
    c = iso_dash
    assert c.get("/").json()["links"]["dashboard"] == "/dashboard"
    assert c.get("/").json()["links"]["demo"] == "/demo"
    d = c.get("/dashboard")
    assert d.status_code == 200 and "https://cdn" not in d.text
    dm = c.get("/demo")
    assert dm.status_code == 200 and "https://cdn" not in dm.text
    assert c.get("/dashboard/static/dashboard.js").status_code == 200
    assert c.get("/dashboard/static/demo.js").status_code == 200


def test_daily_and_weekly_analytics_math(iso_dash):
    c = iso_dash
    c.post(
        "/api/v1/desktop/event",
        json={"event_id": "a1", "timestamp": "2026-12-25T10:00:00Z", "app_name": "Visual Studio Code", "process_name": "Code.exe", "window_title": "train.py"},
    )
    # Normal heartbeats keep session unbroken without exceeding 120s sleep-gap safety cap
    c.post(
        "/api/v1/desktop/event",
        json={"event_id": "a1b", "timestamp": "2026-12-25T10:02:00Z", "app_name": "Visual Studio Code", "process_name": "Code.exe", "window_title": "train.py"},
    )
    c.post(
        "/api/v1/desktop/event",
        json={"event_id": "a1c", "timestamp": "2026-12-25T10:04:00Z", "app_name": "Visual Studio Code", "process_name": "Code.exe", "window_title": "train.py"},
    )
    c.post(
        "/api/v1/desktop/event",
        json={"event_id": "a2", "timestamp": "2026-12-25T10:05:00Z", "app_name": "Google Chrome", "process_name": "chrome.exe", "window_title": "Watch Episode 2 - Netflix"},
    )
    c.post(
        "/api/v1/browser/event",
        json={"event_id": "ab2", "timestamp": "2026-12-25T10:05:02Z", "browser": "chrome", "tab_id": 1, "domain": "netflix.com", "page_title": "Watch Episode 2 - Netflix", "url_path": "/watch/123", "tab_active": True, "window_focused": True},
    )
    c.post(
        "/api/v1/desktop/event",
        json={"event_id": "a3", "timestamp": "2026-12-25T10:07:00Z", "app_name": "Google Chrome", "process_name": "chrome.exe", "window_title": "", "event_type": "idle", "idle_seconds": 200},
    )

    daily = c.get("/api/v1/analytics/daily?date=2026-12-25").json()
    assert daily["total_active_seconds"] == 420
    assert daily["productive_seconds"] == 300
    assert daily["unproductive_seconds"] == 120
    assert daily["desktop_seconds"] == 300
    assert daily["browser_seconds"] == 120

    weekly = c.get("/api/v1/analytics/weekly?days=7&end_date=2026-12-25").json()
    assert weekly["total_active_seconds"] == 420
    assert len(weekly["daily_trend"]) == 7
