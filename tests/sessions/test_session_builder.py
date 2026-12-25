from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.sessions.builder import get_session_builder
from backend.storage.database import init_db


@pytest.fixture()
def session_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    db_path = data_dir / "sessions.sqlite3"
    monkeypatch.setenv("DPC_DATA_DIR", str(data_dir))
    monkeypatch.setenv("DPC_DB_PATH", str(db_path))
    monkeypatch.delenv("DPC_LOCAL_TOKEN", raising=False)
    get_session_builder().reset_memory()
    init_db(db_path)
    return TestClient(app)


def test_full_timeline_no_double_counting_and_transient_overlay_preserved(session_client):
    """
    Reproduces plan.md milestone:
    VS Code (60s, interrupted by Task Switching + Snipping Tool!)
    -> Chrome reading PyTorch docs (60s, browser enriches SAME foreground session!)
    -> Background/blurred browser tab ignored!
    -> Notion study notes (30s)
    -> Idle (excluded)
    Total active real-time = 150s EXACTLY (zero double counting).
    """
    c = session_client

    # 1. 10:00:00 VS Code starts
    c.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "d1",
            "timestamp": "2026-12-25T10:00:00Z",
            "app_name": "Visual Studio Code",
            "process_name": "Code.exe",
            "window_title": "train.py - desktop-classifier",
        },
    )
    # 10:00:10 Alt+Tab Task Switching -> MUST NOT split VS Code session
    c.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "d_alttab",
            "timestamp": "2026-12-25T10:00:10Z",
            "app_name": "File Explorer",
            "process_name": "explorer.exe",
            "window_title": "Task Switching",
        },
    )
    # 10:00:15 Snipping Tool -> MUST NOT split VS Code session
    c.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "d_snip",
            "timestamp": "2026-12-25T10:00:15Z",
            "app_name": "Snipping Tool",
            "process_name": "SnippingTool.exe",
            "window_title": "Snipping Tool Overlay",
        },
    )
    # 10:01:00 Switch to Chrome (starts browser session)
    c.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "d2",
            "timestamp": "2026-12-25T10:01:00Z",
            "app_name": "Google Chrome",
            "process_name": "chrome.exe",
            "window_title": "PyTorch Documentation",
        },
    )
    # 10:01:02 Browser extension enriches SAME Chrome session with domain/path (no double count!)
    c.post(
        "/api/v1/browser/event",
        json={
            "event_id": "b1",
            "timestamp": "2026-12-25T10:01:02Z",
            "browser": "chrome",
            "tab_id": 1,
            "domain": "pytorch.org",
            "page_title": "PyTorch Documentation",
            "url_path": "/docs/stable/index.html",
            "tab_active": True,
            "window_focused": True,
        },
    )
    # 10:01:20 Background inactive tab MUST be ignored completely
    c.post(
        "/api/v1/browser/event",
        json={
            "event_id": "b_bg",
            "timestamp": "2026-12-25T10:01:20Z",
            "browser": "chrome",
            "tab_id": 2,
            "domain": "instagram.com",
            "page_title": "Feed",
            "url_path": "/",
            "tab_active": False,
            "window_focused": True,
        },
    )
    # 10:02:00 Switch to Notion
    c.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "d3",
            "timestamp": "2026-12-25T10:02:00Z",
            "app_name": "Notion",
            "process_name": "Notion.exe",
            "window_title": "DSA Notes",
        },
    )
    # 10:02:30 Computer goes idle (closes Notion cleanly at 10:02:30!)
    c.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "d4",
            "timestamp": "2026-12-25T10:02:30Z",
            "app_name": "Notion",
            "process_name": "Notion.exe",
            "window_title": "",
            "event_type": "idle",
            "idle_seconds": 200.0,
        },
    )

    sessions = c.get("/api/v1/activity/sessions").json()["items"]
    # Ordered newest first -> reverse to chronological
    sessions.reverse()

    active_sessions = [s for s in sessions if not s["is_idle"] and not s["is_excluded"]]
    assert len(active_sessions) == 3, f"Expected 3 active sessions, got: {active_sessions}"

    # VS Code: 10:00:00 -> 10:01:00 = 60s (unbroken across Alt+Tab + Snipping Tool!)
    assert active_sessions[0]["app_name"] == "Visual Studio Code"
    assert active_sessions[0]["active_seconds"] == 60

    # Chrome enriched with pytorch.org: 10:01:00 -> 10:02:00 = 60s (no Instagram leak!)
    assert active_sessions[1]["app_name"] == "Google Chrome"
    assert active_sessions[1]["domain"] == "pytorch.org"
    assert active_sessions[1]["domain_category"] == "technical_documentation"
    assert active_sessions[1]["active_seconds"] == 60

    # Notion: 10:02:00 -> 10:02:30 = 30s
    assert active_sessions[2]["app_name"] == "Notion"
    assert active_sessions[2]["active_seconds"] == 30

    # Total real elapsed time == 150s EXACTLY
    assert sum(s["active_seconds"] for s in active_sessions) == 150
    assert sessions[-1]["is_idle"] is True
    assert sessions[-1]["active_seconds"] == 0
