"""
v2 Privacy & Real-World Smoke-Test Hardening Regression Tests.

Covers every real-world bug caught in the 31-minute Windows live smoke test:
1. Private/Incognito/InPrivate/Firewall-Auth OS window titles redacted cleanly.
2. Query strings & fragments stripped from raw URLs inside OS window titles.
3. Captive-portal IPs (172.16.2.1) & detectportal.* hosts excluded server-side.
4. Windows Search (Searchhost.exe) does not split an active coding session.
5. Browser-before-desktop 3s race upgrades standalone browser session in place.
6. Blank Brave repaint title ("") does not split an active Brave session.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.sessions.builder import get_session_builder
from backend.storage.database import init_db
from collectors.windows.collector import DesktopActivityCollector
from collectors.windows.sanitizer import is_private_browsing_title, sanitize_window_title


@pytest.fixture()
def v2_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    db_path = data_dir / "v2.sqlite3"
    monkeypatch.setenv("DPC_DATA_DIR", str(data_dir))
    monkeypatch.setenv("DPC_DB_PATH", str(db_path))
    monkeypatch.delenv("DPC_LOCAL_TOKEN", raising=False)
    get_session_builder().reset_memory()
    init_db(db_path)
    return TestClient(app), data_dir


def test_private_browsing_detection_and_url_query_stripping():
    assert is_private_browsing_title("New Private Tab - Brave") is True
    assert is_private_browsing_title("Example - [InPrivate] - Microsoft Edge") is True
    assert is_private_browsing_title("Page - Google Chrome Incognito") is True
    assert is_private_browsing_title("Firewall Authentication Keepalive Window - Brave") is True
    assert is_private_browsing_title("PyTorch Documentation - Brave") is False

    cleaned = sanitize_window_title("youtube.com/results?search_query=secret_term&themeRefresh=1 - Brave")
    assert "search_query" not in cleaned
    assert "secret_term" not in cleaned
    assert "youtube.com/results" in cleaned

    cleaned_frag = sanitize_window_title("https://example.com/docs/page#private-section")
    assert "#private-section" not in cleaned_frag
    assert "example.com/docs/page" in cleaned_frag


def test_windows_collector_redacts_private_tab_completely(tmp_path: Path):
    out_file = tmp_path / "desk.jsonl"
    collector = DesktopActivityCollector(
        output_path=out_file,
        snapshot_fn=lambda: {
            "hwnd": 1,
            "pid": 100,
            "process_name": "brave.exe",
            "app_name": "Brave",
            "window_title": "New Private Tab - Brave",
            "is_minimized": False,
        },
        idle_fn=lambda: 0.0,
        now_iso_fn=lambda: "2026-12-25T18:00:00Z",
        monotonic_fn=lambda: 0.0,
    )
    evt = collector.collect_once()
    assert evt["event_type"] == "excluded_app"
    assert evt["process_name"] is None
    assert evt["window_title"] == ""
    assert "private" not in evt["window_title"].lower()


def test_server_defense_in_depth_redacts_private_title_and_portal_ips(v2_client):
    client, _ = v2_client
    # Private tab sent directly to API must STILL be redacted
    r_priv = client.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "v2_p1",
            "timestamp": "2026-12-25T18:00:00Z",
            "app_name": "Brave",
            "process_name": "brave.exe",
            "window_title": "New Private Tab - Brave",
        },
    )
    assert r_priv.status_code == 200
    evts = client.get("/api/v1/activity/history").json()["items"]
    priv_evt = next(e for e in evts if e["event_id"] == "v2_p1")
    assert priv_evt["event_type"] == "excluded_app"
    assert priv_evt["window_title"] == ""

    # Captive-portal RFC-1918 IP & detectportal host must be excluded
    for eid, dom in [("v2_ip", "172.16.2.1"), ("v2_dp", "detectportal.brave-http-only.com")]:
        client.post(
            "/api/v1/browser/event",
            json={
                "event_id": eid,
                "timestamp": "2026-12-25T18:00:05Z",
                "browser": "brave",
                "domain": dom,
                "page_title": "Portal Login",
                "url_path": "/login",
                "tab_active": True,
                "window_focused": True,
            },
        )
    evts2 = client.get("/api/v1/activity/history").json()["items"]
    for eid in ("v2_ip", "v2_dp"):
        row = next(e for e in evts2 if e["event_id"] == eid)
        assert row["event_type"] == "excluded_domain"
        assert row["domain"] is None


def test_search_overlay_race_upgrade_and_blank_brave_repaint(v2_client):
    client, _ = v2_client
    # 1. Start VS Code
    client.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "v2_code1",
            "timestamp": "2026-12-25T18:10:00Z",
            "app_name": "Visual Studio Code",
            "process_name": "Code.exe",
            "window_title": "app.py - project",
        },
    )
    # 2. Windows Search overlay (Searchhost.exe) MUST NOT split VS Code session
    client.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "v2_search",
            "timestamp": "2026-12-25T18:10:20Z",
            "app_name": "Searchhost",
            "process_name": "Searchhost.exe",
            "window_title": "Search",
        },
    )
    # 3. Browser window_focus arrives 3s BEFORE desktop collector's poll!
    client.post(
        "/api/v1/browser/event",
        json={
            "event_id": "v2_br_early",
            "timestamp": "2026-12-25T18:10:30Z",
            "browser": "brave",
            "tab_id": 1,
            "domain": "leetcode.com",
            "page_title": "Bulb Switcher II - LeetCode",
            "url_path": "/problems/bulb-switcher-ii/",
            "tab_active": True,
            "window_focused": True,
        },
    )
    # 4. Desktop Brave event arrives 3s later -> MUST upgrade session in place (no duplicate!)
    client.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "v2_dk_late",
            "timestamp": "2026-12-25T18:10:33Z",
            "app_name": "Brave",
            "process_name": "brave.exe",
            "window_title": "Bulb Switcher II - LeetCode - Brave",
        },
    )
    # 5. Momentary blank title repaint on Brave MUST NOT split session!
    client.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "v2_dk_blank",
            "timestamp": "2026-12-25T18:10:40Z",
            "app_name": "Brave",
            "process_name": "brave.exe",
            "window_title": "",
        },
    )

    sessions = client.get("/api/v1/activity/sessions").json()["items"]
    sessions.reverse()
    assert len(sessions) == 2, f"Expected 2 merged sessions (VS Code + Brave), got: {sessions}"
    assert sessions[0]["process_name"] == "Code.exe"
    assert sessions[0]["active_seconds"] == 30
    assert sessions[1]["process_name"] == "brave.exe"
    assert sessions[1]["activity_source"] == "desktop+browser"
    assert sessions[1]["domain"] == "leetcode.com"
    assert sessions[1]["active_seconds"] == 10
