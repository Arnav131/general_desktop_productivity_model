from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.sessions.builder import get_session_builder
from backend.storage.database import init_db


@pytest.fixture()
def isolated_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    db_path = data_dir / "test.sqlite3"
    monkeypatch.setenv("DPC_DATA_DIR", str(data_dir))
    monkeypatch.setenv("DPC_DB_PATH", str(db_path))
    monkeypatch.delenv("DPC_LOCAL_TOKEN", raising=False)
    get_session_builder().reset_memory()
    init_db(db_path)
    return TestClient(app), data_dir


def test_root_health_and_token_auth(isolated_api, monkeypatch: pytest.MonkeyPatch):
    client, _ = isolated_api
    assert client.get("/").json()["links"]["sessions"] == "/api/v1/activity/sessions"
    h = client.get("/health").json()
    assert h["status"] == "ok"
    assert h["total_events"] == 0

    monkeypatch.setenv("DPC_LOCAL_TOKEN", "local-secret")
    evt = {
        "event_id": "e_auth",
        "source": "desktop",
        "timestamp": "2026-12-25T10:00:00+05:30",
        "app_name": "Visual Studio Code",
        "process_name": "Code.exe",
        "window_title": "train.py",
        "event_type": "foreground_active",
    }
    assert client.post("/api/v1/desktop/event", json=evt).status_code == 403
    ok = client.post("/api/v1/desktop/event", json=evt, headers={"X-Local-Token": "local-secret"})
    assert ok.status_code == 200
    assert ok.json()["normalized_timestamp"] == "2026-12-25T04:30:00Z"


def test_duplicate_event_and_privacy_redaction(isolated_api):
    client, data_dir = isolated_api

    desktop_evt = {
        "event_id": "dup_1",
        "source": "desktop",
        "timestamp": "2026-12-25T10:00:00Z",
        "app_name": "Visual Studio Code",
        "process_name": "Code.exe",
        "window_title": r"C:\Users\arnav\secret\main.py sk-abcdef1234567890",
        "event_type": "foreground_active",
    }
    r1 = client.post("/api/v1/desktop/event", json=desktop_evt).json()
    r2 = client.post("/api/v1/desktop/event", json=desktop_evt).json()
    assert r1["status"] == "recorded"
    assert r2["status"] == "duplicate_ignored"

    # Server-side sanitization stripped username & API key
    hist = client.get("/api/v1/activity/history").json()
    assert hist["total"] == 1
    assert "arnav" not in hist["items"][0]["window_title"].lower()
    assert "sk-abcdef" not in hist["items"][0]["window_title"]

    # Excluded domain strips title & path
    b_ex = client.post(
        "/api/v1/browser/event",
        json={
            "event_id": "b_mail",
            "source": "browser",
            "timestamp": "2026-12-25T10:01:00Z",
            "domain": "mail.google.com",
            "page_title": "Bank OTP",
            "url_path": "/mail/u/0/",
        },
    ).json()
    assert b_ex["status"] == "recorded"
    raw_text = (data_dir / "raw" / "raw_events.jsonl").read_text(encoding="utf-8")
    assert "Bank OTP" not in raw_text


def test_invalid_timestamp_and_payload_return_422(isolated_api):
    client, _ = isolated_api
    bad_ts = client.post(
        "/api/v1/desktop/event",
        json={"event_id": "x1", "source": "desktop", "timestamp": "not-a-timestamp"},
    )
    assert bad_ts.status_code == 422
    bad_type = client.post(
        "/api/v1/desktop/event",
        json={"event_id": "x2", "source": "desktop", "timestamp": "2026-12-25T10:00:00Z", "event_type": "bogus"},
    )
    assert bad_type.status_code == 422
