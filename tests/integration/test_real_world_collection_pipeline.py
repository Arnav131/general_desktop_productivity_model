"""
End-to-end validation for the real-world dual-collector pipeline,
session data quality, human annotation workflow, privacy controls,
restart durability, and versioned dataset export (`real_world_v1`).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.ml.dataset_builder import build_real_world_dataset
from backend.sessions.builder import get_session_builder
from backend.storage.database import get_session_by_id, init_db
from collectors.windows.collector import DesktopActivityCollector


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    db_path = data_dir / "collection.sqlite3"
    monkeypatch.setenv("DPC_DATA_DIR", str(data_dir))
    monkeypatch.setenv("DPC_DB_PATH", str(db_path))
    monkeypatch.delenv("DPC_LOCAL_TOKEN", raising=False)
    get_session_builder().reset_memory()
    init_db(db_path)
    return TestClient(app), data_dir, tmp_path


def test_windows_collector_http_sender_and_offline_recovery(isolated_env):
    client, data_dir, _ = isolated_env
    online = {"flag": False}

    def fake_post(url: str, event: dict, token: str | None) -> bool:
        if not online["flag"]:
            return False
        path = url.split("8001", 1)[-1]
        r = client.post(path, json=event)
        return r.status_code == 200

    snap_state = {
        "hwnd": 1,
        "pid": 100,
        "process_name": "Code.exe",
        "app_name": "Visual Studio Code",
        "window_title": r"C:\Users\arnav\secret\train.py - sk-1234567890abcdef",
        "is_minimized": False,
    }
    ts_state = {"ts": "2026-12-25T11:00:00Z", "mono": 0.0}

    collector = DesktopActivityCollector(
        output_path=data_dir / "raw" / "desktop_events.jsonl",
        api_url="http://127.0.0.1:8001",
        post_fn=fake_post,
        snapshot_fn=lambda: snap_state,
        idle_fn=lambda: 0.0,
        now_iso_fn=lambda: ts_state["ts"],
        monotonic_fn=lambda: ts_state["mono"],
    )

    # First event while backend is offline -> queued safely
    collector.collect_once()
    assert collector.queued_count == 1

    # Second event after backend comes online -> drains queue in FIFO order
    online["flag"] = True
    ts_state["ts"] = "2026-12-25T11:00:30Z"
    ts_state["mono"] = 30.0
    collector.collect_once(force_emit=True)
    assert collector.queued_count == 0

    sessions = client.get("/api/v1/activity/sessions").json()["items"]
    assert len(sessions) == 1
    sess = sessions[0]
    assert "arnav" not in sess["window_title"].lower()
    assert "sk-1234567890abcdef" not in sess["window_title"]
    assert sess["duration_seconds"] == sess["active_seconds"] == 30
    assert sess["activity_source"] == "desktop"


def test_full_dual_collector_annotation_restart_and_dataset_versioning(isolated_env):
    client, data_dir, tmp_path = isolated_env

    # 1. Desktop VS Code event (60s)
    r1 = client.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "rw_d1",
            "timestamp": "2026-12-25T12:00:00Z",
            "app_name": "Visual Studio Code",
            "process_name": "Code.exe",
            "window_title": "pipeline.py - ml-app - Visual Studio Code",
        },
    ).json()
    sid_code = r1["session_id"]

    # Duplicate event_id ignored cleanly
    dup = client.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "rw_d1",
            "timestamp": "2026-12-25T12:00:00Z",
            "app_name": "Visual Studio Code",
            "process_name": "Code.exe",
            "window_title": "pipeline.py - ml-app - Visual Studio Code",
        },
    ).json()
    assert dup["status"] == "duplicate_ignored"

    # 2. Switch to Brave + active browser event (no double counting, enriched!)
    r2 = client.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "rw_d2",
            "timestamp": "2026-12-25T12:01:00Z",
            "app_name": "Brave",
            "process_name": "brave.exe",
            "window_title": "PyTorch Docs - Brave",
        },
    ).json()
    sid_brave = r2["session_id"]
    client.post(
        "/api/v1/browser/event",
        json={
            "event_id": "rw_b1",
            "timestamp": "2026-12-25T12:01:03Z",
            "browser": "brave",
            "tab_id": 7,
            "domain": "pytorch.org",
            "page_title": "PyTorch Autograd - user@example.com",
            "url_path": "/docs/stable/autograd.html",
            "tab_active": True,
            "window_focused": True,
        },
    )

    # Delayed stale event from offline queue MUST NOT corrupt Brave session!
    client.post(
        "/api/v1/browser/event",
        json={
            "event_id": "rw_stale",
            "timestamp": "2026-12-25T11:55:00Z",
            "browser": "brave",
            "tab_id": 3,
            "domain": "example.com",
            "page_title": "Old tab",
            "url_path": "/",
            "tab_active": True,
            "window_focused": True,
        },
    )

    # 3. Classify both sessions so predictions are preserved on sessions
    client.post(
        "/api/v1/activity/classify",
        json={
            "session_id": sid_code,
            "app_name": "Visual Studio Code",
            "process_name": "Code.exe",
            "window_title": "pipeline.py - ml-app - Visual Studio Code",
        },
    )
    client.post(
        "/api/v1/activity/classify",
        json={
            "session_id": sid_brave,
            "app_name": "Brave",
            "process_name": "brave.exe",
            "domain": "pytorch.org",
            "window_title": "PyTorch Autograd",
            "url_path": "/docs/stable/autograd.html",
        },
    )

    # 4. Pause clears browser context cleanly
    client.post(
        "/api/v1/desktop/event",
        json={
            "event_id": "rw_pause",
            "timestamp": "2026-12-25T12:02:00Z",
            "app_name": None,
            "process_name": None,
            "event_type": "monitoring_paused",
        },
    )
    # Standalone Brave browser event after pause -> process_name MUST be brave.exe (not chrome.exe!)
    r_solo = client.post(
        "/api/v1/browser/event",
        json={
            "event_id": "rw_b_solo",
            "timestamp": "2026-12-25T12:03:00Z",
            "browser": "brave",
            "tab_id": 9,
            "domain": "github.com",
            "page_title": "Private Repo",
            "url_path": "/org/repo",
            "tab_active": True,
            "window_focused": True,
        },
    ).json()
    sid_solo = r_solo["session_id"]
    solo_sess = get_session_by_id(sid_solo)
    assert solo_sess["process_name"] == "brave.exe"
    assert solo_sess["activity_source"] == "browser"

    # 5. Review queue includes prediction metadata!
    rq = client.get("/api/v1/feedback/review-queue").json()["items"]
    rq_map = {x["session_id"]: x for x in rq}
    assert sid_code in rq_map
    assert rq_map[sid_code]["predicted_activity"] == "software_development"
    assert rq_map[sid_code]["prediction_confidence"] is not None
    assert rq_map[sid_code]["model_version"] == "desktop_general_v1"

    # Sanitized email in Brave session
    brave_sess = get_session_by_id(sid_brave)
    assert "user@example.com" not in (brave_sess["page_title"] or "")
    assert brave_sess["activity_source"] == "desktop+browser"

    # 6. Human annotation actions: confirm, correct (preserves original pred!), exclude
    c_resp = client.post(
        "/api/v1/feedback",
        json={
            "session_id": sid_code,
            "activity_label": "software_development",
            "personal_productivity": "productive",
            "action": "confirm",
            "reason": "Working on ML pipeline",
        },
    ).json()
    assert c_resp["action"] == "confirm"
    assert c_resp["label_status"] == "user_confirmed"

    corr_resp = client.post(
        "/api/v1/feedback",
        json={
            "session_id": sid_brave,
            "activity_label": "research_and_reading",
            "personal_productivity": "productive",
            "action": "correct",
            "reason": "Reading API theory",
        },
    ).json()
    assert corr_resp["action"] == "correct"
    assert corr_resp["original_predicted_activity"] == "technical_learning"

    ex_resp = client.post(
        "/api/v1/feedback",
        json={
            "session_id": sid_solo,
            "activity_label": "software_development",
            "personal_productivity": "excluded",
            "action": "exclude",
            "reason": "Private client repo",
        },
    ).json()
    assert ex_resp["action"] == "exclude"
    assert ex_resp["label_status"] == "excluded"

    # 7. Simulate backend restart -> memory wiped, SQLite durable!
    get_session_builder().reset_memory()
    hist = client.get(f"/api/v1/feedback/history?session_id={sid_brave}").json()["items"]
    assert len(hist) == 1
    assert hist[0]["original_predicted_activity"] == "technical_learning"
    assert hist[0]["user_activity_label"] == "research_and_reading"
    assert hist[0]["action"] == "correct"

    # Original prediction on session row MUST still be intact!
    brave_after = get_session_by_id(sid_brave)
    assert brave_after["predicted_activity"] == "technical_learning"
    assert brave_after["user_confirmed_activity"] == "research_and_reading"
    assert brave_after["personal_productivity_label"] == "productive"

    # 8. Build versioned dataset real_world_v1 (excluded row MUST stay out!)
    golden_file = tmp_path / "golden_test.jsonl"
    golden_file.write_text("", encoding="utf-8")
    manifest = build_real_world_dataset(
        "real_world_v1",
        output_root=data_dir / "datasets",
        reviewed_jsonl=data_dir / "reviewed" / "reviewed_activities.jsonl",
        golden_jsonl=golden_file,
        min_split_sessions=50,
    )
    assert manifest["counts"]["confirmed_training_rows"] == 2
    assert manifest["counts"]["excluded_rows"] == 1
    assert manifest["counts"]["golden_contamination_blocked"] == 0
    assert "confirmed.parquet" in manifest["file_sha256"]

    # Refuse silent overwrite of existing dataset version!
    with pytest.raises(FileExistsError):
        build_real_world_dataset(
            "real_world_v1",
            output_root=data_dir / "datasets",
            reviewed_jsonl=data_dir / "reviewed" / "reviewed_activities.jsonl",
            golden_jsonl=golden_file,
        )

    # 9. Privacy delete endpoint removes derived session cleanly
    del_resp = client.delete(f"/api/v1/sessions/{sid_solo}")
    assert del_resp.status_code == 200
    assert get_session_by_id(sid_solo) is None
