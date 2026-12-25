import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from backend.main import app
from backend.ml.registry import get_personal_predictor, retrain_personal_model
from backend.sessions.builder import get_session_builder
from backend.storage.database import init_db


@pytest.fixture()
def isolated_reg_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    db_path = data_dir / "reg.sqlite3"
    personal_dir = tmp_path / "personal_models"
    monkeypatch.setenv("DPC_DATA_DIR", str(data_dir))
    monkeypatch.setenv("DPC_DB_PATH", str(db_path))
    monkeypatch.setenv("DPC_PERSONAL_MODELS_DIR", str(personal_dir))
    monkeypatch.delenv("DPC_LOCAL_TOKEN", raising=False)
    get_session_builder().reset_memory()
    get_personal_predictor().invalidate()
    init_db(db_path)
    yield TestClient(app), data_dir, personal_dir
    get_personal_predictor().invalidate()


def _write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_personal_retrain_gate_promote_reject_and_rollback(isolated_reg_env, tmp_path: Path):
    client, _, personal_dir = isolated_reg_env

    # 1. Empty reviewed set -> safely skipped
    skip = client.post("/api/v1/training/retrain", json={"force": False}).json()
    assert skip["status"] == "skipped_insufficient_feedback"
    assert not (personal_dir / "active.json").exists()

    # Build synthetic reviewed & golden JSONL in tmp_path
    rev_file = tmp_path / "reviewed.jsonl"
    gold_file = tmp_path / "golden.jsonl"

    reviewed = []
    for i in range(12):
        reviewed.append(
            {
                "sample_id": f"p_{i}",
                "session_id": f"sp_{i}",
                "app_name": "Visual Studio Code",
                "process_name": "Code.exe",
                "app_category": "development_environment",
                "window_title": f"ml_pipeline_{i}.py",
                "duration_seconds": 300,
                "hour_utc": 10,
                "activity_label": "software_development",
                "personal_productivity": "productive",
                "label_status": "user_confirmed",
            }
        )
        reviewed.append(
            {
                "sample_id": f"u_{i}",
                "session_id": f"su_{i}",
                "app_name": "Google Chrome",
                "process_name": "chrome.exe",
                "app_category": "web_browser",
                "domain": "instagram.com",
                "domain_category": "social_platform",
                "window_title": f"Reels feed {i}",
                "duration_seconds": 180,
                "hour_utc": 20,
                "activity_label": "social_media",
                "personal_productivity": "unproductive",
                "label_status": "user_confirmed",
            }
        )
    # Include needs_review & excluded -> MUST be ignored by binary trainer!
    reviewed.append(
        {
            "sample_id": "nr_1",
            "session_id": "snr_1",
            "app_name": "Idle",
            "activity_label": "system_and_idle",
            "personal_productivity": "excluded",
            "label_status": "user_confirmed",
        }
    )
    golden = [
        {
            "sample_id": "gp_1",
            "session_id": "sgp_1",
            "app_name": "Cursor",
            "process_name": "Cursor.exe",
            "app_category": "ai_development_environment",
            "window_title": "train_model.py",
            "activity_label": "software_development",
            "personal_productivity": "productive",
            "label_status": "user_confirmed",
        },
        {
            "sample_id": "gp_2",
            "session_id": "sgp_2",
            "app_name": "Brave",
            "process_name": "brave.exe",
            "app_category": "web_browser",
            "domain": "pytorch.org",
            "domain_category": "technical_documentation",
            "window_title": "PyTorch Docs",
            "activity_label": "technical_learning",
            "personal_productivity": "productive",
            "label_status": "user_confirmed",
        },
        {
            "sample_id": "gu_1",
            "session_id": "sgu_1",
            "app_name": "Brave",
            "process_name": "brave.exe",
            "app_category": "web_browser",
            "domain": "x.com",
            "domain_category": "social_platform",
            "window_title": "Home / X",
            "activity_label": "social_media",
            "personal_productivity": "unproductive",
            "label_status": "user_confirmed",
        },
        {
            "sample_id": "gu_2",
            "session_id": "sgu_2",
            "app_name": "Google Chrome",
            "process_name": "chrome.exe",
            "app_category": "web_browser",
            "domain": "netflix.com",
            "domain_category": "streaming_platform",
            "window_title": "Watch Episode 3 - Netflix",
            "activity_label": "entertainment",
            "personal_productivity": "unproductive",
            "label_status": "user_confirmed",
        },
    ]
    _write_jsonl(rev_file, reviewed)
    _write_jsonl(gold_file, golden)

    # 2. Promote desktop_personal_v1 (force=True since 24 < default 100 threshold)
    r1 = retrain_personal_model(
        force=True,
        reason="initial_personal",
        reviewed_file=rev_file,
        golden_file=gold_file,
    )
    assert r1["status"] == "promoted"
    assert r1["new_version"] == "desktop_personal_v1"
    assert r1["eval_source"] == "golden_test"
    assert r1["stats"]["confirmed_binary_rows"] == 24
    assert r1["metrics"]["macro_f1"] >= 0.70

    # 3. Reject deliberately regressed dummy candidate
    rej = retrain_personal_model(
        force=True,
        reason="bad_cand",
        reviewed_file=rev_file,
        golden_file=gold_file,
        candidate_builder=lambda _m: [("DummyZero", DummyClassifier(strategy="constant", constant=0))],
    )
    assert rej["status"] == "rejected_regression"
    assert client.get("/api/v1/models/status").json()["desktop_personal_model"]["active_version"] == "desktop_personal_v1"

    # 4. Promote v2 & rollback cleanly to v1
    r2 = retrain_personal_model(
        force=True,
        reason="second_promote",
        reviewed_file=rev_file,
        golden_file=gold_file,
    )
    assert r2["new_version"] == "desktop_personal_v2"
    assert client.post("/api/v1/training/rollback", json={"target_version": "desktop_personal_v99"}).status_code == 404

    rb = client.post("/api/v1/training/rollback", json={}).json()
    assert rb["status"] == "rolled_back"
    assert rb["to_version"] == "desktop_personal_v1"

    hist = client.get("/api/v1/training/history").json()
    assert hist["total"] == 4
