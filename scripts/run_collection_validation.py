"""
Phase 4: Controlled Local Collection Quality Validation Runner.

Runs an isolated temporary end-to-end validation (zero writes to real data/
or models/) and exports `evaluation/collection_quality_report.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import ROOT
from backend.main import app
from backend.ml.dataset_builder import build_real_world_dataset
from backend.sessions.builder import get_session_builder
from backend.storage.database import get_session_by_id, init_db

V1_PIPELINE_PATH = ROOT / "models" / "general" / "desktop_general_v1" / "pipeline.joblib"
ACTIVE_JSON_PATH = ROOT / "models" / "general" / "active.json"
EXPECTED_V1_SHA256 = "af3fe5864c2d9b24cce0b66dbfce658468c6ca55a793b63a6e9b7595bdad8c09"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    sha_before = _sha256(V1_PIPELINE_PATH)
    active_before = ACTIVE_JSON_PATH.read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_dir = tmp_path / "data"
        db_path = data_dir / "val.sqlite3"
        old_data = os.environ.get("DPC_DATA_DIR")
        old_db = os.environ.get("DPC_DB_PATH")
        os.environ["DPC_DATA_DIR"] = str(data_dir)
        os.environ["DPC_DB_PATH"] = str(db_path)
        try:
            get_session_builder().reset_memory()
            init_db(db_path)
            c = TestClient(app)

            # Desktop VS Code (60s) -> Brave + pytorch.org (60s) -> Pause -> Standalone Brave github.com
            s1 = c.post(
                "/api/v1/desktop/event",
                json={
                    "event_id": "val_d1",
                    "timestamp": "2026-12-25T10:00:00Z",
                    "app_name": "Visual Studio Code",
                    "process_name": "Code.exe",
                    "window_title": "train.py - desktop-classifier",
                },
            ).json()["session_id"]
            dup = c.post(
                "/api/v1/desktop/event",
                json={
                    "event_id": "val_d1",
                    "timestamp": "2026-12-25T10:00:00Z",
                    "app_name": "Visual Studio Code",
                    "process_name": "Code.exe",
                    "window_title": "train.py - desktop-classifier",
                },
            ).json()["status"]
            s2 = c.post(
                "/api/v1/desktop/event",
                json={
                    "event_id": "val_d2",
                    "timestamp": "2026-12-25T10:01:00Z",
                    "app_name": "Brave",
                    "process_name": "brave.exe",
                    "window_title": "PyTorch Docs - Brave",
                },
            ).json()["session_id"]
            c.post(
                "/api/v1/browser/event",
                json={
                    "event_id": "val_b1",
                    "timestamp": "2026-12-25T10:01:02Z",
                    "browser": "brave",
                    "tab_id": 1,
                    "domain": "pytorch.org",
                    "page_title": "Autograd Guide - test@example.com",
                    "url_path": "/docs/stable/autograd.html",
                    "tab_active": True,
                    "window_focused": True,
                },
            )
            c.post(
                "/api/v1/desktop/event",
                json={
                    "event_id": "val_pause",
                    "timestamp": "2026-12-25T10:02:00Z",
                    "app_name": None,
                    "process_name": None,
                    "event_type": "monitoring_paused",
                },
            )
            s3 = c.post(
                "/api/v1/browser/event",
                json={
                    "event_id": "val_b2",
                    "timestamp": "2026-12-25T10:03:00Z",
                    "browser": "brave",
                    "tab_id": 2,
                    "domain": "github.com",
                    "page_title": "Private Client Repo",
                    "url_path": "/client/secret",
                    "tab_active": True,
                    "window_focused": True,
                },
            ).json()["session_id"]

            # Classify
            c.post("/api/v1/activity/classify", json={"session_id": s1, "app_name": "Visual Studio Code", "process_name": "Code.exe", "window_title": "train.py - desktop-classifier"})
            c.post("/api/v1/activity/classify", json={"session_id": s2, "app_name": "Brave", "process_name": "brave.exe", "domain": "pytorch.org", "window_title": "Autograd Guide", "url_path": "/docs/stable/autograd.html"})

            # Annotate: confirm, correct, exclude
            c.post("/api/v1/feedback", json={"session_id": s1, "activity_label": "software_development", "personal_productivity": "productive", "action": "confirm"})
            c.post("/api/v1/feedback", json={"session_id": s2, "activity_label": "research_and_reading", "personal_productivity": "productive", "action": "correct", "reason": "Theory reading"})
            c.post("/api/v1/feedback", json={"session_id": s3, "activity_label": "software_development", "personal_productivity": "excluded", "action": "exclude", "reason": "Private"})

            # Restart check
            get_session_builder().reset_memory()
            sess_s2 = get_session_by_id(s2)
            sess_s3 = get_session_by_id(s3)
            sess_all = c.get("/api/v1/activity/sessions").json()["items"]
            active = [s for s in sess_all if not s["is_idle"] and not s["is_excluded"]]
            total_active_s = sum(s["active_seconds"] for s in active)

            golden_empty = tmp_path / "golden.jsonl"
            golden_empty.write_text("", encoding="utf-8")
            manifest = build_real_world_dataset(
                "real_world_validation_probe",
                output_root=data_dir / "datasets",
                reviewed_jsonl=data_dir / "reviewed" / "reviewed_activities.jsonl",
                golden_jsonl=golden_empty,
                min_split_sessions=50,
            )

            report = {
                "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "validation_mode": "isolated_temp_dual_collector_smoke",
                "checks": {
                    "duplicate_event_id_ignored": dup == "duplicate_ignored",
                    "no_double_counting_total_active_seconds": total_active_s == 120,
                    "brave_standalone_process_name_fixed": sess_s3["process_name"] == "brave.exe",
                    "browser_enrichment_activity_source": sess_s2["activity_source"] == "desktop+browser",
                    "email_redacted_in_page_title": "test@example.com" not in (sess_s2["page_title"] or ""),
                    "original_prediction_preserved_on_correction": (
                        sess_s2["predicted_activity"] == "technical_learning"
                        and sess_s2["user_confirmed_activity"] == "research_and_reading"
                    ),
                    "excluded_session_isolated_from_training_export": (
                        manifest["counts"]["confirmed_training_rows"] == 2
                        and manifest["counts"]["excluded_rows"] == 1
                    ),
                    "restart_durability_ok": sess_s2["personal_productivity_label"] == "productive",
                },
                "export_manifest_summary": {
                    "counts": manifest["counts"],
                    "duplicate_analysis_confirmed": manifest["duplicate_analysis_confirmed"],
                    "class_distribution_activity": manifest["class_distribution_activity"],
                    "class_distribution_personal": manifest["class_distribution_personal"],
                },
                "model_integrity": {
                    "v1_sha256_before": sha_before,
                    "v1_sha256_after": _sha256(V1_PIPELINE_PATH),
                    "v1_sha256_unchanged": _sha256(V1_PIPELINE_PATH) == EXPECTED_V1_SHA256,
                    "active_json_unchanged": ACTIVE_JSON_PATH.read_text(encoding="utf-8") == active_before,
                },
            }
        finally:
            if old_data is None:
                os.environ.pop("DPC_DATA_DIR", None)
            else:
                os.environ["DPC_DATA_DIR"] = old_data
            if old_db is None:
                os.environ.pop("DPC_DB_PATH", None)
            else:
                os.environ["DPC_DB_PATH"] = old_db

    out_path = ROOT / "evaluation" / "collection_quality_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK] Saved {out_path}")
    print(json.dumps(report["checks"], indent=2))
    assert all(report["checks"].values()), f"Validation failed: {report['checks']}"
    assert report["model_integrity"]["v1_sha256_unchanged"]


if __name__ == "__main__":
    main()
