import hashlib
import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from backend.ml.features import FORBIDDEN_FEATURE_COLUMNS, build_feature_dataframe
from backend.ml.predict import get_desktop_predictor

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models" / "general"


def test_feature_dataframe_excludes_leakage_columns():
    df = pd.DataFrame(
        [
            {
                "sample_id": "x1",
                "session_id": "s1",
                "timestamp": "2026-12-25T10:00:00Z",
                "app_name": "Visual Studio Code",
                "process_name": "Code.exe",
                "app_category": "development_environment",
                "window_title": "train.py",
                "duration_seconds": 300,
                "hour_utc": 10,
                "activity_label": "software_development",
            }
        ]
    )
    X = build_feature_dataframe(df)
    assert set(X.columns).isdisjoint(FORBIDDEN_FEATURE_COLUMNS)
    assert "train.py" in X.loc[0, "text"]


def test_active_model_bundle_checksum_and_provenance():
    active = json.loads((MODELS_DIR / "active.json").read_text(encoding="utf-8"))
    manifest = json.loads((MODELS_DIR / active["manifest_path"]).read_text(encoding="utf-8"))
    pipe_path = MODELS_DIR / active["pipeline_path"]
    assert pipe_path.is_file()
    assert hashlib.sha256(pipe_path.read_bytes()).hexdigest() == manifest["pipeline_sha256"]
    assert manifest["dataset_provenance"] == "synthetic_bootstrap_v1"
    for col in FORBIDDEN_FEATURE_COLUMNS:
        assert col in manifest["excluded_columns"]


def test_same_app_contrast_classification_and_api_endpoint():
    predictor = get_desktop_predictor()
    # Same app (Code.exe), different activity!
    coding = predictor.predict(
        {
            "app_name": "Visual Studio Code",
            "process_name": "Code.exe",
            "app_category": "development_environment",
            "window_title": "features.py - ml-pipeline - Visual Studio Code",
            "duration_seconds": 600,
        }
    )
    themes = predictor.predict(
        {
            "app_name": "Visual Studio Code",
            "process_name": "Code.exe",
            "app_category": "development_environment",
            "window_title": "Extensions Marketplace: Color Themes - Visual Studio Code",
            "duration_seconds": 120,
        }
    )
    assert coding.activity_class == "software_development"
    assert themes.activity_class == "shopping_and_browsing"
    assert abs(sum(coding.class_probabilities.values()) - 1.0) < 0.01

    # Same app (chrome.exe), docs vs entertainment!
    client = TestClient(app)
    r_docs = client.post(
        "/api/v1/activity/classify",
        json={
            "app_name": "Google Chrome",
            "process_name": "chrome.exe",
            "domain": "pytorch.org",
            "window_title": "Linear Layers — PyTorch Documentation",
            "url_path": "/docs/stable/generated.html",
        },
    ).json()
    r_ent = client.post(
        "/api/v1/activity/classify",
        json={
            "app_name": "Google Chrome",
            "process_name": "chrome.exe",
            "domain": "netflix.com",
            "window_title": "Watch Episode 5 - Netflix",
            "url_path": "/watch/123",
        },
    ).json()
    assert r_docs["activity_class"] == "technical_learning"
    assert r_ent["activity_class"] == "entertainment"
    assert client.get("/api/v1/models/status").json()["desktop_general_model"]["loaded"] is True
