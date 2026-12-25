import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_python_version_supported():
    assert sys.version_info >= (3, 10), f"Python 3.10+ required, got {sys.version}"


def test_required_directories_exist():
    expected = [
        "config",
        "collectors/windows",
        "collectors/chrome-extension",
        "backend/api",
        "backend/ingestion",
        "backend/sessions",
        "backend/ml",
        "backend/policy",
        "backend/storage",
        "backend/schemas",
        "backend/dashboard",
        "models/general",
        "models/personal",
        "data/external",
        "data/raw",
        "data/processed",
        "data/reviewed",
        "data/splits",
        "evaluation/reports",
        "tests/collectors",
        "tests/api",
        "tests/sessions",
        "tests/ml",
        "tests/integration",
        "docs",
    ]
    missing = [rel for rel in expected if not (ROOT / rel).is_dir()]
    assert not missing, f"Missing directories: {missing}"


def test_core_imports_available():
    import fastapi  # noqa: F401
    import httpx  # noqa: F401
    import joblib  # noqa: F401
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import psutil  # noqa: F401
    import pyarrow  # noqa: F401
    import pydantic  # noqa: F401
    import sklearn  # noqa: F401
    import uvicorn  # noqa: F401

    if sys.platform == "win32":
        import win32gui  # noqa: F401
        import win32process  # noqa: F401


def test_taxonomy_and_policy_config_valid():
    cfg_path = ROOT / "config" / "taxonomy_and_policy.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    assert cfg["schema_version"] == "1.0"
    assert len(cfg["activity_classes"]) == 11
    assert cfg["session_defaults"]["local_api_port"] == 8001
    assert cfg["privacy_defaults"]["exclude_incognito"] is True
    assert cfg["privacy_defaults"]["strip_query_params"] is True
    assert "antigravity.exe" in cfg["app_categories"]
    assert "code.exe" in cfg["app_categories"]
    assert "chatgpt.com" in cfg["domain_categories"]

    # Ensure policy sets partition cleanly without overlaps
    pd_cfg = cfg["policy_defaults"]
    sets = [
        set(pd_cfg["always_productive"]),
        set(pd_cfg["always_unproductive"]),
        set(pd_cfg["needs_review"]),
        set(pd_cfg["excluded"]),
    ]
    all_assigned = set().union(*sets)
    assert all_assigned == set(cfg["activity_classes"].values())
    assert sum(len(s) for s in sets) == 11


def test_gitignore_protects_private_activity_data():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in [
        ".venv/",
        ".env",
        "data/raw/*",
        "data/reviewed/*",
        "data/splits/*",
        "evaluation/golden_test.jsonl",
        "models/personal/*",
        "*.sqlite3",
    ]:
        assert pattern in gi, f"Missing .gitignore safeguard: {pattern}"
