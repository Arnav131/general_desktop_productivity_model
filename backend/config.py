"""
Central configuration for Desktop Productivity Classifier backend (127.0.0.1:8001).
Supports env var overrides for isolated pytest runs.
"""

from __future__ import annotations

import json
import os
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

APP_NAME = "Desktop Productivity Classifier API"
APP_VERSION = "0.3.0"
SCHEMA_VERSION = "1.0"

LOCAL_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})

BROWSER_PROCESSES = frozenset({"chrome.exe", "brave.exe", "msedge.exe", "firefox.exe"})
TRANSIENT_OVERLAYS = frozenset({"task switching", "snipping tool overlay", "search", "program manager"})
TRANSIENT_PROCESSES = frozenset({"snippingtool.exe", "searchhost.exe"})


def get_config_path() -> Path:
    override = os.getenv("DPC_CONFIG_PATH")
    return Path(override) if override else ROOT / "config" / "taxonomy_and_policy.json"


def load_taxonomy_config() -> dict[str, Any]:
    path = get_config_path()
    if not path.is_file():
        return {
            "app_categories": {},
            "domain_categories": {},
            "privacy_defaults": {"excluded_apps": [], "excluded_domains": []},
            "session_defaults": {
                "idle_threshold_seconds": 180,
                "min_merge_gap_seconds": 10,
                "local_api_port": 8001,
            },
        }
    return json.loads(path.read_text(encoding="utf-8"))


def get_data_dir() -> Path:
    override = os.getenv("DPC_DATA_DIR")
    return Path(override) if override else ROOT / "data"


def get_raw_events_jsonl_path() -> Path:
    return get_data_dir() / "raw" / "raw_events.jsonl"


def get_db_path() -> Path:
    override = os.getenv("DPC_DB_PATH")
    return Path(override) if override else get_data_dir() / "desktop_productivity.sqlite3"


def get_local_token() -> str | None:
    val = os.getenv("DPC_LOCAL_TOKEN", "").strip()
    return val or None
