import json
import sys
from pathlib import Path

from collectors.windows.collector import DesktopActivityCollector
from collectors.windows.foreground import get_foreground_window_snapshot
from collectors.windows.idle_detector import (
    compute_idle_seconds_from_ticks,
    get_idle_seconds,
    is_screen_locked,
)
from collectors.windows.process_info import get_process_name_by_pid
from collectors.windows.sanitizer import (
    is_excluded_app,
    normalize_app_name,
    sanitize_window_title,
)


def test_sanitizer_strips_sensitive_data_keeps_technical_terms():
    raw = (
        r"C:\Users\arnav\project\train_model.py - sk-abc1234567890XYZ - "
        r"arnav@example.com - 123e4567-e89b-12d3-a456-426614174000 - FastAPI"
    )
    cleaned = sanitize_window_title(raw)
    assert "arnav" not in cleaned.lower()
    assert "sk-abc1234567890XYZ" not in cleaned
    assert "example.com" not in cleaned
    assert "123e4567-e89b" not in cleaned
    assert "train_model.py" in cleaned
    assert "FastAPI" in cleaned


def test_app_normalization_and_exclusion():
    assert normalize_app_name("Code.exe") == "Visual Studio Code"
    assert normalize_app_name("antigravity.exe") == "Antigravity"
    assert normalize_app_name("brave.exe") == "Brave"
    assert normalize_app_name(None) == "Unknown"
    assert is_excluded_app("KeePass.exe", ["keepass.exe"]) is True
    assert is_excluded_app("Code.exe", ["keepass.exe"]) is False


def test_idle_wrap_safe_math_and_lock_screen():
    # Normal delta: 5.5 seconds
    assert compute_idle_seconds_from_ticks(10_500, 5_000) == 5.5
    # 32-bit uptime wrap-around case (2^32 - 2000 -> 3000 == 5.0s elapsed)
    assert compute_idle_seconds_from_ticks((1 << 32) + 3_000, (1 << 32) - 2_000) == 5.0
    assert is_screen_locked("LockApp.exe") is True
    assert is_screen_locked("LogonUI.exe") is True
    assert is_screen_locked("Code.exe") is False


def test_invalid_pid_handled_safely():
    assert get_process_name_by_pid(None) is None
    assert get_process_name_by_pid(0) is None
    assert get_process_name_by_pid(-42) is None
    assert get_process_name_by_pid(999_999_999) is None


def test_collector_transitions_privacy_idle_lock_and_pause_resume(tmp_path: Path):
    out_file = tmp_path / "desktop_events.jsonl"
    state = {
        "snap": {
            "hwnd": 100,
            "pid": 123,
            "process_name": "Code.exe",
            "app_name": "Visual Studio Code",
            "window_title": "train_model.py - desktop-classifier",
            "is_minimized": False,
        },
        "idle": 0.0,
        "mono": 0.0,
        "ts": "2026-12-25T16:00:00Z",
    }

    collector = DesktopActivityCollector(
        output_path=out_file,
        excluded_apps=["keepass.exe"],
        idle_threshold_seconds=180,
        heartbeat_seconds=30,
        snapshot_fn=lambda: state["snap"],
        idle_fn=lambda: state["idle"],
        now_iso_fn=lambda: state["ts"],
        monotonic_fn=lambda: state["mono"],
    )

    # 1. Initial active VS Code event
    e1 = collector.collect_once()
    assert e1 is not None
    assert e1["event_type"] == "foreground_active"
    assert e1["timestamp"].endswith("Z")

    # 2. Unchanged within heartbeat window -> suppressed (no spam)
    state["mono"] = 5.0
    assert collector.collect_once() is None

    # 3. Same state past heartbeat window -> emitted
    state["mono"] = 35.0
    assert collector.collect_once() is not None

    # 4. Excluded app -> title & process MUST be redacted
    state["mono"] = 40.0
    state["snap"] = {
        "hwnd": 200,
        "pid": 456,
        "process_name": "KeePass.exe",
        "app_name": "KeePass",
        "window_title": "BankPasswords.kdbx - Secret",
        "is_minimized": False,
    }
    e_ex = collector.collect_once()
    assert e_ex["event_type"] == "excluded_app"
    assert e_ex["window_title"] == ""
    assert e_ex["process_name"] is None
    assert "Secret" not in out_file.read_text(encoding="utf-8")

    # 5. Idle state -> idle event, empty title
    state["mono"] = 50.0
    state["snap"] = {
        "hwnd": 100,
        "pid": 123,
        "process_name": "Code.exe",
        "app_name": "Visual Studio Code",
        "window_title": "train_model.py",
        "is_minimized": False,
    }
    state["idle"] = 240.0
    e_idle = collector.collect_once()
    assert e_idle["event_type"] == "idle"
    assert e_idle["window_title"] == ""

    # 6. Lock screen -> screen_locked
    state["mono"] = 60.0
    state["idle"] = 0.0
    state["snap"] = {
        "hwnd": 300,
        "pid": 789,
        "process_name": "LockApp.exe",
        "app_name": "Windows Lock Screen",
        "window_title": "Lock",
        "is_minimized": False,
    }
    e_lock = collector.collect_once()
    assert e_lock["event_type"] == "screen_locked"
    assert e_lock["window_title"] == ""

    # 7. Pause stops collection; resume restarts
    collector.pause()
    assert collector.collect_once() is None
    collector.resume()
    state["mono"] = 70.0
    state["snap"] = {
        "hwnd": 100,
        "pid": 123,
        "process_name": "Code.exe",
        "app_name": "Visual Studio Code",
        "window_title": "features.py",
        "is_minimized": False,
    }
    e_res = collector.collect_once()
    assert e_res["event_type"] == "foreground_active"
    assert e_res["window_title"] == "features.py"

    # Confirm valid JSONL file
    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 8


def test_live_windows_api_probe_does_not_crash():
    snap = get_foreground_window_snapshot()
    idle = get_idle_seconds()
    assert isinstance(snap, dict)
    assert "app_name" in snap and "window_title" in snap
    assert isinstance(idle, float) and idle >= 0.0
    if sys.platform == "win32":
        assert snap["app_name"] != "UnsupportedOS"
