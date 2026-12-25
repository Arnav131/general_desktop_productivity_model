"""
Windows foreground window snapshot reader using pywin32 (win32gui / win32process).
Never captures screenshots, keystrokes, clipboard, or document contents.
"""

from __future__ import annotations

import sys
from typing import Any

from collectors.windows.process_info import get_process_name_by_pid
from collectors.windows.sanitizer import normalize_app_name, sanitize_window_title


def get_foreground_window_snapshot() -> dict[str, Any]:
    if sys.platform != "win32":
        return {
            "hwnd": 0,
            "pid": None,
            "process_name": None,
            "app_name": "UnsupportedOS",
            "window_title": "",
            "is_minimized": False,
        }

    try:
        import win32gui
        import win32process

        hwnd = int(win32gui.GetForegroundWindow() or 0)
        if hwnd == 0:
            return {
                "hwnd": 0,
                "pid": None,
                "process_name": None,
                "app_name": "Unknown",
                "window_title": "",
                "is_minimized": False,
            }

        is_minimized = bool(win32gui.IsIconic(hwnd))
        raw_title = win32gui.GetWindowText(hwnd) or ""
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        pid_int = int(pid) if pid and pid > 0 else None
        process_name = get_process_name_by_pid(pid_int)

        return {
            "hwnd": hwnd,
            "pid": pid_int,
            "process_name": process_name,
            "app_name": normalize_app_name(process_name),
            "window_title": sanitize_window_title(raw_title),
            "is_minimized": is_minimized,
        }
    except Exception:
        return {
            "hwnd": 0,
            "pid": None,
            "process_name": None,
            "app_name": "Unknown",
            "window_title": "",
            "is_minimized": False,
        }
