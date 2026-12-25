"""
Windows idle and lock-screen detection.

Uses kernel32.GetTickCount64() together with unsigned 32-bit modulo math for
GetLastInputInfo().dwTime to avoid the classic 49.7-day 32-bit uptime wrap bug.
"""

from __future__ import annotations

import ctypes
import sys

LOCK_PROCESSES = frozenset({"lockapp.exe", "logonui.exe"})


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint),
        ("dwTime", ctypes.c_uint),
    ]


def compute_idle_seconds_from_ticks(tick64: int, last_input_tick32: int) -> float:
    """Pure unsigned 32-bit wrap-safe delta calculation (unit-testable)."""
    tick32 = tick64 & 0xFFFFFFFF
    elapsed_ms = (tick32 - (last_input_tick32 & 0xFFFFFFFF)) & 0xFFFFFFFF
    return round(elapsed_ms / 1000.0, 2)


def get_idle_seconds() -> float:
    if sys.platform != "win32":
        return 0.0
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        kernel32.GetTickCount64.restype = ctypes.c_uint64

        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if not user32.GetLastInputInfo(ctypes.byref(lii)):
            return 0.0

        tick64 = int(kernel32.GetTickCount64())
        return compute_idle_seconds_from_ticks(tick64, int(lii.dwTime))
    except Exception:
        return 0.0


def is_screen_locked(process_name: str | None) -> bool:
    if not process_name:
        return False
    return process_name.strip().lower() in LOCK_PROCESSES
