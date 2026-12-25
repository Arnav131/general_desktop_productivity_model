"""
Safe process executable lookup from PID via psutil.
Gracefully handles invalid PIDs, exited processes, and AccessDenied errors.
"""

from __future__ import annotations

import psutil


def get_process_name_by_pid(pid: int | None) -> str | None:
    if pid is None or not isinstance(pid, int) or pid <= 0:
        return None
    try:
        proc = psutil.Process(pid)
        name = proc.name()
        return name.strip() if name else None
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, ValueError):
        return None
