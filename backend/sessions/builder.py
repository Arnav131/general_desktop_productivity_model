"""
Phase 3: Non-Overlapping Activity Session Builder.

Core invariants:
1. One second of real foreground computer time maps to at most ONE active session.
2. When a browser (chrome/brave/msedge/firefox) is foreground, active browser tab
   events ENRICH that session with domain/page_title/url_path instead of creating a
   separate overlapping session.
3. Inactive / unfocused browser events NEVER create or extend active time.
4. Idle, screen lock, pause, and excluded app/domain events close the current active
   session cleanly so zero phantom time leaks into active totals.
5. Transient system overlays (Alt+Tab 'Task Switching', 'Snipping Tool Overlay')
   do NOT falsely split an active focused session.
"""

from __future__ import annotations

import uuid
from typing import Any

from backend.config import BROWSER_PROCESSES, TRANSIENT_OVERLAYS, TRANSIENT_PROCESSES
from backend.ingestion.normalizer import parse_utc_datetime
from backend.storage.database import get_latest_session, upsert_session


def _is_transient_overlay(event: dict[str, Any]) -> bool:
    title = (event.get("window_title") or "").strip().lower()
    proc = (event.get("process_name") or "").strip().lower()
    return title in TRANSIENT_OVERLAYS or proc in TRANSIENT_PROCESSES


def _is_browser_process(process_name: str | None) -> bool:
    if not process_name:
        return False
    return process_name.strip().lower() in BROWSER_PROCESSES


_BROWSER_TO_PROCESS = {
    "brave": "brave.exe",
    "chrome": "chrome.exe",
    "chromium": "chrome.exe",
    "edge": "msedge.exe",
    "msedge": "msedge.exe",
    "firefox": "firefox.exe",
}


def _browser_process_name(browser: str | None) -> str:
    if not browser:
        return "chrome.exe"
    return _BROWSER_TO_PROCESS.get(browser.strip().lower(), "chrome.exe")


def _is_out_of_order(latest: dict[str, Any] | None, event_ts: str) -> bool:
    if not latest:
        return False
    return parse_utc_datetime(event_ts) < parse_utc_datetime(latest["end_time"])


def _delta_seconds(start_iso: str, end_iso: str, max_gap: int = 300) -> int:
    s = parse_utc_datetime(start_iso)
    e = parse_utc_datetime(end_iso)
    diff = int(round((e - s).total_seconds()))
    if diff <= 0:
        return 0
    return min(diff, max_gap)


class SessionBuilder:
    def __init__(self, max_merge_gap_seconds: int = 120):
        self.max_merge_gap_seconds = max_merge_gap_seconds
        self._last_browser_context: dict[str, Any] | None = None

    def reset_memory(self) -> None:
        self._last_browser_context = None

    def process_event(self, event: dict[str, Any]) -> dict[str, Any] | None:
        source = event["source"]
        if source == "browser":
            return self._process_browser_event(event)
        return self._process_desktop_event(event)

    def _process_browser_event(self, event: dict[str, Any]) -> dict[str, Any] | None:
        evt_type = event["event_type"]
        if evt_type == "excluded_domain":
            self._last_browser_context = None
            return self._record_excluded_or_idle(event, is_idle=False, is_excluded=True)

        # Background / blurred tabs never count as active time
        if not event.get("tab_active") or not event.get("window_focused") or evt_type in {"tab_leave", "window_blur"}:
            return None

        self._last_browser_context = {
            "domain": event.get("domain"),
            "domain_category": event.get("domain_category"),
            "page_title": event.get("page_title"),
            "url_path": event.get("url_path"),
            "timestamp": event["timestamp"],
        }

        latest = get_latest_session()
        if _is_out_of_order(latest, event["timestamp"]):
            # Never corrupt historical sessions with delayed offline-queued browser events
            return None

        if (
            latest
            and not latest["is_idle"]
            and not latest["is_excluded"]
            and _is_browser_process(latest.get("process_name"))
        ):
            gap = _delta_seconds(latest["end_time"], event["timestamp"], max_gap=self.max_merge_gap_seconds)
            same_domain = latest.get("domain") == event.get("domain")
            same_path = latest.get("url_path") == event.get("url_path")

            if same_domain and same_path:
                latest["end_time"] = event["timestamp"]
                latest["active_seconds"] += gap
                latest["duration_seconds"] = latest["active_seconds"]
                latest["page_title"] = event.get("page_title") or latest.get("page_title")
                latest["activity_source"] = "desktop+browser" if latest.get("activity_source") in {"desktop", "desktop+browser"} else "browser"
                latest["event_count"] += 1
                upsert_session(latest)
                return latest

            # First enrichment of a freshly opened browser desktop session
            if not latest.get("domain") and gap <= 15:
                latest["end_time"] = max(latest["end_time"], event["timestamp"])
                latest["active_seconds"] += gap
                latest["duration_seconds"] = latest["active_seconds"]
                latest["domain"] = event.get("domain")
                latest["domain_category"] = event.get("domain_category")
                latest["page_title"] = event.get("page_title")
                latest["url_path"] = event.get("url_path")
                latest["activity_source"] = "desktop+browser"
                latest["event_count"] += 1
                upsert_session(latest)
                return latest

            # Domain changed inside foreground browser -> extend old session to switch boundary, start new
            latest["end_time"] = event["timestamp"]
            latest["active_seconds"] += gap
            latest["duration_seconds"] = latest["active_seconds"]
            upsert_session(latest)

            new_sess = {
                "session_id": f"sess_{uuid.uuid4().hex[:12]}",
                "start_time": event["timestamp"],
                "end_time": event["timestamp"],
                "active_seconds": 0,
                "duration_seconds": 0,
                "app_name": latest["app_name"],
                "process_name": latest["process_name"],
                "app_category": "web_browser",
                "window_title": event.get("page_title") or "",
                "domain": event.get("domain"),
                "domain_category": event.get("domain_category"),
                "page_title": event.get("page_title"),
                "url_path": event.get("url_path"),
                "activity_source": "desktop+browser",
                "prev_app_category": latest.get("domain_category") or latest.get("app_category"),
                "is_idle": False,
                "is_excluded": False,
                "event_count": 1,
            }
            upsert_session(new_sess)
            return new_sess

        # If browser event arrives standalone (no desktop collector running), record it directly
        if latest and not latest["is_idle"] and not latest["is_excluded"] and latest.get("domain") == event.get("domain"):
            gap = _delta_seconds(latest["end_time"], event["timestamp"], max_gap=self.max_merge_gap_seconds)
            latest["end_time"] = event["timestamp"]
            latest["active_seconds"] += gap
            latest["duration_seconds"] = latest["active_seconds"]
            latest["event_count"] += 1
            upsert_session(latest)
            return latest

        # Close previous non-browser active session cleanly up to transition boundary (no dropped final seconds!)
        if latest and not latest["is_idle"] and not latest["is_excluded"]:
            gap = _delta_seconds(latest["end_time"], event["timestamp"], max_gap=self.max_merge_gap_seconds)
            latest["end_time"] = event["timestamp"]
            latest["active_seconds"] += gap
            latest["duration_seconds"] = latest["active_seconds"]
            upsert_session(latest)

        new_sess = {
            "session_id": f"sess_{uuid.uuid4().hex[:12]}",
            "start_time": event["timestamp"],
            "end_time": event["timestamp"],
            "active_seconds": 0,
            "duration_seconds": 0,
            "app_name": event.get("app_name") or "Browser",
            "process_name": _browser_process_name(event.get("browser")),
            "app_category": "web_browser",
            "window_title": event.get("page_title") or "",
            "domain": event.get("domain"),
            "domain_category": event.get("domain_category"),
            "page_title": event.get("page_title"),
            "url_path": event.get("url_path"),
            "activity_source": "browser",
            "prev_app_category": latest.get("app_category") if latest else None,
            "is_idle": False,
            "is_excluded": False,
            "event_count": 1,
        }
        upsert_session(new_sess)
        return new_sess

    def _record_excluded_or_idle(
        self, event: dict[str, Any], *, is_idle: bool, is_excluded: bool
    ) -> dict[str, Any] | None:
        latest = get_latest_session()
        if _is_out_of_order(latest, event["timestamp"]):
            return None
        if latest and latest["is_idle"] == is_idle and latest["is_excluded"] == is_excluded:
            latest["end_time"] = event["timestamp"]
            latest["event_count"] += 1
            upsert_session(latest)
            return latest

        # Close previous active session cleanly up to this boundary (no dropped final segment!)
        if latest and not latest["is_idle"] and not latest["is_excluded"]:
            gap = _delta_seconds(latest["end_time"], event["timestamp"], max_gap=self.max_merge_gap_seconds)
            latest["end_time"] = event["timestamp"]
            latest["active_seconds"] += gap
            latest["duration_seconds"] = latest["active_seconds"]
            upsert_session(latest)

        sess = {
            "session_id": f"sess_{uuid.uuid4().hex[:12]}",
            "start_time": event["timestamp"],
            "end_time": event["timestamp"],
            "active_seconds": 0,
            "duration_seconds": 0,
            "app_name": event.get("app_name") or ("Idle" if is_idle else "Excluded"),
            "process_name": None,
            "app_category": "monitoring_paused" if event.get("event_type") == "monitoring_paused" else ("system_and_idle" if is_idle else "excluded"),
            "window_title": "",
            "domain": None,
            "domain_category": None,
            "page_title": None,
            "url_path": None,
            "activity_source": event.get("source") or "desktop",
            "prev_app_category": latest.get("app_category") if latest else None,
            "is_idle": is_idle,
            "is_excluded": is_excluded,
            "event_count": 1,
        }
        upsert_session(sess)
        return sess

    def _process_desktop_event(self, event: dict[str, Any]) -> dict[str, Any] | None:
        evt_type = event["event_type"]
        if evt_type == "monitoring_paused":
            self._last_browser_context = None
            return self._record_excluded_or_idle(event, is_idle=True, is_excluded=False)
        if evt_type in {"idle", "screen_locked", "no_active_window"}:
            return self._record_excluded_or_idle(event, is_idle=True, is_excluded=False)
        if evt_type == "excluded_app":
            self._last_browser_context = None
            return self._record_excluded_or_idle(event, is_idle=False, is_excluded=True)
        if evt_type == "monitoring_resumed":
            return None

        latest = get_latest_session()
        if _is_out_of_order(latest, event["timestamp"]):
            return None

        # Keep focused session unbroken across brief Alt+Tab / Snipping Tool / Search overlays
        if latest and not latest["is_idle"] and not latest["is_excluded"] and _is_transient_overlay(event):
            gap = _delta_seconds(latest["end_time"], event["timestamp"], max_gap=self.max_merge_gap_seconds)
            latest["end_time"] = event["timestamp"]
            latest["active_seconds"] += gap
            latest["duration_seconds"] = latest["active_seconds"]
            latest["event_count"] += 1
            upsert_session(latest)
            return latest

        if (
            latest
            and not latest["is_idle"]
            and not latest["is_excluded"]
            and latest.get("process_name") == event.get("process_name")
            and (
                latest.get("window_title") == (event.get("window_title") or "")
                or (
                    _is_browser_process(event.get("process_name"))
                    and not (event.get("window_title") or "").strip()
                )
            )
        ):
            gap = _delta_seconds(latest["end_time"], event["timestamp"], max_gap=self.max_merge_gap_seconds)
            latest["end_time"] = event["timestamp"]
            latest["active_seconds"] += gap
            latest["duration_seconds"] = latest["active_seconds"]
            latest["event_count"] += 1
            upsert_session(latest)
            return latest

        # Race-condition fix: if a browser event arrived slightly BEFORE the desktop
        # collector's 5s poll, upgrade that standalone browser session in place with the
        # real desktop process_name (e.g. brave.exe) instead of creating a duplicate!
        if (
            latest
            and not latest["is_idle"]
            and not latest["is_excluded"]
            and _is_browser_process(event.get("process_name"))
            and latest.get("activity_source") == "browser"
        ):
            gap = _delta_seconds(latest["end_time"], event["timestamp"], max_gap=self.max_merge_gap_seconds)
            if gap <= 10:
                latest["end_time"] = event["timestamp"]
                latest["active_seconds"] += gap
                latest["duration_seconds"] = latest["active_seconds"]
                latest["app_name"] = event.get("app_name") or latest["app_name"]
                latest["process_name"] = event.get("process_name")
                latest["activity_source"] = "desktop+browser"
                if (event.get("window_title") or "").strip() and not (latest.get("window_title") or "").strip():
                    latest["window_title"] = event.get("window_title")
                latest["event_count"] += 1
                upsert_session(latest)
                return latest

        # Genuine foreground change: advance previous active session to transition timestamp (no overlap)
        if latest and not latest["is_idle"] and not latest["is_excluded"]:
            gap = _delta_seconds(latest["end_time"], event["timestamp"], max_gap=self.max_merge_gap_seconds)
            latest["end_time"] = event["timestamp"]
            latest["active_seconds"] += gap
            latest["duration_seconds"] = latest["active_seconds"]
            upsert_session(latest)

        # Attach recent browser tab metadata if switching into browser
        b_ctx = (
            self._last_browser_context
            if _is_browser_process(event.get("process_name")) and self._last_browser_context
            else {}
        )
        new_sess = {
            "session_id": f"sess_{uuid.uuid4().hex[:12]}",
            "start_time": event["timestamp"],
            "end_time": event["timestamp"],
            "active_seconds": 0,
            "duration_seconds": 0,
            "app_name": event.get("app_name") or "Unknown",
            "process_name": event.get("process_name"),
            "app_category": event.get("app_category") or "unknown",
            "window_title": event.get("window_title") or "",
            "domain": b_ctx.get("domain"),
            "domain_category": b_ctx.get("domain_category"),
            "page_title": b_ctx.get("page_title"),
            "url_path": b_ctx.get("url_path"),
            "activity_source": "desktop+browser" if b_ctx.get("domain") else "desktop",
            "prev_app_category": latest.get("app_category") if latest else None,
            "is_idle": False,
            "is_excluded": False,
            "event_count": 1,
        }
        upsert_session(new_sess)
        return new_sess


_DEFAULT_BUILDER = SessionBuilder()


def get_session_builder() -> SessionBuilder:
    return _DEFAULT_BUILDER
