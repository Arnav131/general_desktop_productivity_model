r"""
Phase 1: Windows Desktop Activity Collector.

- Low-frequency polling (default 5s) + immediate emission on focus/title/state changes.
- UTC ISO-8601 ('Z') timestamps everywhere.
- Explicit pause() / resume() support.
- Privacy exclusions: excluded apps NEVER persist window titles.
- Idle & lock-screen detection using wrap-safe GetTickCount64 math.
- Writes append-only JSONL to data/raw/desktop_events.jsonl (independent of ML & API).

Run manually:
    .\.venv\Scripts\python.exe -m collectors.windows.collector --duration 30 --interval 5
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from collectors.windows.foreground import get_foreground_window_snapshot
from collectors.windows.idle_detector import get_idle_seconds, is_screen_locked
from collectors.windows.sanitizer import (
    DEFAULT_PRIVATE_TITLE_KEYWORDS,
    is_excluded_app,
    is_private_browsing_title,
    sanitize_window_title,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "config" / "taxonomy_and_policy.json"
DEFAULT_OUTPUT_PATH = ROOT / "data" / "raw" / "desktop_events.jsonl"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_collector_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    if not config_path.is_file():
        return {
            "excluded_apps": ["keepass.exe", "1password.exe", "bitwarden.exe"],
            "idle_threshold_seconds": 180,
            "poll_interval_seconds": 5,
        }
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    return {
        "excluded_apps": raw.get("privacy_defaults", {}).get("excluded_apps", []),
        "excluded_title_keywords": raw.get("privacy_defaults", {}).get(
            "excluded_title_keywords", list(DEFAULT_PRIVATE_TITLE_KEYWORDS)
        ),
        "idle_threshold_seconds": int(raw.get("session_defaults", {}).get("idle_threshold_seconds", 180)),
        "poll_interval_seconds": int(raw.get("session_defaults", {}).get("poll_interval_seconds", 5)),
    }


class DesktopActivityCollector:
    def __init__(
        self,
        *,
        output_path: Path = DEFAULT_OUTPUT_PATH,
        excluded_apps: list[str] | None = None,
        excluded_title_keywords: list[str] | None = None,
        idle_threshold_seconds: int = 180,
        poll_interval_seconds: int = 5,
        heartbeat_seconds: int = 30,
        snapshot_fn: Callable[[], dict[str, Any]] = get_foreground_window_snapshot,
        idle_fn: Callable[[], float] = get_idle_seconds,
        now_iso_fn: Callable[[], str] = _utc_now_iso,
        monotonic_fn: Callable[[], float] = time.monotonic,
        api_url: str | None = None,
        local_token: str | None = None,
        post_fn: Callable[[str, dict[str, Any], str | None], bool] | None = None,
        max_queue_size: int = 300,
    ):
        cfg = load_collector_config()
        self.output_path = Path(output_path)
        self.excluded_apps = (
            excluded_apps if excluded_apps is not None else list(cfg["excluded_apps"])
        )
        self.excluded_title_keywords = (
            excluded_title_keywords
            if excluded_title_keywords is not None
            else list(cfg.get("excluded_title_keywords", DEFAULT_PRIVATE_TITLE_KEYWORDS))
        )
        self.idle_threshold_seconds = int(idle_threshold_seconds)
        self.poll_interval_seconds = int(poll_interval_seconds)
        self.heartbeat_seconds = int(heartbeat_seconds)
        self._snapshot_fn = snapshot_fn
        self._idle_fn = idle_fn
        self._now_iso_fn = now_iso_fn
        self._monotonic_fn = monotonic_fn
        self.api_url = api_url.rstrip("/") if api_url else None
        self.local_token = local_token
        self._post_fn = post_fn or self._default_post_event
        self._offline_queue: deque[dict[str, Any]] = deque(maxlen=max_queue_size)

        self.paused = False
        self._last_sig: tuple | None = None
        self._last_emitted_mono: float = 0.0

    @staticmethod
    def _default_post_event(url: str, event: dict[str, Any], token: str | None) -> bool:
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-Local-Token"] = token
        req = urllib.request.Request(
            url,
            data=json.dumps(event).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                return 200 <= resp.status < 300
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def _send_or_queue(self, event: dict[str, Any]) -> None:
        if not self.api_url:
            return
        endpoint = f"{self.api_url}/api/v1/desktop/event"
        # Drain OLDER queued events FIRST in strict chronological FIFO order before sending the new event
        while self._offline_queue:
            queued = self._offline_queue[0]
            if self._post_fn(endpoint, queued, self.local_token):
                self._offline_queue.popleft()
            else:
                self._offline_queue.append(event)
                return
        if not self._post_fn(endpoint, event, self.local_token):
            self._offline_queue.append(event)

    @property
    def queued_count(self) -> int:
        return len(self._offline_queue)

    def pause(self) -> dict[str, Any]:
        self.paused = True
        self._last_sig = None
        evt = {
            "event_id": f"evt_{uuid.uuid4().hex[:12]}",
            "source": "desktop",
            "timestamp": self._now_iso_fn(),
            "app_name": None,
            "process_name": None,
            "window_title": "",
            "event_type": "monitoring_paused",
            "idle_seconds": 0.0,
        }
        self._append_event(evt)
        return evt

    def resume(self) -> dict[str, Any]:
        self.paused = False
        self._last_sig = None
        evt = {
            "event_id": f"evt_{uuid.uuid4().hex[:12]}",
            "source": "desktop",
            "timestamp": self._now_iso_fn(),
            "app_name": None,
            "process_name": None,
            "window_title": "",
            "event_type": "monitoring_resumed",
            "idle_seconds": 0.0,
        }
        self._append_event(evt)
        return evt

    def _append_event(self, event: dict[str, Any]) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
            f.flush()

    def build_event(self) -> dict[str, Any]:
        snap = self._snapshot_fn()
        idle_secs = float(self._idle_fn() or 0.0)
        process_name = snap.get("process_name")
        app_name = snap.get("app_name") or "Unknown"
        raw_title = snap.get("window_title") or ""
        is_minimized = bool(snap.get("is_minimized", False))

        if is_screen_locked(process_name):
            event_type = "screen_locked"
            window_title = ""
        elif is_excluded_app(process_name, self.excluded_apps):
            event_type = "excluded_app"
            app_name = "Excluded Application"
            process_name = None
            window_title = ""
        elif is_private_browsing_title(raw_title, self.excluded_title_keywords):
            event_type = "excluded_app"
            app_name = "Excluded Private Window"
            process_name = None
            window_title = ""
        elif idle_secs >= self.idle_threshold_seconds:
            event_type = "idle"
            window_title = ""
        elif is_minimized or not process_name:
            event_type = "no_active_window"
            window_title = ""
        else:
            event_type = "foreground_active"
            window_title = sanitize_window_title(raw_title)

        return {
            "event_id": f"evt_{uuid.uuid4().hex[:12]}",
            "source": "desktop",
            "timestamp": self._now_iso_fn(),
            "app_name": app_name,
            "process_name": process_name,
            "window_title": window_title,
            "event_type": event_type,
            "idle_seconds": round(idle_secs, 2),
        }

    def collect_once(self, force_emit: bool = False) -> dict[str, Any] | None:
        if self.paused:
            return None

        event = self.build_event()
        sig = (
            event["event_type"],
            event["process_name"],
            event["app_name"],
            event["window_title"],
        )
        now_mono = self._monotonic_fn()
        changed = sig != self._last_sig
        heartbeat_due = (now_mono - self._last_emitted_mono) >= self.heartbeat_seconds

        if force_emit or changed or heartbeat_due:
            self._append_event(event)
            self._send_or_queue(event)
            self._last_sig = sig
            self._last_emitted_mono = now_mono
            return event
        return None

    def run(self, duration_seconds: int = 30, print_events: bool = True) -> int:
        start = self._monotonic_fn()
        emitted = 0
        while True:
            try:
                evt = self.collect_once()
                if evt is not None:
                    emitted += 1
                    if print_events:
                        print(
                            f"[{evt['timestamp']}] {evt['event_type']:18s} | "
                            f"{evt['app_name']} | {evt['window_title'][:60]} | idle={evt['idle_seconds']}s"
                        )
            except Exception as exc:
                if print_events:
                    print(f"[WARN] Transient collector error (recovering): {exc}")
            if duration_seconds > 0 and (self._monotonic_fn() - start) >= duration_seconds:
                break
            time.sleep(self.poll_interval_seconds)
        return emitted


def main() -> None:
    parser = argparse.ArgumentParser(description="Windows Desktop Activity Collector")
    parser.add_argument("--duration", type=int, default=30, help="Run duration in seconds (0 = infinite)")
    parser.add_argument("--interval", type=int, default=5, help="Poll interval in seconds")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="JSONL output path")
    parser.add_argument("--api-url", type=str, default=None, help="Optional local API base URL (e.g. http://127.0.0.1:8001)")
    args = parser.parse_args()

    collector = DesktopActivityCollector(
        output_path=args.output,
        poll_interval_seconds=max(1, args.interval),
        api_url=args.api_url,
    )
    print(f"Collecting desktop events -> {args.output} (interval={args.interval}s, duration={args.duration}s)")
    try:
        count = collector.run(duration_seconds=args.duration)
        print(f"Done. Emitted {count} event(s).")
    except KeyboardInterrupt:
        print("\nStopped by user.")


if __name__ == "__main__":
    main()
