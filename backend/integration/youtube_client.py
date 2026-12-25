"""
Lightweight client & routing guard for the YouTube Productivity Intelligence API (:8000).

CRITICAL ROUTING RULE:
- ONLY routes foreground `youtube.com` / `m.youtube.com` video pages
  (`/watch`, `/shorts`, `/live`) to the YouTube video specialist.
- Explicitly EXCLUDES `music.youtube.com`, `studio.youtube.com`, and non-video
  pages (`/results`, homepage) so they stay on the Desktop classifier.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from backend.config import load_taxonomy_config

YOUTUBE_VIDEO_HOSTS = frozenset({"youtube.com", "m.youtube.com"})
YOUTUBE_VIDEO_PREFIXES = ("/watch", "/shorts", "/live")

# Map YouTube specialist content_class / category into Desktop 11-class taxonomy
YOUTUBE_TO_DESKTOP_ACTIVITY = {
    "tech": "technical_learning",
    "technical": "technical_learning",
    "programming": "technical_learning",
    "other_edu": "academic_study",
    "education": "academic_study",
    "ent": "entertainment",
    "entertainment": "entertainment",
}


def get_youtube_api_url() -> str:
    cfg = load_taxonomy_config()
    return str(cfg.get("session_defaults", {}).get("youtube_api_url", "http://127.0.0.1:8000")).rstrip("/")


def is_youtube_video_session(domain: str | None, url_path: str | None) -> bool:
    """Return True strictly for YouTube video pages (never music.youtube.com)."""
    if not domain:
        return False
    host = domain.strip().lower().removeprefix("www.")
    if host not in YOUTUBE_VIDEO_HOSTS:
        return False
    path = (url_path or "").strip().lower()
    return any(path.startswith(prefix) for prefix in YOUTUBE_VIDEO_PREFIXES)


def map_youtube_class_to_activity(yt_result: dict[str, Any]) -> str | None:
    raw_cls = str(yt_result.get("content_class") or yt_result.get("content_category") or "").strip().lower()
    return YOUTUBE_TO_DESKTOP_ACTIVITY.get(raw_cls)


def call_youtube_classifier(
    *,
    video_id: str,
    title: str,
    channel: str = "",
    video_url: str = "",
    api_url: str | None = None,
    timeout_seconds: float = 2.0,
) -> dict[str, Any] | None:
    """POST to YouTube specialist `/api/v1/youtube/classify`. Returns None on outage/timeout."""
    base = (api_url or get_youtube_api_url()).rstrip("/")
    payload = {
        "video_id": video_id or "unknown",
        "title": title or "",
        "channel": channel or "",
        "video_url": video_url or "",
    }
    req = urllib.request.Request(
        f"{base}/api/v1/youtube/classify",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            if 200 <= resp.status < 300:
                return json.loads(resp.read().decode("utf-8"))
            return None
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return None


def check_youtube_health(api_url: str | None = None, timeout_seconds: float = 1.5) -> dict[str, Any]:
    base = (api_url or get_youtube_api_url()).rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=timeout_seconds) as resp:
            if 200 <= resp.status < 300:
                return {"reachable": True, "url": base, "health": json.loads(resp.read().decode("utf-8"))}
            return {"reachable": False, "url": base, "error": f"HTTP {resp.status}"}
    except Exception as exc:
        return {"reachable": False, "url": base, "error": str(exc)}
