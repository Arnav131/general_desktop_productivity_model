from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DesktopEventType = Literal[
    "foreground_active",
    "idle",
    "screen_locked",
    "excluded_app",
    "no_active_window",
    "monitoring_paused",
    "monitoring_resumed",
]

BrowserEventType = Literal[
    "tab_active",
    "tab_leave",
    "navigation",
    "window_focus",
    "window_blur",
    "excluded_domain",
]


class DesktopEventIn(BaseModel):
    event_id: str = Field(..., min_length=1, max_length=100)
    source: Literal["desktop"] = "desktop"
    timestamp: str = Field(..., min_length=10, max_length=64)
    app_name: str | None = Field(default="Unknown", max_length=120)
    process_name: str | None = Field(default=None, max_length=120)
    window_title: str | None = Field(default="", max_length=300)
    event_type: DesktopEventType = "foreground_active"
    idle_seconds: float = Field(default=0.0, ge=0.0, le=604800.0)


class BrowserEventIn(BaseModel):
    event_id: str = Field(..., min_length=1, max_length=100)
    source: Literal["browser"] = "browser"
    timestamp: str = Field(..., min_length=10, max_length=64)
    browser: str = Field(default="chromium", max_length=40)
    tab_id: int | None = None
    domain: str | None = Field(default=None, max_length=200)
    page_title: str | None = Field(default="", max_length=250)
    url_path: str | None = Field(default="", max_length=180)
    tab_active: bool = True
    window_focused: bool = True
    event_type: BrowserEventType = "tab_active"
    duration_seconds: int = Field(default=0, ge=0, le=86400)


class IngestResponse(BaseModel):
    status: Literal["recorded", "duplicate_ignored"]
    event_id: str
    source: Literal["desktop", "browser"]
    normalized_timestamp: str
    session_id: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app_version: str
    schema_version: str
    db_path: str
    total_events: int
    total_sessions: int
    timestamp: str
