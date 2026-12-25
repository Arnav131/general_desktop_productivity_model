from __future__ import annotations

from pydantic import BaseModel


class ActivitySessionOut(BaseModel):
    session_id: str
    start_time: str
    end_time: str
    active_seconds: int
    app_name: str
    process_name: str | None = None
    app_category: str
    window_title: str
    domain: str | None = None
    domain_category: str | None = None
    page_title: str | None = None
    url_path: str | None = None
    prev_app_category: str | None = None
    is_idle: bool
    is_excluded: bool
    event_count: int
