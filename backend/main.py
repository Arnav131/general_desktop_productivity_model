r"""
Local-first FastAPI backend for Desktop Productivity Classifier (127.0.0.1:8001).

Run locally:
    .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001 --reload
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api import activity, analytics, browser, desktop, feedback, models, training, unified
from backend.config import APP_NAME, APP_VERSION, SCHEMA_VERSION, get_db_path
from backend.schemas.events import HealthResponse
from backend.storage.database import count_rows, init_db

init_db()

app = FastAPI(title=APP_NAME, version=APP_VERSION)

# Restrict strictly to localhost and Chromium extensions
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^(chrome-extension://.*|https?://(127\.0\.0\.1|localhost)(:\d+)?)$",
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Local-Token"],
)

app.include_router(desktop.router)
app.include_router(browser.router)
app.include_router(activity.router)
app.include_router(models.router)
app.include_router(feedback.router)
app.include_router(training.router)
app.include_router(analytics.router)
app.include_router(unified.router)

DASHBOARD_DIR = Path(__file__).resolve().parent / "dashboard"
if DASHBOARD_DIR.is_dir():
    app.mount("/dashboard/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="dashboard_static")


@app.get("/dashboard", include_in_schema=False)
def serve_dashboard():
    return FileResponse(DASHBOARD_DIR / "index.html")


@app.get("/demo", include_in_schema=False)
def serve_demo():
    return FileResponse(DASHBOARD_DIR / "demo.html")


@app.get("/", tags=["system"])
def root():
    return {
        "service": APP_NAME,
        "version": APP_VERSION,
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "links": {
            "demo": "/demo",
            "dashboard": "/dashboard",
            "health": "/health",
            "docs": "/docs",
            "current": "/api/v1/activity/current",
            "sessions": "/api/v1/activity/sessions",
            "history": "/api/v1/activity/history",
            "daily_analytics": "/api/v1/analytics/daily",
            "weekly_analytics": "/api/v1/analytics/weekly",
            "review_queue": "/api/v1/feedback/review-queue",
            "unified_status": "/api/v1/unified/status",
            "unified_timeline": "/api/v1/unified/timeline",
        },
    }


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check():
    return HealthResponse(
        status="ok",
        app_version=APP_VERSION,
        schema_version=SCHEMA_VERSION,
        db_path=str(get_db_path()),
        total_events=count_rows("activity_events"),
        total_sessions=count_rows("activity_sessions"),
        timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    )
