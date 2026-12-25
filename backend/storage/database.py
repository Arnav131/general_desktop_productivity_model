"""
Lightweight sqlite3 storage + append-only raw JSONL writer.
Creates all planned core tables without Alembic migration overhead for MVP.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from backend.config import get_db_path, get_raw_events_jsonl_path

_DB_LOCK = threading.Lock()
_JSONL_LOCK = threading.Lock()

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS activity_events (
    event_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    app_name TEXT,
    process_name TEXT,
    app_category TEXT,
    window_title TEXT,
    browser TEXT,
    domain TEXT,
    domain_category TEXT,
    page_title TEXT,
    url_path TEXT,
    tab_active INTEGER,
    window_focused INTEGER,
    event_type TEXT NOT NULL,
    idle_seconds REAL DEFAULT 0,
    duration_seconds INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON activity_events(timestamp);

CREATE TABLE IF NOT EXISTS activity_sessions (
    session_id TEXT PRIMARY KEY,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    active_seconds INTEGER NOT NULL DEFAULT 0,
    duration_seconds INTEGER NOT NULL DEFAULT 0,
    app_name TEXT,
    process_name TEXT,
    app_category TEXT,
    window_title TEXT,
    domain TEXT,
    domain_category TEXT,
    page_title TEXT,
    url_path TEXT,
    activity_source TEXT DEFAULT 'desktop',
    prev_app_category TEXT,
    is_idle INTEGER NOT NULL DEFAULT 0,
    is_excluded INTEGER NOT NULL DEFAULT 0,
    event_count INTEGER NOT NULL DEFAULT 1,
    predicted_activity TEXT,
    prediction_confidence REAL,
    decision_status TEXT,
    user_confirmed_activity TEXT,
    personal_productivity_label TEXT,
    label_status TEXT DEFAULT 'unreviewed',
    model_version TEXT
);
CREATE INDEX IF NOT EXISTS idx_sessions_start ON activity_sessions(start_time);

CREATE TABLE IF NOT EXISTS annotation_history (
    history_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    action TEXT NOT NULL,
    original_predicted_activity TEXT,
    original_prediction_confidence REAL,
    original_model_version TEXT,
    user_activity_label TEXT,
    personal_productivity_label TEXT,
    label_status TEXT NOT NULL,
    reason TEXT,
    annotated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ann_hist_session ON annotation_history(session_id);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    activity_class TEXT NOT NULL,
    activity_confidence REAL NOT NULL,
    personal_productivity TEXT NOT NULL,
    decision_source TEXT NOT NULL,
    model_version TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_feedback (
    feedback_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    activity_label TEXT,
    personal_productivity TEXT,
    label_status TEXT NOT NULL,
    reason TEXT,
    reviewed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_versions (
    model_version TEXT PRIMARY KEY,
    model_type TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    metrics_json TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_runs (
    run_id TEXT PRIMARY KEY,
    model_type TEXT NOT NULL,
    status TEXT NOT NULL,
    metrics_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS domain_rules (
    domain TEXT PRIMARY KEY,
    rule_label TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS application_rules (
    process_name TEXT PRIMARY KEY,
    rule_label TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


_SESSION_MIGRATION_COLUMNS = [
    ("duration_seconds", "INTEGER NOT NULL DEFAULT 0"),
    ("activity_source", "TEXT DEFAULT 'desktop'"),
    ("predicted_activity", "TEXT"),
    ("prediction_confidence", "REAL"),
    ("decision_status", "TEXT"),
    ("user_confirmed_activity", "TEXT"),
    ("personal_productivity_label", "TEXT"),
    ("label_status", "TEXT DEFAULT 'unreviewed'"),
    ("model_version", "TEXT"),
]


def _migrate_sessions_table(conn: sqlite3.Connection) -> None:
    existing = {r["name"] for r in conn.execute("PRAGMA table_info(activity_sessions)").fetchall()}
    for col_name, col_def in _SESSION_MIGRATION_COLUMNS:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE activity_sessions ADD COLUMN {col_name} {col_def}")
    conn.execute("UPDATE activity_sessions SET duration_seconds = active_seconds WHERE duration_seconds = 0 AND active_seconds > 0")


def init_db(db_path: Path | None = None) -> None:
    with _DB_LOCK:
        conn = get_connection(db_path)
        try:
            conn.executescript(SCHEMA_SQL)
            _migrate_sessions_table(conn)
            conn.commit()
        finally:
            conn.close()


def append_raw_jsonl(record: dict[str, Any]) -> None:
    path = get_raw_events_jsonl_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _JSONL_LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def insert_event(event: dict[str, Any]) -> bool:
    """
    Insert normalized event into SQLite.
    Returns True if newly inserted, False if duplicate event_id ignored.
    """
    init_db()
    with _DB_LOCK:
        conn = get_connection()
        try:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO activity_events (
                    event_id, source, timestamp, app_name, process_name, app_category,
                    window_title, browser, domain, domain_category, page_title,
                    url_path, tab_active, window_focused, event_type,
                    idle_seconds, duration_seconds
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["event_id"],
                    event["source"],
                    event["timestamp"],
                    event.get("app_name"),
                    event.get("process_name"),
                    event.get("app_category"),
                    event.get("window_title"),
                    event.get("browser"),
                    event.get("domain"),
                    event.get("domain_category"),
                    event.get("page_title"),
                    event.get("url_path"),
                    event.get("tab_active"),
                    event.get("window_focused"),
                    event["event_type"],
                    event.get("idle_seconds", 0.0),
                    event.get("duration_seconds", 0),
                ),
            )
            conn.commit()
            return cur.rowcount == 1
        finally:
            conn.close()


def upsert_session(session: dict[str, Any]) -> None:
    init_db()
    active_s = int(session["active_seconds"])
    dur_s = int(session.get("duration_seconds", active_s))
    source = session.get("activity_source") or "desktop"
    with _DB_LOCK:
        conn = get_connection()
        try:
            conn.execute(
                """
                INSERT INTO activity_sessions (
                    session_id, start_time, end_time, active_seconds, duration_seconds,
                    app_name, process_name, app_category, window_title,
                    domain, domain_category, page_title, url_path, activity_source,
                    prev_app_category, is_idle, is_excluded, event_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    end_time=excluded.end_time,
                    active_seconds=excluded.active_seconds,
                    duration_seconds=excluded.duration_seconds,
                    window_title=excluded.window_title,
                    domain=excluded.domain,
                    domain_category=excluded.domain_category,
                    page_title=excluded.page_title,
                    url_path=excluded.url_path,
                    activity_source=excluded.activity_source,
                    is_idle=excluded.is_idle,
                    is_excluded=excluded.is_excluded,
                    event_count=excluded.event_count
                """,
                (
                    session["session_id"],
                    session["start_time"],
                    session["end_time"],
                    active_s,
                    dur_s,
                    session.get("app_name"),
                    session.get("process_name"),
                    session.get("app_category"),
                    session.get("window_title") or "",
                    session.get("domain"),
                    session.get("domain_category"),
                    session.get("page_title"),
                    session.get("url_path"),
                    source,
                    session.get("prev_app_category"),
                    1 if session.get("is_idle") else 0,
                    1 if session.get("is_excluded") else 0,
                    int(session.get("event_count", 1)),
                ),
            )
            conn.commit()
        finally:
            conn.close()


def _row_to_session(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["is_idle"] = bool(d["is_idle"])
    d["is_excluded"] = bool(d["is_excluded"])
    if d.get("duration_seconds") is None:
        d["duration_seconds"] = d.get("active_seconds", 0)
    if not d.get("activity_source"):
        d["activity_source"] = "desktop+browser" if d.get("domain") else "desktop"
    if not d.get("label_status"):
        d["label_status"] = "unreviewed"
    return d


def get_session_by_id(session_id: str) -> dict[str, Any] | None:
    init_db()
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM activity_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return _row_to_session(row) if row else None
    finally:
        conn.close()


def update_session_prediction(
    session_id: str,
    *,
    predicted_activity: str,
    prediction_confidence: float,
    decision_status: str,
    model_version: str,
) -> None:
    """Store latest model prediction on derived session row without touching raw events or user labels."""
    init_db()
    with _DB_LOCK:
        conn = get_connection()
        try:
            conn.execute(
                """
                UPDATE activity_sessions
                SET predicted_activity = ?,
                    prediction_confidence = ?,
                    decision_status = ?,
                    model_version = ?
                WHERE session_id = ?
                """,
                (
                    predicted_activity,
                    float(prediction_confidence),
                    decision_status,
                    model_version,
                    session_id,
                ),
            )
            conn.commit()
        finally:
            conn.close()


def update_session_annotation(
    session_id: str,
    *,
    user_confirmed_activity: str | None,
    personal_productivity_label: str | None,
    label_status: str,
    decision_status: str | None = None,
    is_excluded: bool | None = None,
) -> None:
    """Store user annotation metadata without overwriting raw observations or original model predictions."""
    init_db()
    with _DB_LOCK:
        conn = get_connection()
        try:
            fields = [
                "user_confirmed_activity = ?",
                "personal_productivity_label = ?",
                "label_status = ?",
            ]
            params: list[Any] = [user_confirmed_activity, personal_productivity_label, label_status]
            if decision_status is not None:
                fields.append("decision_status = ?")
                params.append(decision_status)
            if is_excluded is not None:
                fields.append("is_excluded = ?")
                params.append(1 if is_excluded else 0)
            params.append(session_id)
            conn.execute(
                f"UPDATE activity_sessions SET {', '.join(fields)} WHERE session_id = ?",
                params,
            )
            conn.commit()
        finally:
            conn.close()


def insert_annotation_history(entry: dict[str, Any]) -> None:
    init_db()
    with _DB_LOCK:
        conn = get_connection()
        try:
            conn.execute(
                """
                INSERT INTO annotation_history (
                    history_id, session_id, action,
                    original_predicted_activity, original_prediction_confidence, original_model_version,
                    user_activity_label, personal_productivity_label, label_status,
                    reason, annotated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry["history_id"],
                    entry["session_id"],
                    entry["action"],
                    entry.get("original_predicted_activity"),
                    entry.get("original_prediction_confidence"),
                    entry.get("original_model_version"),
                    entry.get("user_activity_label"),
                    entry.get("personal_productivity_label"),
                    entry["label_status"],
                    entry.get("reason") or "",
                    entry["annotated_at"],
                ),
            )
            conn.commit()
        finally:
            conn.close()


def list_annotation_history(session_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
    init_db()
    conn = get_connection()
    try:
        if session_id:
            rows = conn.execute(
                "SELECT * FROM annotation_history WHERE session_id = ? ORDER BY annotated_at DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM annotation_history ORDER BY annotated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def delete_session(session_id: str) -> bool:
    """Privacy deletion of a derived session and its associated predictions/feedback/annotation rows."""
    init_db()
    with _DB_LOCK:
        conn = get_connection()
        try:
            cur = conn.execute("DELETE FROM activity_sessions WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM predictions WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM user_feedback WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM annotation_history WHERE session_id = ?", (session_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


def count_rows(table: str) -> int:
    if table not in {"activity_events", "activity_sessions"}:
        raise ValueError("Unsupported table")
    init_db()
    conn = get_connection()
    try:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    finally:
        conn.close()


def list_events(limit: int = 50, offset: int = 0) -> tuple[int, list[dict[str, Any]]]:
    init_db()
    conn = get_connection()
    try:
        total = int(conn.execute("SELECT COUNT(*) FROM activity_events").fetchone()[0])
        rows = conn.execute(
            "SELECT * FROM activity_events ORDER BY timestamp DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return total, [dict(r) for r in rows]
    finally:
        conn.close()


def list_sessions(limit: int = 50, offset: int = 0) -> tuple[int, list[dict[str, Any]]]:
    init_db()
    conn = get_connection()
    try:
        total = int(conn.execute("SELECT COUNT(*) FROM activity_sessions").fetchone()[0])
        rows = conn.execute(
            "SELECT * FROM activity_sessions ORDER BY start_time DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return total, [_row_to_session(r) for r in rows]
    finally:
        conn.close()


def get_latest_session() -> dict[str, Any] | None:
    _, items = list_sessions(limit=1, offset=0)
    return items[0] if items else None
