from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta

from fastapi import APIRouter, Query

from backend.config import LOCAL_TZ
from backend.ingestion.normalizer import parse_utc_datetime
from backend.ml.predict import ModelUnavailableError, get_desktop_predictor
from backend.policy.decision_engine import decide_productivity
from backend.storage.database import get_connection, init_db

router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])


def _local_date_str(iso_z: str) -> str:
    return parse_utc_datetime(iso_z).astimezone(LOCAL_TZ).date().isoformat()


def _classify_session_cached(sess: dict, feedback_map: dict) -> tuple[str, str, float]:
    sid = sess["session_id"]
    if sess.get("is_idle"):
        return "system_and_idle", "excluded", 1.0
    if sess.get("is_excluded"):
        return "excluded", "excluded", 1.0

    override = feedback_map.get(sid)
    try:
        pred = get_desktop_predictor().predict(sess)
        act_cls = pred.activity_class
        conf = pred.activity_confidence
    except ModelUnavailableError:
        act_cls = "uncertain_or_mixed"
        conf = 0.0

    dec = decide_productivity(
        activity_class=act_cls,
        activity_confidence=conf,
        process_name=sess.get("process_name"),
        domain=sess.get("domain"),
        is_idle=bool(sess.get("is_idle")),
        is_excluded=bool(sess.get("is_excluded")),
        user_override=override,
    )
    resolved_act = (
        override.get("activity_label")
        if override and override.get("activity_label")
        else act_cls
    )
    return resolved_act, dec.personal_productivity, conf


def _load_sessions_and_feedback() -> tuple[list[dict], dict[str, dict]]:
    init_db()
    conn = get_connection()
    try:
        sess_rows = [dict(r) for r in conn.execute("SELECT * FROM activity_sessions ORDER BY start_time ASC").fetchall()]
        fb_rows = conn.execute(
            "SELECT * FROM user_feedback WHERE label_status='user_confirmed' ORDER BY reviewed_at ASC"
        ).fetchall()
        fb_map = {r["session_id"]: dict(r) for r in fb_rows}
        return sess_rows, fb_map
    finally:
        conn.close()


@router.get("/daily")
def get_daily_analytics(date: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")):
    target = date or datetime.now(LOCAL_TZ).date().isoformat()
    sessions, fb_map = _load_sessions_and_feedback()

    prod_s = unprod_s = review_s = excluded_s = desktop_s = browser_s = 0
    cat_secs: dict[str, int] = defaultdict(int)
    confs: list[float] = []

    for s in sessions:
        if _local_date_str(s["start_time"]) != target:
            continue
        dur = int(s.get("active_seconds") or 0)
        if dur <= 0:
            continue
        act_cls, label, conf = _classify_session_cached(s, fb_map)
        cat_secs[act_cls] += dur
        if s.get("domain") or s.get("app_category") == "web_browser":
            browser_s += dur
        elif not s.get("is_idle") and not s.get("is_excluded"):
            desktop_s += dur

        if label == "productive":
            prod_s += dur
        elif label == "unproductive":
            unprod_s += dur
        elif label == "excluded":
            excluded_s += dur
        else:
            review_s += dur
        if not s.get("is_idle") and not s.get("is_excluded"):
            confs.append(conf)

    active_total = prod_s + unprod_s + review_s
    prod_pct = round((prod_s / active_total) * 100.0, 2) if active_total > 0 else 0.0
    return {
        "date": target,
        "total_active_seconds": active_total,
        "productive_seconds": prod_s,
        "unproductive_seconds": unprod_s,
        "needs_review_seconds": review_s,
        "excluded_seconds": excluded_s,
        "desktop_seconds": desktop_s,
        "browser_seconds": browser_s,
        "productive_percentage": prod_pct,
        "category_seconds": dict(sorted(cat_secs.items(), key=lambda kv: kv[1], reverse=True)),
        "average_confidence": round(sum(confs) / len(confs), 4) if confs else None,
    }


@router.get("/weekly")
def get_weekly_analytics(
    days: int = Query(default=7, ge=1, le=90),
    end_date: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
):
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").date() if end_date else datetime.now(LOCAL_TZ).date()
    day_list = [(end_dt - timedelta(days=o)).isoformat() for o in range(days - 1, -1, -1)]
    day_set = set(day_list)
    by_day = {
        d: {"productive_seconds": 0, "unproductive_seconds": 0, "needs_review_seconds": 0, "total_seconds": 0}
        for d in day_list
    }
    cat_secs: dict[str, int] = defaultdict(int)
    sessions, fb_map = _load_sessions_and_feedback()

    for s in sessions:
        d = _local_date_str(s["start_time"])
        if d not in day_set:
            continue
        dur = int(s.get("active_seconds") or 0)
        if dur <= 0:
            continue
        act_cls, label, _ = _classify_session_cached(s, fb_map)
        if label == "excluded":
            continue
        cat_secs[act_cls] += dur
        b = by_day[d]
        b["total_seconds"] += dur
        if label == "productive":
            b["productive_seconds"] += dur
        elif label == "unproductive":
            b["unproductive_seconds"] += dur
        else:
            b["needs_review_seconds"] += dur

    prod = sum(v["productive_seconds"] for v in by_day.values())
    unprod = sum(v["unproductive_seconds"] for v in by_day.values())
    rev = sum(v["needs_review_seconds"] for v in by_day.values())
    tot = prod + unprod + rev
    return {
        "days": days,
        "start_date": day_list[0],
        "end_date": day_list[-1],
        "total_active_seconds": tot,
        "productive_seconds": prod,
        "unproductive_seconds": unprod,
        "needs_review_seconds": rev,
        "productive_percentage": round((prod / tot) * 100.0, 2) if tot > 0 else 0.0,
        "daily_trend": [{"date": d, **by_day[d]} for d in day_list],
        "category_seconds": dict(sorted(cat_secs.items(), key=lambda kv: kv[1], reverse=True)),
    }
