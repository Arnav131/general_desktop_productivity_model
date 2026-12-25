"""
SQLite-backed domain and application rule overrides for personal productivity.
Rules are strictly separate from neutral app_category / domain_category ML features.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from backend.storage.database import get_connection, init_db

VALID_RULE_LABELS = frozenset({"productive", "unproductive", "needs_review", "excluded"})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def set_domain_rule(domain: str, rule_label: str) -> dict[str, Any]:
    key = domain.strip().lower().removeprefix("www.")
    if rule_label not in VALID_RULE_LABELS:
        raise ValueError(f"Invalid rule_label: {rule_label}")
    init_db()
    conn = get_connection()
    try:
        ts = _utc_now()
        conn.execute(
            """
            INSERT INTO domain_rules (domain, rule_label, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(domain) DO UPDATE SET rule_label=excluded.rule_label, updated_at=excluded.updated_at
            """,
            (key, rule_label, ts),
        )
        conn.commit()
        return {"domain": key, "rule_label": rule_label, "updated_at": ts}
    finally:
        conn.close()


def delete_domain_rule(domain: str) -> bool:
    key = domain.strip().lower().removeprefix("www.")
    init_db()
    conn = get_connection()
    try:
        cur = conn.execute("DELETE FROM domain_rules WHERE domain = ?", (key,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def set_application_rule(process_name: str, rule_label: str) -> dict[str, Any]:
    key = process_name.strip().lower()
    if rule_label not in VALID_RULE_LABELS:
        raise ValueError(f"Invalid rule_label: {rule_label}")
    init_db()
    conn = get_connection()
    try:
        ts = _utc_now()
        conn.execute(
            """
            INSERT INTO application_rules (process_name, rule_label, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(process_name) DO UPDATE SET rule_label=excluded.rule_label, updated_at=excluded.updated_at
            """,
            (key, rule_label, ts),
        )
        conn.commit()
        return {"process_name": key, "rule_label": rule_label, "updated_at": ts}
    finally:
        conn.close()


def delete_application_rule(process_name: str) -> bool:
    key = process_name.strip().lower()
    init_db()
    conn = get_connection()
    try:
        cur = conn.execute("DELETE FROM application_rules WHERE process_name = ?", (key,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def get_domain_rule(domain: str | None) -> str | None:
    if not domain:
        return None
    key = domain.strip().lower().removeprefix("www.")
    init_db()
    conn = get_connection()
    try:
        row = conn.execute("SELECT rule_label FROM domain_rules WHERE domain = ?", (key,)).fetchone()
        if row:
            return str(row["rule_label"])
        parts = key.split(".")
        if len(parts) > 2:
            parent = ".".join(parts[-2:])
            row2 = conn.execute("SELECT rule_label FROM domain_rules WHERE domain = ?", (parent,)).fetchone()
            if row2:
                return str(row2["rule_label"])
        return None
    finally:
        conn.close()


def get_application_rule(process_name: str | None) -> str | None:
    if not process_name:
        return None
    key = process_name.strip().lower()
    init_db()
    conn = get_connection()
    try:
        row = conn.execute("SELECT rule_label FROM application_rules WHERE process_name = ?", (key,)).fetchone()
        return str(row["rule_label"]) if row else None
    finally:
        conn.close()


def list_all_rules() -> dict[str, Any]:
    init_db()
    conn = get_connection()
    try:
        doms = [dict(r) for r in conn.execute("SELECT * FROM domain_rules ORDER BY domain").fetchall()]
        apps = [dict(r) for r in conn.execute("SELECT * FROM application_rules ORDER BY process_name").fetchall()]
        return {"domain_rules": doms, "application_rules": apps}
    finally:
        conn.close()
