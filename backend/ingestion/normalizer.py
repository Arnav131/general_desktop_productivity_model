"""
Event validation, UTC timestamp normalization, neutral category lookup, and
defense-in-depth sanitization before storage or session building.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from backend.config import load_taxonomy_config
from backend.schemas.events import BrowserEventIn, DesktopEventIn
from collectors.windows.sanitizer import (
    is_excluded_app,
    is_private_browsing_title,
    normalize_app_name,
    sanitize_window_title,
)


def normalize_utc_timestamp(raw_ts: str) -> str:
    """Parse ISO-8601 timestamp (naive assumed UTC) and return canonical UTC 'Z' string."""
    cleaned = raw_ts.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_utc_datetime(iso_z: str) -> datetime:
    return datetime.fromisoformat(iso_z.replace("Z", "+00:00")).astimezone(timezone.utc)


def lookup_app_category(process_name: str | None) -> str:
    if not process_name:
        return "unknown"
    cfg = load_taxonomy_config()
    return cfg.get("app_categories", {}).get(process_name.strip().lower(), "other_app")


def lookup_domain_category(domain: str | None) -> str | None:
    if not domain:
        return None
    cfg = load_taxonomy_config()
    host = domain.strip().lower().removeprefix("www.")
    cats = cfg.get("domain_categories", {})
    if host in cats:
        return cats[host]
    # Subdomain fallback (e.g., gist.github.com -> github.com)
    parts = host.split(".")
    if len(parts) > 2:
        parent = ".".join(parts[-2:])
        if parent in cats:
            return cats[parent]
    return "other_domain"


def _is_private_or_portal_ip(host: str) -> bool:
    """Ignore RFC-1918 LAN / captive-portal IPs (e.g. 172.16.2.1, 10.x, 192.168.x)."""
    import ipaddress
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private and not ip.is_loopback
    except ValueError:
        return False


def _is_excluded_domain(domain: str | None, excluded_domains: list[str]) -> bool:
    if not domain:
        return False
    host = domain.strip().lower().removeprefix("www.")
    if _is_private_or_portal_ip(host):
        return True
    for raw in excluded_domains:
        rule = str(raw or "").strip().lower().removeprefix("www.")
        if rule and (host == rule or host.endswith(f".{rule}")):
            return True
    return False


def normalize_desktop_event(evt: DesktopEventIn) -> dict[str, Any]:
    cfg = load_taxonomy_config()
    priv = cfg.get("privacy_defaults", {})
    excluded_apps = priv.get("excluded_apps", [])
    excluded_title_kw = priv.get("excluded_title_keywords")
    norm_ts = normalize_utc_timestamp(evt.timestamp)

    proc = evt.process_name.strip() if evt.process_name else None
    event_type = evt.event_type
    app_name = evt.app_name or normalize_app_name(proc)
    title = evt.window_title or ""

    if (
        event_type == "excluded_app"
        or is_excluded_app(proc, excluded_apps)
        or is_private_browsing_title(title, excluded_title_kw)
    ):
        event_type = "excluded_app"
        app_name = "Excluded Application"
        proc = None
        title = ""
        app_category = "excluded"
    elif event_type in {"idle", "screen_locked", "no_active_window", "monitoring_paused", "monitoring_resumed"}:
        title = ""
        app_category = "system_lock" if event_type == "screen_locked" else lookup_app_category(proc)
    else:
        title = sanitize_window_title(title)
        app_category = lookup_app_category(proc)

    return {
        "event_id": evt.event_id,
        "source": "desktop",
        "timestamp": norm_ts,
        "app_name": app_name,
        "process_name": proc,
        "app_category": app_category,
        "window_title": title,
        "browser": None,
        "domain": None,
        "domain_category": None,
        "page_title": None,
        "url_path": None,
        "tab_active": None,
        "window_focused": None,
        "event_type": event_type,
        "idle_seconds": round(float(evt.idle_seconds), 2),
        "duration_seconds": 0,
    }


def normalize_browser_event(evt: BrowserEventIn) -> dict[str, Any]:
    cfg = load_taxonomy_config()
    priv = cfg.get("privacy_defaults", {})
    excluded_domains = list(priv.get("excluded_domains", [])) + list(priv.get("ignored_browser_hosts", []))
    norm_ts = normalize_utc_timestamp(evt.timestamp)

    domain = evt.domain.strip().lower().removeprefix("www.") if evt.domain else None
    event_type = evt.event_type
    page_title = evt.page_title or ""
    url_path = evt.url_path or ""

    if event_type == "excluded_domain" or _is_excluded_domain(domain, excluded_domains):
        event_type = "excluded_domain"
        domain = None
        page_title = ""
        url_path = ""
        domain_category = "excluded"
    else:
        # Strip any accidental query string or fragment sent by a client
        if url_path:
            url_path = url_path.split("?", 1)[0].split("#", 1)[0][:180]
        page_title = sanitize_window_title(page_title, max_len=250)
        domain_category = lookup_domain_category(domain)

    return {
        "event_id": evt.event_id,
        "source": "browser",
        "timestamp": norm_ts,
        "app_name": evt.browser.title() if evt.browser else "Browser",
        "process_name": None,
        "app_category": "web_browser",
        "window_title": page_title,
        "browser": evt.browser,
        "domain": domain,
        "domain_category": domain_category,
        "page_title": page_title,
        "url_path": url_path,
        "tab_active": 1 if evt.tab_active else 0,
        "window_focused": 1 if evt.window_focused else 0,
        "event_type": event_type,
        "idle_seconds": 0.0,
        "duration_seconds": int(evt.duration_seconds),
    }
