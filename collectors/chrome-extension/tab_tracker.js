/**
 * Pure URL sanitization, domain exclusion, privacy filtering & event builder.
 * Shared by background.js and Node unit tests (no chrome.* dependency).
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.DesktopBrowserTracker = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const DEFAULT_EXCLUDED_DOMAINS = [
    "accounts.google.com",
    "mail.google.com",
    "login.microsoftonline.com",
    "detectportal.brave-http-only.com",
    "detectportal.firefox.com",
    "connectivitycheck.gstatic.com",
    "captive.apple.com",
  ];
  const PRIVATE_IPV4_RE = /^(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})$/;
  const IGNORED_PROTOCOLS = new Set([
    "chrome:",
    "brave:",
    "edge:",
    "about:",
    "chrome-extension:",
    "moz-extension:",
    "file:",
    "devtools:",
    "view-source:",
  ]);
  const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
  const LONG_HEX_RE = /^[0-9a-f]{16,}$/i;
  const LONG_NUM_RE = /^\d{6,}$/;
  const TOKENISH_RE = /^[A-Za-z0-9_-]{32,}$/;
  const TITLE_USER_PATH_RE = /[A-Za-z]:\\Users\\[^\\/:*?"<>|\r\n]+/gi;
  const TITLE_POSIX_HOME_RE = /\/(?:home|Users)\/[^/\s]+/gi;
  const TITLE_EMAIL_RE = /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g;
  const TITLE_SECRET_RE = /\b(?:sk|pk|ghp|gho|glpat|xoxb|AIza)[A-Za-z0-9_\-]{12,}\b/g;
  const TITLE_UUID_RE = /\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/gi;
  const TITLE_HEX_RE = /\b[0-9a-f]{24,}\b/gi;
  const TITLE_URL_QUERY_RE = /((?:https?:\/\/)?[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:\/[^\s?#]*)?)\?[^\s#]*(?:#[^\s]*)?/gi;

  function sanitizeTitle(title) {
    if (!title || typeof title !== "string") return "";
    return title
      .replace(TITLE_USER_PATH_RE, "<USER_HOME>")
      .replace(TITLE_POSIX_HOME_RE, "<USER_HOME>")
      .replace(TITLE_EMAIL_RE, "<EMAIL>")
      .replace(TITLE_SECRET_RE, "<REDACTED_TOKEN>")
      .replace(TITLE_URL_QUERY_RE, "$1")
      .replace(TITLE_UUID_RE, "<UUID>")
      .replace(TITLE_HEX_RE, "<ID>")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 250);
  }

  function sanitizePath(pathname) {
    if (!pathname || typeof pathname !== "string") return "/";
    const parts = pathname.split("/").map((seg) => {
      if (!seg) return "";
      if (UUID_RE.test(seg) || LONG_HEX_RE.test(seg) || LONG_NUM_RE.test(seg) || TOKENISH_RE.test(seg)) {
        return "<ID>";
      }
      return seg.slice(0, 60);
    });
    const joined = parts.join("/");
    return (joined.startsWith("/") ? joined : `/${joined}`).slice(0, 180);
  }

  function isExcludedDomain(hostname, excludedDomains = DEFAULT_EXCLUDED_DOMAINS) {
    if (!hostname || typeof hostname !== "string") return false;
    const host = hostname.toLowerCase().replace(/^www\./, "");
    if (PRIVATE_IPV4_RE.test(host)) return true;
    return excludedDomains.some((raw) => {
      const rule = String(raw || "").trim().toLowerCase().replace(/^www\./, "");
      if (!rule) return false;
      return host === rule || host.endsWith(`.${rule}`);
    });
  }

  function parseAndSanitizeUrl(urlString, excludedDomains = DEFAULT_EXCLUDED_DOMAINS) {
    if (!urlString || typeof urlString !== "string") return { ignored: true, reason: "empty_url" };
    let parsed;
    try {
      parsed = new URL(urlString);
    } catch (_err) {
      return { ignored: true, reason: "invalid_url" };
    }
    if (IGNORED_PROTOCOLS.has(parsed.protocol.toLowerCase())) {
      return { ignored: true, reason: "internal_protocol" };
    }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return { ignored: true, reason: "unsupported_protocol" };
    }
    const domain = parsed.hostname.toLowerCase().replace(/^www\./, "");
    if (!domain) return { ignored: true, reason: "empty_domain" };
    if (isExcludedDomain(domain, excludedDomains)) {
      return { ignored: true, reason: "excluded_domain", domain };
    }

    // Query params (?token=...) and #fragments are intentionally dropped
    return {
      ignored: false,
      domain,
      url_path: sanitizePath(parsed.pathname),
    };
  }

  function buildBrowserEvent({
    tabId,
    url,
    title = "",
    incognito = false,
    tabActive = true,
    windowFocused = true,
    eventType = "tab_active",
    durationSeconds = 0,
    excludedDomains = DEFAULT_EXCLUDED_DOMAINS,
    nowIso = new Date().toISOString(),
    eventId = null,
    browser = "chromium",
  }) {
    // Hard privacy rule: never record incognito browsing
    if (incognito) return null;

    const cleanUrl = parseAndSanitizeUrl(url, excludedDomains);
    if (cleanUrl.ignored) {
      if (cleanUrl.reason === "excluded_domain") {
        return {
          event_id: eventId || `bevt_${Date.now()}_${Math.random().toString(16).slice(2, 8)}`,
          source: "browser",
          timestamp: nowIso,
          browser,
          tab_id: tabId ?? null,
          domain: null,
          page_title: "",
          url_path: "",
          tab_active: Boolean(tabActive),
          window_focused: Boolean(windowFocused),
          event_type: "excluded_domain",
          duration_seconds: Math.max(0, Math.round(durationSeconds)),
        };
      }
      return null;
    }

    return {
      event_id: eventId || `bevt_${Date.now()}_${Math.random().toString(16).slice(2, 8)}`,
      source: "browser",
      timestamp: nowIso,
      browser,
      tab_id: tabId ?? null,
      domain: cleanUrl.domain,
      page_title: sanitizeTitle(title),
      url_path: cleanUrl.url_path,
      tab_active: Boolean(tabActive),
      window_focused: Boolean(windowFocused),
      event_type: eventType,
      duration_seconds: Math.max(0, Math.round(durationSeconds)),
    };
  }

  class ActiveTabStateMachine {
    constructor() {
      this.current = null;
      this.startedAtMs = null;
      this.windowFocused = true;
    }

    setWindowFocus(focused, nowMs = Date.now()) {
      const prevFocused = this.windowFocused;
      this.windowFocused = Boolean(focused);
      if (prevFocused && !this.windowFocused && this.current) {
        const dur = this._elapsedSeconds(nowMs);
        const snap = { ...this.current, window_focused: false, duration_seconds: dur, event_type: "window_blur" };
        this.startedAtMs = nowMs;
        return snap;
      }
      if (!prevFocused && this.windowFocused) {
        this.startedAtMs = nowMs;
      }
      return null;
    }

    _elapsedSeconds(nowMs) {
      if (this.startedAtMs === null) return 0;
      return Math.max(0, Math.round((nowMs - this.startedAtMs) / 1000));
    }

    activateTab(tabMeta, nowMs = Date.now()) {
      const closed = this.current && this.windowFocused
        ? { ...this.current, duration_seconds: this._elapsedSeconds(nowMs), event_type: "tab_leave" }
        : null;
      this.current = tabMeta ? { ...tabMeta } : null;
      this.startedAtMs = tabMeta ? nowMs : null;
      return closed;
    }
  }

  return {
    DEFAULT_EXCLUDED_DOMAINS,
    sanitizePath,
    sanitizeTitle,
    isExcludedDomain,
    parseAndSanitizeUrl,
    buildBrowserEvent,
    ActiveTabStateMachine,
  };
});
