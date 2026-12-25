/**
 * Localhost HTTP sender with bounded offline queue & timeout.
 * Shared by background.js and Node unit tests.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.DesktopEventSender = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const DEFAULT_API_BASE = "http://127.0.0.1:8001";
  const MAX_QUEUE_SIZE = 300;
  const TIMEOUT_MS = 4000;

  function enqueue(queue, event, maxSize = MAX_QUEUE_SIZE) {
    const next = Array.isArray(queue) ? queue.slice() : [];
    next.push(event);
    return next.length > maxSize ? next.slice(next.length - maxSize) : next;
  }

  async function postJson(url, payload, token = "", fetchImpl = globalThis.fetch) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
    try {
      const headers = { "Content-Type": "application/json" };
      if (token) headers["X-Local-Token"] = token;
      const resp = await fetchImpl(url, {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      return await resp.json();
    } finally {
      clearTimeout(timer);
    }
  }

  async function flushQueue(queue, apiBase = DEFAULT_API_BASE, token = "", fetchImpl = globalThis.fetch) {
    const items = Array.isArray(queue) ? queue : [];
    if (!items.length) return { flushed: 0, remaining: [] };
    let flushed = 0;
    const remaining = [];
    for (let i = 0; i < items.length; i++) {
      try {
        await postJson(`${apiBase}/api/v1/browser/event`, items[i], token, fetchImpl);
        flushed += 1;
      } catch (_err) {
        remaining.push(...items.slice(i));
        break;
      }
    }
    return { flushed, remaining };
  }

  return {
    DEFAULT_API_BASE,
    MAX_QUEUE_SIZE,
    TIMEOUT_MS,
    enqueue,
    postJson,
    flushQueue,
  };
});
