/**
 * MV3 Service Worker for Desktop Productivity Browser Collector.
 * Listens to active tab switches, URL/title updates, and browser window focus.
 */
importScripts("tab_tracker.js", "event_sender.js");

const { DEFAULT_EXCLUDED_DOMAINS, buildBrowserEvent, ActiveTabStateMachine } =
  globalThis.DesktopBrowserTracker;
const { DEFAULT_API_BASE, enqueue, postJson, flushQueue } =
  globalThis.DesktopEventSender;

const stateMachine = new ActiveTabStateMachine();
let lastEmissionSig = "";
let lastEmissionMs = 0;
const DEDUPE_WINDOW_MS = 5000;

function isDuplicateBurst(event) {
  const sig = `${event.tab_id}|${event.event_type}|${event.domain}|${event.url_path}|${event.page_title}`;
  const now = Date.now();
  if (sig === lastEmissionSig && (now - lastEmissionMs) < DEDUPE_WINDOW_MS) {
    return true;
  }
  lastEmissionSig = sig;
  lastEmissionMs = now;
  return false;
}

async function getSettings() {
  return chrome.storage.local.get({
    monitoringEnabled: true,
    apiBase: DEFAULT_API_BASE,
    localToken: "",
    excludedDomains: DEFAULT_EXCLUDED_DOMAINS,
    offlineQueue: [],
    lastEvent: null,
    backendOnline: false,
  });
}

async function sendOrQueue(event) {
  if (!event) return;
  const settings = await getSettings();
  if (!settings.monitoringEnabled) return;

  try {
    await postJson(`${settings.apiBase}/api/v1/browser/event`, event, settings.localToken);
    const drained = await flushQueue(settings.offlineQueue, settings.apiBase, settings.localToken);
    await chrome.storage.local.set({
      backendOnline: true,
      offlineQueue: drained.remaining,
      lastEvent: event,
    });
  } catch (_err) {
    const nextQueue = enqueue(settings.offlineQueue, event);
    await chrome.storage.local.set({
      backendOnline: false,
      offlineQueue: nextQueue,
      lastEvent: event,
    });
  }
}

async function detectBrowserName() {
  try {
    if (navigator.brave && typeof navigator.brave.isBrave === "function") {
      if (await navigator.brave.isBrave()) return "brave";
    }
  } catch (_err) {
    // Fallback to userAgent
  }
  const ua = navigator.userAgent || "";
  if (ua.includes("Brave")) return "brave";
  if (ua.includes("Edg/")) return "msedge";
  if (ua.includes("Firefox/")) return "firefox";
  return "chromium";
}

async function handleActiveTab(tab, eventType = "tab_active") {
  const settings = await getSettings();
  if (!settings.monitoringEnabled || !tab) return;
  const browserName = await detectBrowserName();

  const built = buildBrowserEvent({
    tabId: tab.id,
    url: tab.url || tab.pendingUrl || "",
    title: tab.title || "",
    incognito: Boolean(tab.incognito),
    tabActive: true,
    windowFocused: stateMachine.windowFocused,
    eventType,
    excludedDomains: settings.excludedDomains,
    browser: browserName,
  });

  if (!built) return;
  if (isDuplicateBurst(built)) return;
  const closedPrev = stateMachine.activateTab(built);
  if (closedPrev && closedPrev.duration_seconds > 0) {
    await sendOrQueue(closedPrev);
  }
  await sendOrQueue(built);
}

chrome.tabs.onActivated.addListener(async (activeInfo) => {
  try {
    const win = await chrome.windows.get(activeInfo.windowId);
    stateMachine.windowFocused = Boolean(win && win.focused);
    if (!stateMachine.windowFocused) return;
    const tab = await chrome.tabs.get(activeInfo.tabId);
    await handleActiveTab(tab, "tab_active");
  } catch (_err) {
    // Tab or window may have closed before query resolved
  }
});

chrome.tabs.onUpdated.addListener(async (tabId, changeInfo, tab) => {
  if (!tab.active) return;
  if (changeInfo.status === "complete" || changeInfo.url) {
    await handleActiveTab(tab, "navigation");
  }
});

chrome.tabs.onRemoved.addListener(async (tabId) => {
  if (stateMachine.current && stateMachine.current.tab_id === tabId) {
    const closed = stateMachine.activateTab(null);
    if (closed && closed.duration_seconds > 0) {
      await sendOrQueue(closed);
    }
  }
});

chrome.windows.onFocusChanged.addListener(async (windowId) => {
  const focused = windowId !== chrome.windows.WINDOW_ID_NONE;
  const blurEvent = stateMachine.setWindowFocus(focused);
  if (blurEvent && blurEvent.duration_seconds > 0) {
    await sendOrQueue(blurEvent);
  }
  if (focused) {
    try {
      const [activeTab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (activeTab) await handleActiveTab(activeTab, "window_focus");
    } catch (_err) {
      // Ignore transient query errors
    }
  }
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || !msg.type) return false;

  if (msg.type === "DPC_GET_STATE") {
    getSettings().then(async (s) => {
      let online = s.backendOnline;
      try {
        const resp = await fetch(`${s.apiBase}/health`);
        online = resp.ok;
        if (online && s.offlineQueue.length > 0) {
          const drained = await flushQueue(s.offlineQueue, s.apiBase, s.localToken);
          s.offlineQueue = drained.remaining;
          await chrome.storage.local.set({ offlineQueue: drained.remaining });
        }
        await chrome.storage.local.set({ backendOnline: online });
      } catch (_err) {
        online = false;
        await chrome.storage.local.set({ backendOnline: false });
      }
      sendResponse({
        monitoringEnabled: s.monitoringEnabled,
        backendOnline: online,
        queuedCount: s.offlineQueue.length,
        lastEvent: s.lastEvent,
        excludedDomains: s.excludedDomains,
      });
    });
    return true;
  }

  if (msg.type === "DPC_SET_ENABLED") {
    chrome.storage.local.set({ monitoringEnabled: Boolean(msg.enabled) }).then(() => {
      sendResponse({ ok: true, monitoringEnabled: Boolean(msg.enabled) });
    });
    return true;
  }

  if (msg.type === "DPC_UPDATE_EXCLUDED") {
    const clean = Array.from(
      new Set((msg.domains || []).map((d) => String(d).trim().toLowerCase()).filter(Boolean))
    );
    chrome.storage.local.set({ excludedDomains: clean }).then(() => {
      sendResponse({ ok: true, excludedDomains: clean });
    });
    return true;
  }

  return false;
});
