(function () {
  "use strict";

  function fmt(sec) {
    const s = Math.max(0, Math.round(sec || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    if (h > 0) return `${h}h ${m}m`;
    if (m > 0) return `${m}m`;
    return `${s}s`;
  }
  function esc(t) {
    return String(t || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  async function getJson(url, opts) {
    const r = await fetch(url, opts);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return r.json();
  }

  function renderBars(el, entries) {
    if (!entries.length) {
      el.innerHTML = `<p class="muted small">No active sessions today yet.</p>`;
      return;
    }
    const maxV = Math.max(1, ...entries.map((e) => e[1]));
    el.innerHTML = entries
      .map(
        ([k, v]) => `
        <div class="bar-row">
          <div class="bar-meta"><span>${esc(k.replace(/_/g, " "))}</span><span class="muted">${fmt(v)}</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.round((v / maxV) * 100)}%"></div></div>
        </div>`
      )
      .join("");
  }

  function renderTrend(days) {
    const el = document.getElementById("trendChart");
    const maxS = Math.max(60, ...days.map((d) => d.total_seconds));
    el.innerHTML = days
      .map(
        (d) => `
        <div class="trend-col" title="${d.date}: ${fmt(d.total_seconds)}">
          <div class="bar-stack">
            <div class="seg-prod" style="height:${Math.round((d.productive_seconds / maxS) * 100)}%"></div>
            <div class="seg-rev" style="height:${Math.round((d.needs_review_seconds / maxS) * 100)}%"></div>
            <div class="seg-unprod" style="height:${Math.round((d.unproductive_seconds / maxS) * 100)}%"></div>
          </div>
          <span class="muted small">${d.date.slice(5)}</span>
        </div>`
      )
      .join("");
  }

  async function sendReview(sid, label) {
    await getJson("/api/v1/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sid, personal_productivity: label, reason: "Reviewed on dashboard" }),
    });
    loadAll();
  }

  function renderQueue(items) {
    document.getElementById("queueCount").textContent = `${items.length} pending`;
    const el = document.getElementById("reviewQueue");
    if (!items.length) {
      el.innerHTML = `<p class="muted small">All caught up.</p>`;
      return;
    }
    el.innerHTML = items
      .map(
        (s) => `
        <div class="queue-item">
          <div><div class="small">${esc(s.domain || s.app_name)} — ${esc(s.window_title || s.page_title || "(no title)")}</div><div class="muted small">${fmt(s.active_seconds)} • ${esc(s.app_category)}</div></div>
          <div class="actions">
            <button class="btn btn-good" data-sid="${esc(s.session_id)}" data-label="productive">Prod</button>
            <button class="btn btn-bad" data-sid="${esc(s.session_id)}" data-label="unproductive">Unprod</button>
          </div>
        </div>`
      )
      .join("");
    el.querySelectorAll("button[data-sid]").forEach((b) =>
      b.addEventListener("click", () => sendReview(b.getAttribute("data-sid"), b.getAttribute("data-label")))
    );
  }

  async function loadAll() {
    try {
      const [status, daily, weekly, rq, sess] = await Promise.all([
        getJson("/api/v1/models/status"),
        getJson("/api/v1/analytics/daily"),
        getJson("/api/v1/analytics/weekly?days=7"),
        getJson("/api/v1/feedback/review-queue?limit=20"),
        getJson("/api/v1/activity/sessions?limit=20"),
      ]);
      const gv = status.desktop_general_model?.active_version || "offline";
      const pv = status.desktop_personal_model?.active_version || "none";
      document.getElementById("modelPill").textContent = `General: ${gv} • Personal: ${pv}`;

      document.getElementById("kpiActive").textContent = fmt(daily.total_active_seconds);
      document.getElementById("kpiPct").textContent = `${daily.productive_percentage}% productive`;
      document.getElementById("kpiProd").textContent = fmt(daily.productive_seconds);
      document.getElementById("kpiUnprod").textContent = `${fmt(daily.unproductive_seconds)} unproductive`;
      document.getElementById("kpiDesktop").textContent = fmt(daily.desktop_seconds);
      document.getElementById("kpiExcluded").textContent = `${fmt(daily.excluded_seconds)} excluded/idle`;
      document.getElementById("kpiBrowser").textContent = fmt(daily.browser_seconds);
      document.getElementById("kpiReview").textContent = `${fmt(daily.needs_review_seconds)} needs review`;

      document.getElementById("weeklySummary").textContent = `${fmt(weekly.total_active_seconds)} • ${weekly.productive_percentage}% productive`;
      renderTrend(weekly.daily_trend || []);
      document.getElementById("avgConf").textContent =
        daily.average_confidence !== null ? `Avg conf: ${Math.round(daily.average_confidence * 100)}%` : "Avg conf: —";
      renderBars(document.getElementById("categoryBars"), Object.entries(daily.category_seconds || {}));
      renderQueue(rq.items || []);

      document.getElementById("sessCount").textContent = `${sess.total || 0} total`;
      const body = document.getElementById("sessionBody");
      body.innerHTML = (sess.items || [])
        .map(
          (s) => `
          <tr>
            <td>${esc(s.domain || s.app_name)}</td>
            <td>${esc(s.page_title || s.window_title || "—")}</td>
            <td class="muted small">${esc(s.domain_category || s.app_category || "—")}</td>
            <td>${fmt(s.active_seconds)}</td>
            <td class="muted small">${esc(s.start_time)}</td>
          </tr>`
        )
        .join("") || `<tr><td colspan="5" class="muted">No sessions recorded yet.</td></tr>`;
    } catch (e) {
      document.getElementById("modelPill").textContent = `Error: ${e.message}`;
    }
  }

  document.getElementById("refreshBtn").addEventListener("click", loadAll);
  loadAll();
})();
