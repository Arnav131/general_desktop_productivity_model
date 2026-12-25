(function () {
  "use strict";

  const toggleEl = document.getElementById("monitorToggle");
  const apiBadge = document.getElementById("apiBadge");
  const queueText = document.getElementById("queueText");
  const lastDomain = document.getElementById("lastDomain");
  const lastPath = document.getElementById("lastPath");
  const lastTime = document.getElementById("lastTime");
  const excludeForm = document.getElementById("excludeForm");
  const excludeInput = document.getElementById("excludeInput");
  const excludeList = document.getElementById("excludeList");

  let excludedDomains = [];

  function renderExclusions() {
    excludeList.innerHTML = "";
    excludedDomains.forEach((domain) => {
      const li = document.createElement("li");
      li.className = "exclude-item";
      const span = document.createElement("span");
      span.textContent = domain;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-remove";
      btn.textContent = "×";
      btn.addEventListener("click", () => {
        excludedDomains = excludedDomains.filter((d) => d !== domain);
        chrome.runtime.sendMessage(
          { type: "DPC_UPDATE_EXCLUDED", domains: excludedDomains },
          renderExclusions
        );
      });
      li.appendChild(span);
      li.appendChild(btn);
      excludeList.appendChild(li);
    });
  }

  function loadState() {
    chrome.runtime.sendMessage({ type: "DPC_GET_STATE" }, (resp) => {
      if (!resp) return;
      toggleEl.checked = Boolean(resp.monitoringEnabled);
      apiBadge.textContent = resp.backendOnline ? "API Online" : "API Offline (Queued)";
      apiBadge.className = `badge ${resp.backendOnline ? "badge-good" : "badge-warn"}`;
      queueText.textContent = resp.queuedCount > 0 ? `${resp.queuedCount} queued` : "";

      if (resp.lastEvent) {
        if (resp.lastEvent.event_type === "excluded_domain") {
          lastDomain.textContent = "Excluded Domain";
          lastPath.textContent = "Metadata redacted";
        } else {
          lastDomain.textContent = resp.lastEvent.domain || "—";
          lastPath.textContent = resp.lastEvent.url_path || "/";
        }
        lastTime.textContent = resp.lastEvent.timestamp || "";
      }

      excludedDomains = Array.isArray(resp.excludedDomains) ? resp.excludedDomains : [];
      renderExclusions();
    });
  }

  toggleEl.addEventListener("change", () => {
    chrome.runtime.sendMessage({ type: "DPC_SET_ENABLED", enabled: toggleEl.checked });
  });

  excludeForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const val = excludeInput.value.trim().toLowerCase().replace(/^www\./, "");
    if (!val || excludedDomains.includes(val)) return;
    excludedDomains.push(val);
    excludeInput.value = "";
    chrome.runtime.sendMessage(
      { type: "DPC_UPDATE_EXCLUDED", domains: excludedDomains },
      renderExclusions
    );
  });

  loadState();
})();
