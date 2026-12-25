(function () {
  "use strict";

  const PRESETS = [
    { label: "VS Code: Coding", app: "Visual Studio Code", proc: "Code.exe", title: "features.py - ml-pipeline - Visual Studio Code", domain: "", path: "" },
    { label: "VS Code: Color Themes", app: "Visual Studio Code", proc: "Code.exe", title: "Extensions Marketplace: Color Themes - Visual Studio Code", domain: "", path: "" },
    { label: "Chrome: PyTorch Docs", app: "Google Chrome", proc: "chrome.exe", title: "Linear Layers — PyTorch Documentation", domain: "pytorch.org", path: "/docs/stable/generated.html" },
    { label: "Chrome: Netflix", app: "Google Chrome", proc: "chrome.exe", title: "Watch Episode 5 - Netflix", domain: "netflix.com", path: "/watch/123" },
    { label: "Notion: DSA Notes", app: "Notion", proc: "Notion.exe", title: "DSA Lecture Notes - Week 4", domain: "", path: "" },
    { label: "Notion: Idle Page", app: "Notion", proc: "Notion.exe", title: "New Page - Idle Dashboard", domain: "", path: "" },
    { label: "Brave: Music", app: "Brave", proc: "brave.exe", title: "Bollywood Hits Playlist - YouTube Music", domain: "music.youtube.com", path: "/watch" },
  ];

  function esc(t) {
    return String(t || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  async function classify() {
    const msg = document.getElementById("demoMsg");
    msg.textContent = "Classifying...";
    try {
      const resp = await fetch("/api/v1/activity/classify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          app_name: document.getElementById("appName").value.trim(),
          process_name: document.getElementById("procName").value.trim() || null,
          window_title: document.getElementById("winTitle").value.trim(),
          domain: document.getElementById("domainInput").value.trim() || null,
          url_path: document.getElementById("pathInput").value.trim() || null,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);

      document.getElementById("resultCard").classList.remove("hidden");
      document.getElementById("resClass").textContent = data.activity_class.replace(/_/g, " ");
      document.getElementById("resConf").textContent = `${Math.round(data.activity_confidence * 100)}% activity confidence`;

      const topProbs = Object.entries(data.class_probabilities || {})
        .sort((a, b) => b[1] - a[1])
        .slice(0, 5);
      document.getElementById("probBars").innerHTML = topProbs
        .map(
          ([k, v]) => `
          <div class="bar-row">
            <div class="bar-meta"><span>${esc(k.replace(/_/g, " "))}</span><span class="muted">${(v * 100).toFixed(1)}%</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:${Math.round(v * 100)}%"></div></div>
          </div>`
        )
        .join("");

      const d = data.personal_productivity;
      const dEl = document.getElementById("resDecision");
      dEl.textContent = d.toUpperCase().replace(/_/g, " ");
      dEl.className = "decision-big " + (d === "productive" ? "text-good" : d === "unproductive" ? "text-bad" : "text-warn");
      document.getElementById("resReason").textContent = data.decision_reason || "";
      document.getElementById("resSource").textContent = `Source: ${data.decision_source} • Model: ${data.model_version}`;
      document.getElementById("rawJson").textContent = JSON.stringify(data, null, 2);
      msg.textContent = "Done";
    } catch (e) {
      msg.textContent = `Error: ${e.message}`;
    }
  }

  const chipRow = document.getElementById("presetChips");
  chipRow.innerHTML = PRESETS.map((p, i) => `<button type="button" class="chip" data-i="${i}">${esc(p.label)}</button>`).join("");
  chipRow.querySelectorAll("button[data-i]").forEach((btn) =>
    btn.addEventListener("click", () => {
      const p = PRESETS[Number(btn.getAttribute("data-i"))];
      document.getElementById("appName").value = p.app;
      document.getElementById("procName").value = p.proc;
      document.getElementById("winTitle").value = p.title;
      document.getElementById("domainInput").value = p.domain;
      document.getElementById("pathInput").value = p.path;
      classify();
    })
  );

  document.getElementById("demoForm").addEventListener("submit", (e) => {
    e.preventDefault();
    classify();
  });

  fetch("/api/v1/models/status")
    .then((r) => r.json())
    .then((s) => {
      document.getElementById("demoPill").textContent = `${s.desktop_general_model?.active_version || "offline"} (bootstrap baseline)`;
    })
    .catch(() => {
      document.getElementById("demoPill").textContent = "API Offline";
    });
})();
