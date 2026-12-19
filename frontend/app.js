/* ==========================================================================
   Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
   Shared API Client, Dark-Mode Plotly Helpers & Reusable UI Components (`app.js`)
   ========================================================================== */

const WATCHDOG_STATE = {
  activeTab: "tab1",
  briefCache: null,
  lakehouseCache: null,
};

const PALETTE = [
  "#38bdf8", // Cyan
  "#10b981", // Emerald
  "#f59e0b", // Amber
  "#f43f5e", // Rose
  "#a78bfa", // Violet
  "#fb923c", // Orange
  "#2dd4bf", // Teal
  "#e879f9", // Fuchsia
  "#60a5fa", // Blue
  "#facc15", // Yellow
];

async function apiGet(path) {
  const res = await fetch(path);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err && err.detail) msg = err.detail;
    } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

async function apiPost(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err && err.detail) msg = err.detail;
    } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

function escapeHtml(val) {
  if (val === null || val === undefined) return "—";
  return String(val)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function darkPlotlyLayout(overrides = {}) {
  return Object.assign(
    {
      paper_bgcolor: "rgba(15, 23, 42, 0)",
      plot_bgcolor: "rgba(7, 11, 20, 0.55)",
      font: { family: "Inter, sans-serif", color: "#cbd5e1", size: 12 },
      margin: { l: 56, r: 24, t: 38, b: 46 },
      xaxis: {
        gridcolor: "rgba(51, 65, 85, 0.45)",
        zerolinecolor: "rgba(100, 116, 139, 0.5)",
        tickfont: { color: "#94a3b8" },
      },
      yaxis: {
        gridcolor: "rgba(51, 65, 85, 0.45)",
        zerolinecolor: "rgba(100, 116, 139, 0.5)",
        tickfont: { color: "#94a3b8" },
      },
      legend: {
        orientation: "h",
        yanchor: "bottom",
        y: 1.02,
        xanchor: "left",
        x: 0,
        font: { size: 11, color: "#cbd5e1" },
      },
      hovermode: "x unified",
      hoverlabel: {
        bgcolor: "#0f172a",
        bordercolor: "#38bdf8",
        font: { family: "Inter, sans-serif", color: "#f8fafc", size: 12 },
      },
    },
    overrides
  );
}

const PLOTLY_CONFIG = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["lasso2d", "select2d"],
};

function renderRecruiterNotes(notes) {
  if (!notes) return "";
  const fc = notes.finance_context || "";
  const ds = notes.ds_methodology || "";
  const ki = notes.key_insight || "";
  if (!fc && !ds && !ki) return "";
  return `
    <div class="recruiter-grid">
      ${fc ? `<div class="recruiter-box"><div class="r-head">1. Domain &amp; Macro Context</div><div>${escapeHtml(fc)}</div></div>` : ""}
      ${ds ? `<div class="recruiter-box"><div class="r-head">2. Data Science &amp; Anti-Leakage Rigor</div><div>${escapeHtml(ds)}</div></div>` : ""}
      ${ki ? `<div class="recruiter-box insight"><div class="r-head">3. Key Empirical Takeaway</div><div>${escapeHtml(ki)}</div></div>` : ""}
    </div>
  `;
}

function renderGraphSummary(text) {
  if (!text) return "";
  return `<div class="summary-callout"><strong>&#128202; Graph Summary / Key Takeaway:</strong> ${escapeHtml(text)}</div>`;
}

function renderTableSummary(text) {
  if (!text) return "";
  return `<div class="summary-callout table-sum"><strong>&#128203; Table Summary:</strong> ${escapeHtml(text)}</div>`;
}

function formatCell(colName, val) {
  if (val === null || val === undefined || val === "") return '<span style="color:#64748b">—</span>';
  const col = colName.toLowerCase();

  // Status / Traffic Light / Regime Badges
  if (typeof val === "string") {
    const up = val.toUpperCase();
    if (up.includes("OUT OF CONTROL") || up.includes("RED") || up.includes("STRESSED") || up.includes("CRISIS") || up.includes("BEARISH") || up.includes("SEVERE")) {
      return `<span class="badge badge-red">${escapeHtml(val)}</span>`;
    }
    if (up.includes("AMBER") || up.includes("WATCH") || up.includes("CAUTION") || up.includes("ELEVATED") || up.includes("HIGH (5")) {
      return `<span class="badge badge-amber">${escapeHtml(val)}</span>`;
    }
    if (up.includes("IN CONTROL") || up.includes("GREEN") || up.includes("CALM") || up.includes("PASS") || up.includes("UPTREND") || up.includes("BULLISH") || up.includes("KEPT")) {
      return `<span class="badge badge-green">${escapeHtml(val)}</span>`;
    }
    if (up.includes("DOWNTREND") || up.includes("UNRECOVERED")) {
      return `<span class="badge badge-red">${escapeHtml(val)}</span>`;
    }
    return escapeHtml(val);
  }

  // Signed Return / BPS / Cushion Coloring
  if (typeof val === "number") {
    const isSignedMetric =
      col.includes("ret") ||
      col.includes("cagr") ||
      col.includes("bps") ||
      col.includes("cushion") ||
      col.includes("spread") ||
      col.includes("net_spillover") ||
      col.includes("gain") ||
      col.includes("saved");
    if (isSignedMetric) {
      const cls = val > 0 ? "val-pos" : val < 0 ? "val-neg" : "";
      const prefix = val > 0 ? "+" : "";
      return `<span class="mono ${cls}">${prefix}${val.toLocaleString()}</span>`;
    }
    if (col.includes("dd") || col.includes("var")) {
      const cls = val < -15 ? "val-neg" : val < 0 ? "val-warn" : "val-pos";
      return `<span class="mono ${cls}">${val.toLocaleString()}</span>`;
    }
    return `<span class="mono">${val.toLocaleString()}</span>`;
  }
  return escapeHtml(val);
}

function renderDataTable(rows, columns = null, maxRows = 60) {
  if (!rows || rows.length === 0) {
    return '<div class="loader-box">No records available for this selection.</div>';
  }
  const cols = columns || Object.keys(rows[0]);
  const slice = rows.slice(0, maxRows);
  const thead = cols.map((c) => `<th>${escapeHtml(c.replace(/_/g, " "))}</th>`).join("");
  const tbody = slice
    .map((r) => {
      const tds = cols.map((c) => `<td>${formatCell(c, r[c])}</td>`).join("");
      return `<tr>${tds}</tr>`;
    })
    .join("");
  return `<div class="table-wrap"><table class="quant-table"><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table></div>`;
}

function renderLoader(msg = "Loading quantitative analytics...") {
  return `<div class="loader-box"><div class="spinner"></div><div>${escapeHtml(msg)}</div></div>`;
}

function renderError(err) {
  return `<div class="card" style="border-color:rgba(244,63,94,0.5)"><strong style="color:#fda4af">Module Error:</strong> ${escapeHtml(err.message || err)}</div>`;
}

async function hydrateTopHeader() {
  try {
    const [lh, brief] = await Promise.all([
      apiGet("/api/meta/lakehouse-health"),
      apiGet("/api/models/unified-watchdog-brief"),
    ]);
    WATCHDOG_STATE.lakehouseCache = lh;
    WATCHDOG_STATE.briefCache = brief;

    const lhPill = document.getElementById("hdr-lakehouse-pill");
    if (lhPill) {
      lhPill.textContent = `DuckDB: ${lh.asset_count} Assets · ${lh.date_end}`;
    }

    const wPill = document.getElementById("hdr-watchdog-pill");
    const wText = document.getElementById("hdr-watchdog-text");
    if (wPill && wText && brief) {
      const score = brief.composite_turmoil_score;
      const verdict = brief.traffic_light_verdict || "";
      wPill.className = "pill " + (score >= 60 ? "pill-red" : score >= 35 ? "pill-amber" : "pill-green");
      wText.textContent = `Global Turmoil: ${score}/100 (${verdict.split(":")[0]})`;
    }
  } catch (e) {
    console.warn("Header hydration notice:", e);
  }
}

function switchTab(tabId) {
  WATCHDOG_STATE.activeTab = tabId;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-tab") === tabId);
  });

  const vp = document.getElementById("app-viewport");
  if (!vp) return;

  if (tabId === "tab1" && typeof renderTab1Pulse === "function") {
    renderTab1Pulse(vp);
  } else if (tabId === "tab2" && typeof renderTab2Contagion === "function") {
    renderTab2Contagion(vp);
  } else if (tabId === "tab3" && typeof renderTab3Models === "function") {
    renderTab3Models(vp);
  } else if (tabId === "tab4" && typeof renderTab4Control === "function") {
    renderTab4Control(vp);
  } else {
    vp.innerHTML = renderLoader(`Loading ${tabId}...`);
  }
}

window.addEventListener("DOMContentLoaded", () => {
  hydrateTopHeader();
  switchTab("tab1");
});