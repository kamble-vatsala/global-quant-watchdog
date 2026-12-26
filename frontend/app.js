/* ==========================================================================
   Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
   Shared API Client, Dark-Mode Plotly Helpers & Reusable UI Components (`app.js`)
   ========================================================================== */

const WATCHDOG_STATE = {
  activeTab: "tab1",
  briefCache: null,
  lakehouseCache: null,
  healthCache: null,
};

// High-contrast, visually distinct 10-color palette (eliminates Emerald/Teal & Amber/Orange collisions)
const PALETTE = [
  "#38bdf8", // Sky Blue
  "#f43f5e", // Crimson Rose
  "#10b981", // Emerald Green
  "#facc15", // Bright Gold
  "#a855f7", // Vivid Purple
  "#fb923c", // Warm Orange
  "#e2e8f0", // Crisp Silver-White
  "#ec4899", // Hot Magenta
  "#84cc16", // Lime
  "#60a5fa", // Steel Blue
];

// Human-readable column titles (replaces raw SQL snake_case headers cleanly across all tables)
const HUMAN_COL_LABELS = {
  AssetName: "Asset",
  ReturnBasis: "Return Basis",
  LatestDate: "As-Of Date",
  LatestClose: "Close",
  LatestLevel: "Level",
  Ret_1D_Pct: "1D %",
  Ret_5D_Pct: "5D %",
  Ret_10D_Pct: "10D %",
  Ret_1M_Pct: "1M %",
  Ret_3M_Pct: "3M %",
  Ret_6M_Pct: "6M %",
  Ret_YTD_Pct: "YTD %",
  CAGR_1Y_Pct: "1Y %",
  CAGR_3Y_Pct: "3Y CAGR",
  CAGR_5Y_Pct: "5Y CAGR",
  CAGR_10Y_Pct: "10Y CAGR",
  CAGR_Full_Pct: "Full CAGR",
  AnnVol_Pct: "Ann. Vol %",
  MaxDD_Pct: "Max DD %",
  CurrentDD_Pct: "Curr. DD %",
  Dist_SMA200_Pct: "vs 200D SMA",
  TrendState: "200D Trend",
  Move_1D: "1D Move",
  Move_1M: "1M Move",
  Move_YTD: "YTD Move",
  HistPct_2015_26: "2015+ Pct",
  Pct_252D: "1Y Pct",
  ZScore_252D: "252D Z-Score",
  StressState: "Status",
  CrashDay_Mean_bps: "Crash Mean (bps)",
  Crash_Beta_vs_SP500: "Crash Beta",
  CrashDay_WinRate_Pct: "Crash Win %",
  HighVIX_Mean_bps: "VIX>=25 (bps)",
  Corr_With_SP500_Calm: "Calm Corr",
  Corr_With_SP500_Crash: "Crash Corr",
  AvgAbsOvernight_Pct: "Avg |Overnight| %",
  AvgAbsIntraday_Pct: "Avg |Intraday| %",
  OvernightShare_Pct: "Overnight Share %",
  Outbound_DeltaR2_Sum: "Gross Outbound ΔR²",
  Inbound_DeltaR2_Sum: "Inbound ΔR²",
  Net_Spillover_Score: "Net Spillover",
  Strong_Edges_Out: "Strong Out",
  Strong_Edges_In: "Strong In",
  Mean_Outbound_FStat: "Mean Out F-Stat",
  Sig_Out_Edges: "Sig Out (p<1%)",
  Global_Role: "Role",
  Cpk_2PctLane: "Cpk (±2% Lane)",
  Downside_Shock_DPMO: "Shock DPMO",
  LCL_3Sigma_Pct: "Lower Limit (-3σ)",
  UCL_3Sigma_Pct: "Upper Limit (+3σ)",
  Total_OneWay_Trades: "Trades",
  Total_RoundTrips: "Round-Trips",
  Total_Whipsaw_Defects: "Whipsaws (<=20D)",
  Avg_Whipsaw_RoundTrip_Pct: "Whipsaw %",
  Avg_Whipsaw_DPMO: "Whipsaw DPMO",
  Avg_Slippage_COPQ_bps_yr: "Slippage COPQ (bps/yr)",
  Avg_Net_CAGR_Pct: "Net CAGR %",
  Avg_Net_MaxDD_Pct: "Net Max DD %",
  Avg_Net_Sharpe: "Net Sharpe",
  Avg_Net_Sortino: "Net Sortino",
  Whipsaw_Defects: "Whipsaws (<=20D)",
};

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

// Keeps Key Empirical Takeaway visible immediately; tucks deep Domain/DS context into a clean 1-click drawer
function renderRecruiterNotes(notes) {
  if (!notes) return "";
  const fc = notes.finance_context || "";
  const ds = notes.ds_methodology || "";
  const ki = notes.key_insight || "";
  if (!fc && !ds && !ki) return "";

  const takeawayHtml = ki
    ? `<div class="takeaway-banner"><strong>Key Finding:</strong> ${escapeHtml(ki)}</div>`
    : "";

  const drawerHtml =
    fc || ds
      ? `
    <details class="method-drawer">
      <summary>&#9656; Show Domain Context &amp; Data Science Methodology</summary>
      <div class="method-drawer-body">
        ${fc ? `<div class="recruiter-box"><div class="r-head">Domain &amp; Macro Context</div><div>${escapeHtml(fc)}</div></div>` : ""}
        ${ds ? `<div class="recruiter-box"><div class="r-head">Methodology &amp; Validation Notes</div><div>${escapeHtml(ds)}</div></div>` : ""}
      </div>
    </details>
  `
      : "";

  return takeawayHtml + drawerHtml;
}

function renderGraphSummary(text) {
  if (!text) return "";
  return `<div class="summary-callout"><strong>&#128202; Graph Summary / Key Takeaway:</strong> ${escapeHtml(text)}</div>`;
}

function renderTableSummary(text) {
  if (!text) return "";
  return `<div class="summary-callout table-sum"><strong>&#128203; Table Summary:</strong> ${escapeHtml(text)}</div>`;
}

function formatNumberClean(colName, rawVal) {
  const val = Object.is(rawVal, -0) || rawVal === 0 ? 0 : rawVal;
  const col = colName.toLowerCase();
  const isIntCol =
    Number.isInteger(val) &&
    (col.includes("count") ||
      col.includes("obs") ||
      col.includes("days") ||
      col.includes("sessions") ||
      col.includes("trades") ||
      col.includes("trips") ||
      col.includes("defects") ||
      col.includes("edges") ||
      col.includes("breach") ||
      col.includes("year") ||
      col.includes("rank") ||
      col.includes("order") ||
      col.includes("month"));
  if (isIntCol) return val.toLocaleString();
  const isThreeDec = col.includes("corr") || col.includes("beta") && !col.includes("crash_beta");
  const isOneDec = col.includes("bps") || col.includes("pct_252") || col.includes("histpct") || col.includes("dpmo") || col.includes("avgabsovernight") || col.includes("avgabsintraday") || col.includes("overnightshare");
  const digits = isThreeDec ? 3 : isOneDec ? 1 : 2;
  return val.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function formatCell(colName, val) {
  if (val === null || val === undefined || val === "") return '<span style="color:#64748b">—</span>';
  const col = colName.toLowerCase();

  // Status / Traffic Light / Regime Badges (check positive safe-haven labels BEFORE generic 'CRISIS' keyword!)
  if (typeof val === "string") {
    const up = val.toUpperCase();
    if (
      up.includes("TRUE CRISIS SAFE HAVEN") ||
      up.includes("DEFENSIVE EQUITY") ||
      up.includes("IN CONTROL") ||
      up.includes("GREEN") ||
      up.includes("CALM") ||
      up.includes("NORMAL") ||
      up.includes("PASS") ||
      up.includes("UPTREND") ||
      up.includes("BULLISH") ||
      up.includes("KEPT") ||
      up.includes("COMPLETE")
    ) {
      return `<span class="badge badge-green">${escapeHtml(val)}</span>`;
    }
    if (
      up.includes("PARTIAL CUSHION") ||
      up.includes("LOWER-BETA") ||
      up.includes("AMBER") ||
      up.includes("WATCH") ||
      up.includes("CAUTION") ||
      up.includes("ELEVATED") ||
      up.includes("HIGH (5") ||
      up.includes("MARKET-LIKE") ||
      up.includes("LOW-N")
    ) {
      return `<span class="badge badge-amber">${escapeHtml(val)}</span>`;
    }
    if (
      up.includes("OUT OF CONTROL") ||
      up.includes("RED") ||
      up.includes("STRESS (") ||
      up.includes("STRESSED") ||
      up.includes("CRISIS") ||
      up.includes("BEARISH") ||
      up.includes("SEVERE") ||
      up.includes("DOWNTREND") ||
      up.includes("UNRECOVERED") ||
      up.includes("HIGH-BETA")
    ) {
      return `<span class="badge badge-red">${escapeHtml(val)}</span>`;
    }
    return escapeHtml(val);
  }

  // Signed Return / BPS / Cushion Coloring (eliminates -0 and aligns decimal precision)
  if (typeof val === "number") {
    const clean = Object.is(val, -0) || val === 0 ? 0 : val;
    const formatted = formatNumberClean(colName, clean);
    const isSignedMetric =
      col.includes("ret") ||
      col.includes("cagr") ||
      col.includes("bps") ||
      col.includes("cushion") ||
      col.includes("spread") ||
      col.includes("net_spillover") ||
      col.includes("gain") ||
      col.includes("saved") ||
      col.includes("zscore");
    if (isSignedMetric) {
      const cls = clean > 0 ? "val-pos" : clean < 0 ? "val-neg" : "";
      const prefix = clean > 0 ? "+" : "";
      return `<span class="mono ${cls}">${prefix}${formatted}</span>`;
    }
    if (col.includes("dd") || col.includes("var")) {
      const cls = clean < -15 ? "val-neg" : clean < 0 ? "val-warn" : "val-pos";
      return `<span class="mono ${cls}">${formatted}</span>`;
    }
    return `<span class="mono">${formatted}</span>`;
  }
  return escapeHtml(val);
}

function renderDataTable(rows, columns = null, maxRows = 60) {
  if (!rows || rows.length === 0) {
    return '<div class="loader-box">No records available for this selection.</div>';
  }
  const cols = columns || Object.keys(rows[0]);
  const slice = rows.slice(0, maxRows);
  const thead = cols
    .map((c) => {
      const label = HUMAN_COL_LABELS[c] || c.replace(/_/g, " ");
      const tip = typeof COL_TOOLTIPS !== "undefined" ? COL_TOOLTIPS[c] : null;
      const content = tip && typeof renderTermTip === "function" ? renderTermTip(label, tip) : escapeHtml(label);
      return `<th>${content}</th>`;
    })
    .join("");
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
  return `
    <div class="card" style="border-color:rgba(244,63,94,0.5)">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
        <div>
          <strong style="color:#fda4af">Unable to load module data:</strong>
          <span>${escapeHtml(err && err.message ? err.message : err)}</span>
        </div>
        <button type="button" class="sub-pill active" onclick="switchTab(WATCHDOG_STATE.activeTab)">Retry &#8635;</button>
      </div>
    </div>
  `;
}

async function hydrateTopHeader() {
  try {
    const [health, lh, brief] = await Promise.all([
      apiGet("/api/health"),
      apiGet("/api/meta/lakehouse-health"),
      apiGet("/api/models/unified-watchdog-brief"),
    ]);
    WATCHDOG_STATE.healthCache = health;
    WATCHDOG_STATE.lakehouseCache = lh;
    WATCHDOG_STATE.briefCache = brief;

    const asOfDate = (health && health.latest_market_date) || (lh && lh.date_end) || "—";
    const lhPill = document.getElementById("hdr-lakehouse-pill");
    if (lhPill) {
      const refUtc = (health && health.last_refreshed_utc) ? health.last_refreshed_utc : "n/a";
      if (health && health.is_stale) {
        lhPill.className = "pill mono pill-stale";
        lhPill.textContent = `As-Of: ${asOfDate} (${health.data_age_days}d old)`;
        lhPill.title = `Last refreshed: ${refUtc}. Data is older than 4 calendar days — refresh pipeline to sync latest closes.`;
      } else {
        lhPill.className = "pill mono";
        lhPill.textContent = `EOD As-Of: ${asOfDate} · ${lh.asset_count} Assets`;
        lhPill.title = `Last successful pipeline refresh: ${refUtc}`;
      }
    }

    const wPill = document.getElementById("hdr-watchdog-pill");
    const wText = document.getElementById("hdr-watchdog-text");
    if (wPill && wText && brief) {
      const score = brief.composite_turmoil_score;
      const verdict = brief.traffic_light_verdict || "";
      wPill.className = "pill " + (score >= 60 ? "pill-red" : score >= 35 ? "pill-amber" : "pill-green");
      wText.textContent = `Global Turmoil: ${score}/100 (${verdict.split(":")[0]})`;

      const purposeEl = document.getElementById("exec-purpose-answer");
      if (purposeEl) {
        const india = brief.india_premarket_cue || {};
        const gapVal = india.implied_opengap_bps !== undefined ? `${india.implied_opengap_bps > 0 ? "+" : ""}${india.implied_opengap_bps} bps` : "—";
        const refShort = (health && health.last_refreshed_utc) ? ` · <span style="color:#94a3b8;font-size:0.82rem">Refreshed ${escapeHtml(health.last_refreshed_utc)}</span>` : "";
        const staleTag = health && health.is_stale ? ` · <span class="badge badge-amber">Stale: ${health.data_age_days}d old</span>` : "";
        purposeEl.innerHTML = `
          As of <strong>${escapeHtml(asOfDate)}</strong> (EOD): Global market stress reads
          <strong>${score}/100 (${escapeHtml(verdict.split(":")[0])})</strong> with VIX at <strong>${escapeHtml(brief.external_vix)}</strong>.
          For India's Nifty 50, prior-day global cues imply a 9:15 AM opening gap of <strong>${escapeHtml(gapVal)}</strong> (${escapeHtml(india.bias || "Neutral")})${refShort}${staleTag}.
        `;
      }
    }
  } catch (e) {
    console.warn("Header hydration notice:", e);
    const purposeEl = document.getElementById("exec-purpose-answer");
    if (purposeEl) {
      purposeEl.textContent = "Live summary temporarily unavailable — click any tab below or refresh to retry.";
    }
  }
}

function switchTab(tabId, subTarget = null) {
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
    if (subTarget && typeof _t3ActiveModel !== "undefined") {
      _t3ActiveModel = subTarget;
    }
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