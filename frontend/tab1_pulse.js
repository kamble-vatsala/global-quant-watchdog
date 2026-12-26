/* ==========================================================================
   Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
   Tab 1: Global Market Pulse & Macro Stress (`frontend/tab1_pulse.js`)
   v2.1: Granular EOD Windows (5D-ALL + Custom Dates), ReturnBasis, Honest CTQ Latency
   ========================================================================== */

let _t1Window = "1Y";
let _t1Layer = "Equity_Index";
let _t1StartDate = "";
let _t1EndDate = "";
let _t1CompactMode = true;
let _t1LastScRows = [];

const _T1_WINDOWS = ["5D", "10D", "1M", "3M", "6M", "YTD", "1Y", "3Y", "5Y", "ALL"];

const _T1_COMPACT_COLS = [
  "Ticker",
  "AssetName",
  "ReturnBasis",
  "LatestClose",
  "CAGR_1Y_Pct",
  "CAGR_Full_Pct",
  "Sharpe",
  "MaxDD_Pct",
  "TrendState",
];

const _T1_SCORECARD_COLS = [
  "Ticker",
  "AssetName",
  "Region",
  "ReturnBasis",
  "LatestClose",
  "Ret_1D_Pct",
  "Ret_5D_Pct",
  "Ret_10D_Pct",
  "Ret_1M_Pct",
  "Ret_YTD_Pct",
  "CAGR_1Y_Pct",
  "CAGR_5Y_Pct",
  "CAGR_Full_Pct",
  "AnnVol_Pct",
  "Sharpe",
  "Sortino",
  "MaxDD_Pct",
  "CurrentDD_Pct",
  "TrendState",
];

function _t1PickArray(obj, preferredKeys = [], predicate = null) {
  if (!obj || typeof obj !== "object") return [];
  for (const k of preferredKeys) {
    if (Array.isArray(obj[k]) && obj[k].length > 0) return obj[k];
  }
  for (const [k, v] of Object.entries(obj)) {
    if (k.startsWith("_") || k === "notes") continue;
    if (Array.isArray(v) && v.length > 0 && typeof v[0] === "object") {
      if (!predicate || predicate(v)) return v;
    }
  }
  return [];
}

function _t1PickCol(sampleRow, patterns, exclude = []) {
  if (!sampleRow) return null;
  const keys = Object.keys(sampleRow).filter((k) => !exclude.includes(k));
  for (const rx of patterns) {
    const found = keys.find((k) => rx.test(k));
    if (found) return found;
  }
  return null;
}

function _t1ScorecardSubtitle(layer) {
  if (layer === "Equity_Index") {
    return "Native Exchange Trading Days · Cash Indices = Price Return (DAX = Total Return) · Switch to Equity_ETF for dividend-adjusted comparisons · rf = 0.0%";
  }
  if (layer === "Macro_Gauge") {
    return "Native Trading Days · Levels/Yields (^VIX, ^TNX) shown as point/bp changes rather than equity returns";
  }
  return "Native Exchange Trading Days · Dividend/Split-Adjusted Total Return (Adj. Close) · rf = 0.0% · All-N Sortino";
}

function _t1BuildRaceUrl() {
  if (_t1StartDate || _t1EndDate) {
    const qs = new URLSearchParams();
    if (_t1StartDate) qs.set("start_date", _t1StartDate);
    if (_t1EndDate) qs.set("end_date", _t1EndDate);
    return `/api/analytics/a01/race?${qs.toString()}`;
  }
  return `/api/analytics/a01/race?window=${encodeURIComponent(_t1Window)}`;
}

async function renderTab1Pulse(container) {
  container.innerHTML = renderLoader("Loading Tab 1: Global Markets, Custom EOD Race & 6 Macro Stress Gauges...");

  try {
    const [scRes, raceRes, animRes, us23Res, macroRes] = await Promise.all([
      apiGet(`/api/analytics/a01/scorecard?layer=${encodeURIComponent(_t1Layer)}`),
      apiGet(_t1BuildRaceUrl()),
      apiGet("/api/analytics/a01/bubble-animation"),
      apiGet("/api/analytics/a01/us-23x5"),
      apiGet("/api/analytics/a02/macro-bundle?lookback_days=365&shock_threshold=0.05"),
    ]);

    const scRows = _t1PickArray(scRes, ["scorecard_df"]);
    _t1LastScRows = scRows;
    const raceRows = _t1PickArray(raceRes, ["race_df", "series_df", "curves_df", "timeline_df", "normalized_df"]);
    const animRows = _t1PickArray(animRes, ["frames_df", "animation_df", "annual_df", "bubble_df"]);
    const us23Rows = _t1PickArray(us23Res, ["summary_df", "microstructure_df", "comparison_df", "regime_df", "stats_df"]);

    const sd = macroRes.stress_dashboard || {};
    const gauges = _t1PickArray(sd, ["radar_df", "gauges_df", "snapshot_df", "scorecard_df", "summary_df"], (a) => a.length <= 20);
    const macroTl = _t1PickArray(sd, ["series_df", "timeline_df", "zscore_df", "history_df", "panel_df"], (a) => a.length > 20);
    const shRows = _t1PickArray(macroRes.safe_havens, ["haven_df", "scorecard_df", "havens_df", "audit_df", "summary_df"]);
    const btcRows = _t1PickArray(macroRes.btc_weekend, ["summary_df", "transmission_df", "impact_df", "monday_df", "scorecard_df"]);

    const topLeader = scRows[0] || {};
    const above200 = scRows.filter((r) => String(r.TrendState || "").startsWith("Above")).length;

    const statusCol = _t1PickCol(gauges[0], [/status|stress|regime|signal|alert/i]);
    const zColGauge = _t1PickCol(gauges[0], [/z.?score|z252/i]);
    const stressedGauges = gauges.filter((g) => {
      if (statusCol) {
        const s = String(g[statusCol] || "").toLowerCase();
        return !(s.includes("calm") || s.includes("normal") || s.includes("green"));
      }
      if (zColGauge && typeof g[zColGauge] === "number") return Math.abs(g[zColGauge]) >= 1.25;
      return false;
    }).length;

    // Honest max latency across all 5 Tab 1 endpoints (no vanity 0.07 ms cherry-picking)
    const latList = [scRes, raceRes, animRes, us23Res, macroRes]
      .map((r) => (r && r._meta && typeof r._meta.latency_ms === "number" ? r._meta.latency_ms : 0));
    const maxTab1Lat = Math.max(...latList).toFixed(2);
    const raceLat = raceRes._meta ? raceRes._meta.latency_ms : 0;
    const ctqTip = renderTermTip(
      "CTQ Target: < 250 ms",
      "Critical to Quality (Six Sigma): maximum acceptable warm API response time across all 5 Tab 1 endpoints."
    );

    const asOfMax = (WATCHDOG_STATE.healthCache && WATCHDOG_STATE.healthCache.latest_market_date) || "2026-12-31";
    const isCustomActive = Boolean(_t1StartDate || _t1EndDate);

    container.innerHTML = `
      <!-- KPI Summary Strip -->
      <div class="grid-kpi">
        <div class="kpi-box">
          <div class="kpi-label">Long-Term Leader (Full CAGR · ${escapeHtml(_t1Layer)})</div>
          <div class="kpi-val">${escapeHtml(topLeader.Ticker || "—")}</div>
          <div class="kpi-sub">2015+ CAGR: ${topLeader.CAGR_Full_Pct ?? "—"}% · Sharpe (rf=0%): ${topLeader.Sharpe ?? "—"}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">200-Day SMA Trend Breadth</div>
          <div class="kpi-val">${above200} / ${scRows.length}</div>
          <div class="kpi-sub">Latest close &ge; 200-day simple moving average</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Macro Gauges Elevated / Stressed</div>
          <div class="kpi-val">${stressedGauges} / ${gauges.length}</div>
          <div class="kpi-sub">VIX, DXY, US10Y, Gold, Brent Oil &amp; Bitcoin</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Slowest Tab 1 API Call</div>
          <div class="kpi-val mono">${maxTab1Lat} ms</div>
          <div class="kpi-sub">${ctqTip} · Max across 5 endpoints</div>
        </div>
      </div>

      <!-- SECTION 1: BASE-100 NORMALIZED GLOBAL PERFORMANCE RACE -->
      <div class="card">
        <div class="card-title-row">
          <div>
            <div class="card-title">1. Global Top-5 Markets Performance Race (Base = 100)</div>
            <span id="t1-race-meta" class="latency-tag">All 8 Equity Indices (incl. Shanghai 000001.SS) · Daily EOD Bars · /a01/race (${raceLat} ms)</span>
          </div>
          <div class="control-row" id="t1-win-controls">
            ${_T1_WINDOWS.map(
              (w) =>
                `<button class="sub-pill ${!isCustomActive && w === _t1Window ? "active" : ""}" onclick="updateT1RaceWindow('${w}')">${w}</button>`
            ).join("")}
          </div>
        </div>

        <!-- Custom EOD Date Range Picker -->
        <div class="date-range-bar">
          <span><strong>Custom EOD Date Range:</strong></span>
          <label for="t1-start-date">From</label>
          <input id="t1-start-date" class="date-input" type="date" min="2015-01-01" max="${escapeHtml(asOfMax)}" value="${escapeHtml(_t1StartDate)}" />
          <label for="t1-end-date">To</label>
          <input id="t1-end-date" class="date-input" type="date" min="2015-01-01" max="${escapeHtml(asOfMax)}" value="${escapeHtml(_t1EndDate)}" />
          <button type="button" class="sub-pill ${isCustomActive ? "active" : ""}" onclick="applyT1CustomRange()">Apply Dates</button>
          ${isCustomActive ? `<button type="button" class="sub-pill" onclick="resetT1CustomRange()">Reset</button>` : ""}
          <span style="margin-left:auto;font-size:0.75rem;color:#64748b">Daily EOD closing bars only (short windows &lt; 1Y are never annualized)</span>
        </div>

        ${renderRecruiterNotes(scRes.notes)}
        <div id="t1-race-chart" class="plot-box"></div>
        <div id="t1-race-summary">${renderGraphSummary(raceRes.notes && raceRes.notes.graph_summary)}</div>
      </div>

      <!-- SECTION 2: MULTI-HORIZON PERFORMANCE & DRAWDOWN SCORECARD -->
      <div class="card">
        <div class="card-title-row">
          <div>
            <div class="card-title">2. Global Multi-Horizon Return, Risk &amp; Drawdown Scorecard (2015–Present)</div>
            <span id="t1-scorecard-sub" class="latency-tag">${escapeHtml(_t1ScorecardSubtitle(_t1Layer))}</span>
          </div>
          <div class="control-row" id="t1-layer-controls">
            ${["Equity_Index", "Equity_ETF", "Macro_Gauge", "Sector_ETF", "Hedge_ETF", "Bellwether", "All"]
              .map(
                (lyr) =>
                  `<button class="sub-pill ${lyr === _t1Layer ? "active" : ""}" onclick="updateT1Layer('${lyr}')">${lyr}</button>`
              )
              .join("")}
          </div>
        </div>
        <div class="date-range-bar" style="justify-content:space-between;margin-top:4px;">
          <div class="control-row" id="t1-col-mode">
            <button type="button" class="sub-pill ${_t1CompactMode ? "active" : ""}" onclick="toggleT1ColMode(true)">Compact View (9 Cols)</button>
            <button type="button" class="sub-pill ${!_t1CompactMode ? "active" : ""}" onclick="toggleT1ColMode(false)">All Metrics (19 Cols)</button>
          </div>
          <span style="font-size:0.75rem;color:#94a3b8">Note: Multi-currency Sharpe/Sortino use rf = 0.0% (modestly higher by ~0.15–0.25 vs. USD cash rates on low-vol indices).</span>
        </div>
        <div id="t1-scorecard-table">
          ${renderDataTable(scRows, _t1CompactMode ? _T1_COMPACT_COLS : _T1_SCORECARD_COLS)}
        </div>
        <div id="t1-scorecard-summary">${renderTableSummary(scRes.notes && scRes.notes.table_summary)}</div>
      </div>

      <!-- SECTION 3: ANIMATED RISK-RETURN TRAJECTORY + US 23x5 MICROSTRUCTURE -->
      <div class="grid-2">
        <div class="card">
          <div class="card-title-row">
            <div class="card-title">3. Animated Annual Risk vs. Return Evolution (2015–Present)</div>
            <span class="badge badge-neutral">Press Play &#9654;</span>
          </div>
          <div id="t1-bubble-chart" class="plot-box"></div>
          ${renderGraphSummary(animRes.notes && animRes.notes.graph_summary)}
        </div>

        <div class="card">
          <div class="card-title-row">
            <div class="card-title">4. US 23&times;5 Extended-Hours Microstructure (Overnight vs. RTH)</div>
            <span class="badge badge-amber" title="Early observational sample (~11 post-Dec 6 sessions); insufficient statistical power for inference">Low-N Pilot (Not Stat. Sig.)</span>
          </div>
          ${renderDataTable(us23Rows)}
          ${renderTableSummary(us23Res.notes && us23Res.notes.table_summary)}
        </div>
      </div>

      <!-- SECTION 4: 6 MACRO STRESS GAUGES + SAFE HAVEN & BTC WEEKEND AUDIT -->
      <div class="card">
        <div class="card-title-row">
          <div>
            <div class="card-title">5. Six Global Macro Stress Gauges (Directional 252-Day Z-Score Radar)</div>
            <span class="latency-tag">VIX · DXY · US10Y · Gold · Brent Oil · Bitcoin — Directional +Spike vs. -Selloff</span>
          </div>
        </div>
        ${renderRecruiterNotes(sd.notes)}
        <div id="t1-macro-chart" class="plot-box"></div>
        ${renderGraphSummary(sd.notes && sd.notes.graph_summary)}
        <div style="margin-top:16px">
          ${renderDataTable(gauges)}
          ${renderTableSummary(sd.notes && sd.notes.table_summary)}
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-title-row">
            <div class="card-title">6. Safe-Haven &amp; Crash Beta Audit (Worst 5% S&amp;P 500 Days)</div>
          </div>
          ${renderDataTable(shRows)}
          ${renderTableSummary(macroRes.safe_havens && macroRes.safe_havens.notes && macroRes.safe_havens.notes.table_summary)}
        </div>

        <div class="card">
          <div class="card-title-row">
            <div class="card-title">7. 24/7 Sunday-Night Bitcoin Weekend Shock &rarr; Monday Global Gap</div>
          </div>
          ${renderDataTable(btcRows)}
          ${renderTableSummary(macroRes.btc_weekend && macroRes.btc_weekend.notes && macroRes.btc_weekend.notes.table_summary)}
        </div>
      </div>
    `;

    drawT1RaceChart(raceRows);
    drawT1BubbleAnimation(animRows);
    drawT1MacroZChart(macroTl);
  } catch (err) {
    container.innerHTML = renderError(err);
  }
}

function drawT1RaceChart(rows) {
  const el = document.getElementById("t1-race-chart");
  if (!el || !rows || !rows.length) {
    if (el) el.innerHTML = '<div class="loader-box">No EOD trading bars available in this date window.</div>';
    return;
  }

  const r0 = rows[0];
  const dateCol = _t1PickCol(r0, [/^tradedate$/i, /date/i]) || Object.keys(r0)[0];
  const tkCol = _t1PickCol(r0, [/^ticker$/i, /^symbol$/i]);
  let traces = [];

  if (tkCol) {
    const valCol =
      _t1PickCol(r0, [/indexed|base.?100|norm|rebased|wealth|value/i], [dateCol, tkCol]) ||
      Object.keys(r0).find((k) => k !== dateCol && k !== tkCol && typeof r0[k] === "number");
    const nameCol = _t1PickCol(r0, [/assetname|name|label/i], [dateCol, tkCol]);
    const byTk = {};
    rows.forEach((r) => {
      const tk = r[tkCol];
      if (!byTk[tk]) byTk[tk] = { name: nameCol && r[nameCol] ? `${r[nameCol]} (${tk})` : tk, x: [], y: [] };
      byTk[tk].x.push(r[dateCol]);
      byTk[tk].y.push(r[valCol]);
    });
    traces = Object.keys(byTk).map((tk, idx) => ({
      type: "scatter",
      mode: "lines",
      name: byTk[tk].name,
      x: byTk[tk].x,
      y: byTk[tk].y,
      line: { width: tk === "^NSEI" || tk === "^GSPC" ? 2.6 : 1.75, color: PALETTE[idx % PALETTE.length] },
    }));
  } else {
    const seriesCols = Object.keys(r0).filter((k) => k !== dateCol && typeof r0[k] === "number");
    traces = seriesCols.map((col, idx) => ({
      type: "scatter",
      mode: "lines",
      name: col,
      x: rows.map((r) => r[dateCol]),
      y: rows.map((r) => r[col]),
      line: { width: col.includes("NSEI") || col.includes("GSPC") ? 2.6 : 1.75, color: PALETTE[idx % PALETTE.length] },
    }));
  }

  Plotly.newPlot(
    el,
    traces,
    darkPlotlyLayout({
      yaxis: { title: "Indexed Wealth (Start = 100)", gridcolor: "rgba(51,65,85,0.45)" },
      shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 100, y1: 100, line: { color: "#64748b", dash: "dot", width: 1 } }],
    }),
    PLOTLY_CONFIG
  );
}

function drawT1BubbleAnimation(frameRows) {
  const el = document.getElementById("t1-bubble-chart");
  if (!el || !frameRows || !frameRows.length) return;

  const r0 = frameRows[0];
  const yrCol = _t1PickCol(r0, [/^year$/i, /yr/i]) || "Year";
  const xCol = _t1PickCol(r0, [/vol/i, /risk/i, /std/i]);
  const yCol = _t1PickCol(r0, [/ret/i, /cagr/i, /gain/i]);
  const tkCol = _t1PickCol(r0, [/^ticker$/i, /^symbol$/i]) || "Ticker";
  const nameCol = _t1PickCol(r0, [/assetname|name/i]) || tkCol;
  const ddCol = _t1PickCol(r0, [/dd|drawdown/i]);
  const shCol = _t1PickCol(r0, [/sharpe/i]);
  if (!xCol || !yCol) return;

  const xAll = frameRows.map((r) => Number(r[xCol])).filter((v) => Number.isFinite(v));
  const yAll = frameRows.map((r) => Number(r[yCol])).filter((v) => Number.isFinite(v));
  const xMax = Math.min(110, Math.max(40, Math.ceil(Math.max(...xAll) * 1.12)));
  const yMin = Math.max(-85, Math.min(-25, Math.floor(Math.min(...yAll) * 1.15)));
  const yMax = Math.min(180, Math.max(40, Math.ceil(Math.max(...yAll) * 1.15)));

  // Stagger label anchors so clustered equity bubbles remain readable instead of overlapping
  const posCycle = ["top center", "bottom center", "middle right", "middle left", "top right", "bottom left"];

  const years = [...new Set(frameRows.map((r) => r[yrCol]))].sort((a, b) => a - b);
  const frames = years.map((yr) => {
    const sub = frameRows
      .filter((r) => r[yrCol] === yr)
      .sort((a, b) => Number(a[yCol]) - Number(b[yCol]));
    return {
      name: String(yr),
      data: [
        {
          x: sub.map((r) => r[xCol]),
          y: sub.map((r) => r[yCol]),
          text: sub.map((r) => r[tkCol]),
          textposition: sub.map((_, i) => posCycle[i % posCycle.length]),
          hovertext: sub.map(
            (r) =>
              `<b>${r[nameCol]} (${r[tkCol]})</b><br>Year: ${yr}<br>Return: ${Number(r[yCol]).toFixed(2)}%<br>Volatility: ${Number(r[xCol]).toFixed(2)}%` +
              (shCol && r[shCol] != null ? `<br>Sharpe: ${Number(r[shCol]).toFixed(2)}` : "") +
              (ddCol && r[ddCol] != null ? `<br>MaxDD: ${Number(r[ddCol]).toFixed(2)}%` : "")
          ),
          hoverinfo: "text",
          marker: {
            size: sub.map((r) => {
              const ddAbs = ddCol && Number.isFinite(Number(r[ddCol])) ? Math.abs(Number(r[ddCol])) : 18;
              return Math.max(12, Math.min(30, 9 + ddAbs * 0.4));
            }),
            color: sub.map((_, i) => PALETTE[i % PALETTE.length]),
            opacity: 0.86,
            line: { color: "#f8fafc", width: 1 },
          },
        },
      ],
    };
  });

  const latestFrame = frames[frames.length - 1] || frames[0];
  const initTrace = Object.assign(
    { type: "scatter", mode: "markers+text", cliponaxis: false, textfont: { size: 9.5, color: "#e2e8f0" } },
    latestFrame.data[0]
  );

  Plotly.newPlot(
    el,
    [initTrace],
    darkPlotlyLayout({
      hovermode: "closest",
      xaxis: { title: "Annualized Volatility (%)", range: [0, xMax], gridcolor: "rgba(51,65,85,0.45)" },
      yaxis: { title: "Annualized Return (%)", range: [yMin, yMax], gridcolor: "rgba(51,65,85,0.45)" },
      updatemenus: [
        {
          type: "buttons",
          showactive: false,
          x: 0,
          y: 1.15,
          buttons: [
            {
              label: "▶ Play 2015–Present",
              method: "animate",
              args: [null, { fromcurrent: false, frame: { duration: 750, redraw: true }, transition: { duration: 350 } }],
            },
          ],
        },
      ],
      sliders: [
        {
          active: frames.length - 1,
          pad: { t: 30 },
          steps: years.map((yr) => ({
            label: String(yr),
            method: "animate",
            args: [[String(yr)], { mode: "immediate", frame: { duration: 350, redraw: true }, transition: { duration: 200 } }],
          })),
        },
      ],
    }),
    PLOTLY_CONFIG
  ).then(() => {
    Plotly.addFrames(el, frames);
  });
}

function drawT1MacroZChart(rows) {
  const el = document.getElementById("t1-macro-chart");
  if (!el || !rows || !rows.length) return;

  const r0 = rows[0];
  const dateCol = _t1PickCol(r0, [/^tradedate$/i, /date/i]) || Object.keys(r0)[0];
  const tkCol = _t1PickCol(r0, [/gaugename|ticker|assetname|metric/i]);
  let traces = [];

  const toZ = (arr) => {
    const nums = arr.filter((v) => typeof v === "number" && Number.isFinite(v));
    if (nums.length < 5) return arr;
    const mean = nums.reduce((a, b) => a + b, 0) / nums.length;
    const sd = Math.sqrt(nums.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(nums.length - 1, 1)) || 1;
    return arr.map((v) => (typeof v === "number" && Number.isFinite(v) ? Number(((v - mean) / sd).toFixed(2)) : null));
  };

  if (tkCol) {
    const zCol = _t1PickCol(r0, [/z.?score|z252|norm/i], [dateCol, tkCol]);
    const valCol = zCol || Object.keys(r0).find((k) => k !== dateCol && k !== tkCol && typeof r0[k] === "number");
    const grouped = {};
    rows.forEach((r) => {
      const key = r[tkCol];
      if (!grouped[key]) grouped[key] = { x: [], y: [] };
      grouped[key].x.push(r[dateCol]);
      grouped[key].y.push(r[valCol]);
    });
    traces = Object.keys(grouped).map((name, idx) => ({
      type: "scatter",
      mode: "lines",
      name,
      x: grouped[name].x,
      y: zCol ? grouped[name].y : toZ(grouped[name].y),
      line: { width: 1.9, color: PALETTE[idx % PALETTE.length] },
    }));
  } else {
    const allNumCols = Object.keys(r0).filter((k) => k !== dateCol && typeof r0[k] === "number");
    const zCols = allNumCols.filter((k) => /z.?score|_z$|z252|norm/i.test(k));
    const useCols = zCols.length > 0 ? zCols : allNumCols;
    traces = useCols.map((col, idx) => {
      const rawY = rows.map((r) => r[col]);
      return {
        type: "scatter",
        mode: "lines",
        name: col.replace(/_Z$|_ZScore$/i, "").replace(/_/g, " "),
        x: rows.map((r) => r[dateCol]),
        y: zCols.length > 0 ? rawY : toZ(rawY),
        line: { width: 1.9, color: PALETTE[idx % PALETTE.length] },
      };
    });
  }

  Plotly.newPlot(
    el,
    traces,
    darkPlotlyLayout({
      yaxis: { title: "Normalized Stress Z-Score (σ)", gridcolor: "rgba(51,65,85,0.45)" },
      shapes: [
        { type: "line", xref: "paper", x0: 0, x1: 1, y0: 2.0, y1: 2.0, line: { color: "#f43f5e", dash: "dash", width: 1.2 } },
        { type: "line", xref: "paper", x0: 0, x1: 1, y0: -2.0, y1: -2.0, line: { color: "#38bdf8", dash: "dash", width: 1.2 } },
      ],
    }),
    PLOTLY_CONFIG
  );
}

async function _refreshT1Race() {
  try {
    const raceRes = await apiGet(_t1BuildRaceUrl());
    const raceRows = _t1PickArray(raceRes, ["race_df", "series_df", "curves_df", "timeline_df", "normalized_df"]);
    drawT1RaceChart(raceRows);
    const metaEl = document.getElementById("t1-race-meta");
    if (metaEl) {
      const lat = raceRes._meta ? raceRes._meta.latency_ms : 0;
      metaEl.textContent = `All 8 Equity Indices (incl. Shanghai 000001.SS) · ${raceRes.window_label || _t1Window} · /a01/race (${lat} ms)`;
    }
    const sumEl = document.getElementById("t1-race-summary");
    if (sumEl) sumEl.innerHTML = renderGraphSummary(raceRes.notes && raceRes.notes.graph_summary);
  } catch (err) {
    const sumEl = document.getElementById("t1-race-summary");
    if (sumEl) sumEl.innerHTML = renderError(err);
  }
}

async function updateT1RaceWindow(win) {
  _t1Window = win;
  _t1StartDate = "";
  _t1EndDate = "";
  const sEl = document.getElementById("t1-start-date");
  const eEl = document.getElementById("t1-end-date");
  if (sEl) sEl.value = "";
  if (eEl) eEl.value = "";
  document.querySelectorAll("#t1-win-controls .sub-pill").forEach((b) => b.classList.toggle("active", b.textContent === win));
  await _refreshT1Race();
}

async function applyT1CustomRange() {
  const sEl = document.getElementById("t1-start-date");
  const eEl = document.getElementById("t1-end-date");
  _t1StartDate = sEl ? sEl.value : "";
  _t1EndDate = eEl ? eEl.value : "";
  if (!_t1StartDate && !_t1EndDate) {
    await updateT1RaceWindow(_t1Window);
    return;
  }
  document.querySelectorAll("#t1-win-controls .sub-pill").forEach((b) => b.classList.remove("active"));
  await _refreshT1Race();
}

async function resetT1CustomRange() {
  await updateT1RaceWindow("1Y");
}

async function updateT1Layer(layer) {
  _t1Layer = layer;
  document.querySelectorAll("#t1-layer-controls .sub-pill").forEach((b) => b.classList.toggle("active", b.textContent === layer));
  const tblEl = document.getElementById("t1-scorecard-table");
  const sumEl = document.getElementById("t1-scorecard-summary");
  const subEl = document.getElementById("t1-scorecard-sub");
  try {
    const scRes = await apiGet(`/api/analytics/a01/scorecard?layer=${encodeURIComponent(layer)}`);
    const scRows = _t1PickArray(scRes, ["scorecard_df"]);
    _t1LastScRows = scRows;
    if (subEl) subEl.textContent = _t1ScorecardSubtitle(layer);
    if (tblEl) tblEl.innerHTML = renderDataTable(scRows, _t1CompactMode ? _T1_COMPACT_COLS : _T1_SCORECARD_COLS);
    if (sumEl) sumEl.innerHTML = renderTableSummary(scRes.notes && scRes.notes.table_summary);
  } catch (err) {
    if (tblEl) tblEl.innerHTML = renderError(err);
  }
}

function toggleT1ColMode(isCompact) {
  _t1CompactMode = Boolean(isCompact);
  const btns = document.querySelectorAll('#t1-col-mode .sub-pill');
  if (btns.length >= 2) {
    btns[0].classList.toggle('active', _t1CompactMode);
    btns[1].classList.toggle('active', !_t1CompactMode);
  }
  const tblEl = document.getElementById('t1-scorecard-table');
  if (tblEl) tblEl.innerHTML = renderDataTable(_t1LastScRows, _t1CompactMode ? _T1_COMPACT_COLS : _T1_SCORECARD_COLS);
}
