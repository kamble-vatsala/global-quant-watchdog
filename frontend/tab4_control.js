/* ==========================================================================
   Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
   Tab 4: Unified Risk Brief, Control Limits (SPC) & DMAIC Governance (`tab4_control.js`)
   ========================================================================== */

let _t4SpcTicker = "^GSPC";

async function renderTab4Control(container) {
  container.innerHTML = renderLoader(
    "Loading Tab 4: Unified 7-Pillar Turmoil Gauge, Control Limits (Shewhart ±3σ SPC) & DMAIC Board..."
  );

  try {
    const [brief, spcBundle, spcTrace, dmaicRes, lhRes] = await Promise.all([
      apiGet("/api/models/unified-watchdog-brief"),
      apiGet("/api/analytics/a06/spc-bundle?layer=Equity_Index&slippage_bps=10"),
      apiGet(`/api/analytics/a06/spc-trace?ticker=${encodeURIComponent(_t4SpcTicker)}&lookback_days=252`),
      apiGet("/api/meta/dmaic-status"),
      apiGet("/api/meta/lakehouse-health"),
    ]);

    const indiaCue = brief.india_premarket_cue || {};
    const bullets = brief.executive_bullets || [];
    const spcSc = (spcBundle.spc_scorecard && spcBundle.spc_scorecard.scorecard_df) || [];
    const syncEv = (spcBundle.synchronized_breaches && spcBundle.synchronized_breaches.top_sync_events_df) || [];
    const whipSum = (spcBundle.whipsaw_copq && spcBundle.whipsaw_copq.summary_df) || [];

    const gapBps = Number(indiaCue.implied_opengap_bps || 0);
    const gapCls = gapBps > 0 ? "val-pos" : gapBps < 0 ? "val-neg" : "";
    const c2cBps = Number(indiaCue.implied_c2c_ridge_bps || 0);

    const spcTip = renderTermTip(
      "Shewhart I-MR ±3σ SPC",
      "Six Sigma Statistical Process Control: separates normal daily market noise from extreme -3σ special-cause crash days."
    );
    const copqTip = renderTermTip(
      "Whipsaw DPMO & Slippage COPQ",
      "Defects Per Million Opportunities (losing <=20D trades) and Cost of Poor Quality (annual bps lost to 10 bps trading slippage)."
    );
    const dmaicTip = renderTermTip(
      "Six Sigma DMAIC",
      "Define, Measure, Analyze, Improve, Control — structured 5-phase engineering & quality governance lifecycle."
    );

    container.innerHTML = `
      <!-- SECTION 1: 7-PILLAR UNIFIED GLOBAL WATCHDOG GAUGE & EXECUTIVE BRIEF -->
      <div class="card">
        <div class="card-title-row">
          <div>
            <div class="card-title">1. Unified Global Turmoil Gauge &amp; Executive Brief (EOD As-Of ${escapeHtml(brief.as_of_date)})</div>
            <span class="latency-tag">Combines 7 independent risk engines (Turbulence, GARCH, HMM, IsoForest, XGBoost, Tactical Backtest &amp; SPC) · Compare EOD As-Of dates when viewing Looker BI Deck</span>
          </div>
          <span class="badge ${brief.composite_turmoil_score >= 60 ? "badge-red" : brief.composite_turmoil_score >= 35 ? "badge-amber" : "badge-green"}">
            ${escapeHtml(brief.traffic_light_verdict)}
          </span>
        </div>

        <div class="grid-2">
          <div>
            <div id="t4-gauge-chart" class="plot-box" style="min-height:310px"></div>
            ${renderGraphSummary(brief.notes && brief.notes.graph_summary)}
          </div>
          <div style="display:flex;flex-direction:column;justify-content:space-between;gap:12px">
            <div class="recruiter-box insight" style="margin:0">
              <div class="r-head">Educational Risk Posture Summary</div>
              <div style="font-size:0.92rem;font-weight:700">${escapeHtml(brief.recommended_posture)}</div>
            </div>
            <div class="recruiter-box" style="margin:0">
              <div class="r-head">India Nifty 50 (^NSEI) Next-Session Pre-Market Cue (Strict T-1 EOD)</div>
              <div>
                Implied 9:15 AM Opening Gap:
                <strong class="${gapCls}">${gapBps > 0 ? "+" : ""}${indiaCue.implied_opengap_bps} bps</strong>
                (${escapeHtml(indiaCue.bias)}) · Full-Day Ridge:
                <strong>${c2cBps > 0 ? "+" : ""}${indiaCue.implied_c2c_ridge_bps} bps</strong>
              </div>
            </div>
            <div class="recruiter-box" style="margin:0">
              <div class="r-head">Live 7-Pillar Synthesis</div>
              <ul style="padding-left:18px;margin-top:4px;color:var(--text-primary)">
                ${bullets.map((b) => `<li style="margin-bottom:5px">${escapeHtml(b)}</li>`).join("")}
              </ul>
            </div>
          </div>
        </div>

        <div style="margin-top:16px">
          ${renderDataTable(brief.pillars || [])}
          ${renderTableSummary(brief.notes && brief.notes.table_summary)}
        </div>
      </div>

      <!-- SECTION 2: DAILY CONTROL LIMITS (SHEWHART I-MR ±3σ SPC) -->
      <div class="card">
        <div class="card-title-row">
          <div>
            <div class="card-title">2. Daily Market Control Limits (${spcTip}) &amp; Stability (Cpk)</div>
            <span class="latency-tag">In-Sample Descriptive Baseline on Fat-Tailed Returns · Special-Cause Crash Detection vs. &plusmn;2.0% Lane</span>
          </div>
          <div class="control-row" id="t4-spc-pills">
            ${["^GSPC", "^NDX", "^NSEI", "^N225", "^FTSE", "^GDAXI", "000001.SS", "^HSI"]
              .map(
                (tk) =>
                  `<button class="sub-pill ${tk === _t4SpcTicker ? "active" : ""}" onclick="updateT4SpcTrace('${tk}')">${tk}</button>`
              )
              .join("")}
          </div>
        </div>
        ${renderRecruiterNotes(spcBundle.spc_scorecard && spcBundle.spc_scorecard.notes)}
        <div id="t4-spc-chart" class="plot-box"></div>
        <div id="t4-spc-gsummary">${renderGraphSummary(spcTrace.notes && spcTrace.notes.graph_summary)}</div>

        <div style="margin-top:16px">
          ${renderDataTable(spcSc)}
          ${renderTableSummary(spcBundle.spc_scorecard && spcBundle.spc_scorecard.notes && spcBundle.spc_scorecard.notes.table_summary)}
        </div>
      </div>

      <!-- SECTION 3: COST OF FALSE SIGNALS (WHIPSAW DPMO & COPQ) + SYNCHRONIZED CRASHES -->
      <div class="grid-2">
        <div class="card">
          <div class="card-title-row">
            <div class="card-title">3. Cost of False Signals (${copqTip})</div>
          </div>
          ${renderDataTable(whipSum)}
          ${renderGraphSummary(spcBundle.whipsaw_copq && spcBundle.whipsaw_copq.notes && spcBundle.whipsaw_copq.notes.graph_summary)}
        </div>

        <div class="card">
          <div class="card-title-row">
            <div class="card-title">4. Synchronized Global &minus;3&sigma; Crash Clusters (&ge;3/8 Markets)</div>
          </div>
          ${renderDataTable(syncEv)}
          ${renderTableSummary(spcBundle.synchronized_breaches && spcBundle.synchronized_breaches.notes && spcBundle.synchronized_breaches.notes.table_summary)}
        </div>
      </div>

      <!-- SECTION 4: 5-PHASE DMAIC GOVERNANCE & LIVE DUCKDB TELEMETRY -->
      <div class="card">
        <div class="card-title-row">
          <div>
            <div class="card-title">5. Five-Phase ${dmaicTip} Governance &amp; Live DuckDB Telemetry</div>
            <span class="latency-tag">Lakehouse: ${lhRes.lakehouse_size_mb} MB · ${Number(lhRes.total_rows || 0).toLocaleString()} Rows · Cache Hit Rate: ${lhRes.cache_telemetry ? lhRes.cache_telemetry.hit_rate_pct : 0}% · Dynamically Synced</span>
          </div>
          <button type="button" class="sub-pill" onclick="openGlossaryModal('sixsigma')">&#128214; Six Sigma Guide</button>
        </div>
        ${renderDataTable(dmaicRes.phases || [])}
        <div style="margin-top:14px">
          ${renderDataTable(lhRes.tables || [])}
          ${renderTableSummary(lhRes.notes && lhRes.notes.table_summary)}
        </div>
      </div>
    `;

    drawT4CompositeGauge(brief.composite_turmoil_score || 0);
    drawT4SpcControlChart(spcTrace);
  } catch (err) {
    container.innerHTML = renderError(err);
  }
}

function drawT4CompositeGauge(score) {
  const el = document.getElementById("t4-gauge-chart");
  if (!el) return;

  Plotly.newPlot(
    el,
    [
      {
        type: "indicator",
        mode: "gauge+number",
        value: score,
        number: { suffix: " / 100", font: { size: 32, color: "#f1f5f9" } },
        title: { text: "Composite Global Turmoil Index", font: { size: 14, color: "#94a3b8" } },
        gauge: {
          axis: { range: [0, 100], tickcolor: "#64748b" },
          bar: { color: score >= 60 ? "#f43f5e" : score >= 35 ? "#f59e0b" : "#10b981" },
          bgcolor: "#0f172a",
          borderwidth: 1,
          bordercolor: "#334155",
          steps: [
            { range: [0, 35], color: "rgba(16, 185, 129, 0.18)" },
            { range: [35, 60], color: "rgba(245, 158, 11, 0.20)" },
            { range: [60, 100], color: "rgba(244, 63, 94, 0.22)" },
          ],
        },
      },
    ],
    darkPlotlyLayout({ margin: { l: 30, r: 30, t: 45, b: 20 } }),
    PLOTLY_CONFIG
  );
}

function drawT4SpcControlChart(spcTrace) {
  const el = document.getElementById("t4-spc-chart");
  const rows = spcTrace.trace_df || [];
  if (!el || !rows.length) return;

  const negBreaches = rows.filter((r) => r.BreachType === "Neg_3Sigma_Crash");
  const posBreaches = rows.filter((r) => r.BreachType === "Pos_3Sigma_Spike");

  Plotly.newPlot(
    el,
    [
      { type: "scatter", mode: "lines", name: "Daily Return (%)", x: rows.map((r) => r.TradeDate), y: rows.map((r) => r.DailyRet_Pct), line: { color: "#38bdf8", width: 1.6 } },
      { type: "scatter", mode: "lines", name: "UCL (+3σ)", x: rows.map((r) => r.TradeDate), y: rows.map((r) => r.UCL_3Sigma_Pct), line: { color: "#10b981", dash: "dash", width: 1.2 } },
      { type: "scatter", mode: "lines", name: "Center Line (CL)", x: rows.map((r) => r.TradeDate), y: rows.map((r) => r.CL_Pct), line: { color: "#64748b", dash: "dot", width: 1 } },
      { type: "scatter", mode: "lines", name: "LCL (-3σ)", x: rows.map((r) => r.TradeDate), y: rows.map((r) => r.LCL_3Sigma_Pct), line: { color: "#f43f5e", dash: "dash", width: 1.2 } },
      { type: "scatter", mode: "markers", name: "-3σ Crash Breach", x: negBreaches.map((r) => r.TradeDate), y: negBreaches.map((r) => r.DailyRet_Pct), marker: { color: "#f43f5e", size: 9 } },
      { type: "scatter", mode: "markers", name: "+3σ Volatility Spike", x: posBreaches.map((r) => r.TradeDate), y: posBreaches.map((r) => r.DailyRet_Pct), marker: { color: "#f59e0b", size: 8 } },
    ],
    darkPlotlyLayout({ yaxis: { title: "Daily Return (%)", gridcolor: "rgba(51,65,85,0.45)" } }),
    PLOTLY_CONFIG
  );
}

async function updateT4SpcTrace(tk) {
  _t4SpcTicker = tk;
  document.querySelectorAll("#t4-spc-pills .sub-pill").forEach((b) => b.classList.toggle("active", b.textContent === tk));
  try {
    const spcTrace = await apiGet(`/api/analytics/a06/spc-trace?ticker=${encodeURIComponent(tk)}&lookback_days=252`);
    drawT4SpcControlChart(spcTrace);
    const gEl = document.getElementById("t4-spc-gsummary");
    if (gEl) gEl.innerHTML = renderGraphSummary(spcTrace.notes && spcTrace.notes.graph_summary);
  } catch (err) {
    const gEl = document.getElementById("t4-spc-gsummary");
    if (gEl) gEl.innerHTML = renderError(err);
  }
}