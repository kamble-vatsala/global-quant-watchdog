/* ==========================================================================
   Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
   Tab 2: Cross-Market Contagion, Granger Spillover & Bellwethers (`tab2_contagion.js`)
   Consumes:
     - /api/analytics/a03/contagion-bundle
     - /api/analytics/a04/spillover-bundle
     - /api/analytics/a05/cross-crisis-matrix & /crisis-replay
     - /api/analytics/a07/bellwethers & /live-news
   ========================================================================== */

let _t2CorrMode = "indices_2d";
let _t2CrisisKey = "COVID_2020";
let _t2CrisisGroup = "Core_Global";

function _firstArray(obj, keys) {
  if (!obj) return [];
  for (const k of keys) {
    if (Array.isArray(obj[k]) && obj[k].length) return obj[k];
  }
  return [];
}

async function renderTab2Contagion(container) {
  container.innerHTML = renderLoader(
    "Loading Tab 2: Cross-Market Contagion, Granger Lead-Lag, 5-Crisis Stress Replay & 6 Bellwethers..."
  );

  try {
    const [a03Res, a04Res, matRes, repRes, bwRes, newsRes] = await Promise.all([
      apiGet(`/api/analytics/a03/contagion-bundle?mode=${encodeURIComponent(_t2CorrMode)}&vix_threshold=20&window_days=60`),
      apiGet("/api/analytics/a04/spillover-bundle?max_lag=3"),
      apiGet("/api/analytics/a05/cross-crisis-matrix"),
      apiGet(`/api/analytics/a05/crisis-replay?crisis_key=${encodeURIComponent(_t2CrisisKey)}&group=${encodeURIComponent(_t2CrisisGroup)}`),
      apiGet("/api/analytics/a07/bellwethers?lookback_days=365"),
      apiGet("/api/analytics/a07/live-news?max_per_ticker=3"),
    ]);

    const regC = a03Res.regime_contagion || {};
    const rollA = a03Res.rolling_absorption || {};
    const indC = a03Res.india_contagion_profile || {};
    const clk = a04Res.clock_aligned || {};
    const gr = a04Res.granger_multilag || {};
    const indDrv = a04Res.india_overnight_drivers || {};
    const catalog = matRes.catalog || [];
    const crossMat = (matRes.cross_crisis_matrix && matRes.cross_crisis_matrix.matrix_df) || [];

    const bwSc = (bwRes.scorecard && bwRes.scorecard.scorecard_df) || [];
    const bwBeta = (bwRes.macro_betas && bwRes.macro_betas.macro_betas_df) || [];
    const newsSum = newsRes.news_summary_df || [];
    const newsArts = newsRes.articles_df || [];

    container.innerHTML = `
      <!-- SECTION 1: CALM VS CRISIS CORRELATION CONTAGION -->
      <div class="card">
        <div class="card-title-row">
          <div>
            <div class="card-title">1. Cross-Market Correlation Contagion (Calm VIX &lt; 20 vs. Crisis VIX &ge; 20)</div>
            <span class="latency-tag">Module A03 · Proving Diversification Breakdown Under Global Panic</span>
          </div>
          <div class="control-row" id="t2-corr-modes">
            ${[
              ["indices_2d", "Top-5 Indices (2D Safe)"],
              ["etfs_sync", "Synchronous Regional ETFs"],
              ["sectors_hedges", "Sectors & Safe Havens"],
            ]
              .map(
                ([m, lbl]) =>
                  `<button class="sub-pill ${m === _t2CorrMode ? "active" : ""}" onclick="updateT2CorrMode('${m}')">${lbl}</button>`
              )
              .join("")}
          </div>
        </div>
        ${renderRecruiterNotes(regC.notes)}
        <div class="grid-2">
          <div>
            <div id="t2-calm-heatmap" class="plot-box" style="min-height:340px"></div>
          </div>
          <div>
            <div id="t2-stress-heatmap" class="plot-box" style="min-height:340px"></div>
          </div>
        </div>
        <div id="t2-contagion-gsummary">${renderGraphSummary(regC.notes && regC.notes.key_insight)}</div>
      </div>

      <!-- SECTION 2: KRITZMAN-LI ABSORPTION RATIO + INDIA GLOBAL CONTAGION PROFILE -->
      <div class="grid-2">
        <div class="card">
          <div class="card-title-row">
            <div class="card-title">2. Systemic Coupling: Rolling 60D Absorption Ratio (Top-2 PCs)</div>
            <span class="badge badge-amber">Systemic Fragility Gauge</span>
          </div>
          <div id="t2-absorption-chart" class="plot-box" style="min-height:340px"></div>
          <div id="t2-absorption-gsummary">${renderGraphSummary(rollA.notes && rollA.notes.graph_summary)}</div>
        </div>

        <div class="card">
          <div class="card-title-row">
            <div class="card-title">3. India (Nifty 50 ^NSEI) Global Contagion Exposure Profile</div>
            <span class="badge badge-neutral">Calm vs. Crisis Corr</span>
          </div>
          <div id="t2-india-corr-table">
            ${renderDataTable(_firstArray(indC, ["profile_df", "india_profile_df", "exposure_df"]))}
          </div>
          <div id="t2-india-corr-tsummary">${renderTableSummary(indC.notes && indC.notes.table_summary)}</div>
        </div>
      </div>

      <!-- SECTION 3: GRANGER CAUSALITY & NET SHOCK TRANSMITTER / RECEIVER -->
      <div class="card">
        <div class="card-title-row">
          <div>
            <div class="card-title">4. Directional Shock Transmission: Strict T-1..T-3 Granger Causality</div>
            <span class="latency-tag">Module A04 · Strict T-1..T-3 Lagged F-Tests (Chart &amp; Table 100% Aligned; Zero Same-Day Shared-News Confounding)</span>
          </div>
        </div>
        ${renderRecruiterNotes(gr.notes)}
        <div class="grid-2">
          <div>
            <div id="t2-granger-heatmap" class="plot-box" style="min-height:360px"></div>
            ${renderGraphSummary(gr.notes && gr.notes.graph_summary)}
          </div>
          <div>
            ${renderDataTable(gr.granger_leaderboard_df || [], [
              "Market",
              "Outbound_DeltaR2_Sum",
              "Inbound_DeltaR2_Sum",
              "Net_Spillover_Score",
              "Mean_Outbound_FStat",
              "Sig_Out_Edges",
              "Global_Role",
            ])}
            ${renderTableSummary(gr.notes && gr.notes.table_summary)}
          </div>
        </div>
        <div style="margin-top:16px">
          ${renderDataTable((indDrv.india_drivers_df || []).slice(0, 12))}
          ${renderTableSummary(indDrv.notes && indDrv.notes.table_summary)}
        </div>
      </div>

      <!-- SECTION 4: HISTORICAL 5-CRISIS STRESS-TEST REPLAY -->
      <div class="card">
        <div class="card-title-row">
          <div>
            <div class="card-title">5. Historical Global Crisis Stress-Test Replay &amp; Recovery (MTTR)</div>
            <span class="latency-tag">Module A05 · 5 Distinct Global Shock Archetypes (2015–2026)</span>
          </div>
          <div class="control-row">
            <select id="t2-crisis-sel" onchange="updateT2CrisisReplay()">
              ${catalog
                .map(
                  (c) =>
                    `<option value="${escapeHtml(c.key)}" ${c.key === _t2CrisisKey ? "selected" : ""}>${escapeHtml(c.name)}</option>`
                )
                .join("")}
            </select>
            <select id="t2-group-sel" onchange="updateT2CrisisReplay()">
              ${["Core_Global", "Sectors", "Bellwethers"]
                .map((g) => `<option value="${g}" ${g === _t2CrisisGroup ? "selected" : ""}>${g}</option>`)
                .join("")}
            </select>
          </div>
        </div>
        <div id="t2-crisis-notes">${renderRecruiterNotes(repRes.notes)}</div>
        <div id="t2-crisis-chart" class="plot-box"></div>
        <div id="t2-crisis-gsummary">${renderGraphSummary(repRes.notes && repRes.notes.graph_summary)}</div>
        <div id="t2-crisis-table" style="margin-top:14px">
          ${renderDataTable(repRes.scorecard_df || [], [
            "Ticker",
            "AssetName",
            "WindowReturn_Pct",
            "PeakToTrough_DD_Pct",
            "Days_To_Trough",
            "RecoveryStatus",
            "Worst_1D_Pct",
            "DD_Cushion_vs_SP500_Pct",
          ])}
        </div>
        <div style="margin-top:18px">
          ${renderDataTable(crossMat)}
          ${renderTableSummary(matRes.cross_crisis_matrix && matRes.cross_crisis_matrix.notes && matRes.cross_crisis_matrix.notes.table_summary)}
        </div>
      </div>

      <!-- SECTION 5: 6 SYSTEMIC BELLWETHERS, MACRO STRESS BETAS & LIVE NEWS -->
      <div class="card">
        <div class="card-title-row">
          <div>
            <div class="card-title">6. Six Systemic Global Bellwethers (EOD Prices) &amp; Live RSS News Headlines</div>
            <span class="latency-tag">Module A07 · Strict T-1 Western Lag for RELIANCE.NS · 30-Min TTL Cached VADER News</span>
          </div>
        </div>
        ${renderRecruiterNotes(bwRes.scorecard && bwRes.scorecard.notes)}
        ${renderDataTable(bwSc, [
          "Ticker",
          "Company",
          "Currency",
          "LatestClose",
          "Ret_1M_Pct",
          "Ret_YTD_Pct",
          "CAGR_Full_Pct",
          "AnnVol_Pct",
          "Sharpe",
          "HomeIndex",
          "HomeBeta",
          "MaxDD_Pct",
          "CurrentDD_Pct",
          "TrendState",
        ])}
        ${renderTableSummary(bwRes.scorecard && bwRes.scorecard.notes && bwRes.scorecard.notes.table_summary)}

        <div style="margin-top:18px">
          ${renderDataTable(bwBeta)}
          ${renderGraphSummary(bwRes.macro_betas && bwRes.macro_betas.notes && bwRes.macro_betas.notes.graph_summary)}
        </div>

        <div class="grid-2" style="margin-top:18px">
          <div>
            ${renderDataTable(newsSum)}
            ${renderTableSummary(newsRes.notes && newsRes.notes.table_summary)}
          </div>
          <div>
            ${renderDataTable(newsArts, ["Ticker", "SentimentLabel", "SentimentScore", "Headline", "Publisher", "PublishedUTC"], 18)}
          </div>
        </div>
      </div>
    `;

    drawT2CorrelationHeatmaps(regC);
    drawT2AbsorptionChart(rollA);
    drawT2GrangerHeatmap(gr);
    drawT2CrisisCurves(repRes.curves_df || []);
  } catch (err) {
    container.innerHTML = renderError(err);
  }
}

function drawT2CorrelationHeatmaps(regC) {
  const calmMat = regC.calm_corr_df || {};
  const stressMat = regC.stress_corr_df || {};
  const el1 = document.getElementById("t2-calm-heatmap");
  const el2 = document.getElementById("t2-stress-heatmap");

  if (el1 && calmMat.z) {
    Plotly.newPlot(
      el1,
      [
        {
          type: "heatmap",
          x: calmMat.x,
          y: calmMat.y,
          z: calmMat.z,
          zmin: -0.3,
          zmax: 1.0,
          colorscale: "Blues",
          text: calmMat.z,
          texttemplate: "%{z:.2f}",
          hovertemplate: "%{y} vs %{x}: %{z:.3f}<extra></extra>",
        },
      ],
      darkPlotlyLayout({
        title: { text: "Calm Regime (VIX < 20)", font: { size: 13 } },
        hovermode: "closest",
        margin: { l: 80, r: 20, t: 44, b: 60 },
      }),
      PLOTLY_CONFIG
    );
  }

  if (el2 && stressMat.z) {
    Plotly.newPlot(
      el2,
      [
        {
          type: "heatmap",
          x: stressMat.x,
          y: stressMat.y,
          z: stressMat.z,
          zmin: -0.3,
          zmax: 1.0,
          colorscale: "YlOrRd",
          text: stressMat.z,
          texttemplate: "%{z:.2f}",
          hovertemplate: "%{y} vs %{x}: %{z:.3f}<extra></extra>",
        },
      ],
      darkPlotlyLayout({
        title: { text: "Crisis Regime (VIX >= 20 — Contagion Spike)", font: { size: 13 } },
        hovermode: "closest",
        margin: { l: 80, r: 20, t: 44, b: 60 },
      }),
      PLOTLY_CONFIG
    );
  }
}

function drawT2AbsorptionChart(rollA) {
  const el = document.getElementById("t2-absorption-chart");
  const rows = _firstArray(rollA, ["timeline_df", "rolling_df", "series_df"]);
  if (!el || !rows.length) return;

  Plotly.newPlot(
    el,
    [
      {
        type: "scatter",
        mode: "lines",
        name: "Absorption Ratio (Top-2 PCs %)",
        x: rows.map((r) => r.TradeDate),
        y: rows.map((r) => r.AbsorptionRatio_Pct),
        line: { color: "#f59e0b", width: 2 },
        fill: "tozeroy",
        fillcolor: "rgba(245, 158, 11, 0.12)",
      },
    ],
    darkPlotlyLayout({
      yaxis: { title: "Variance Absorbed (%)", range: [40, 92], gridcolor: "rgba(51,65,85,0.45)" },
      shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 75, y1: 75, line: { color: "#f43f5e", dash: "dash", width: 1.2 } }],
    }),
    PLOTLY_CONFIG
  );
}

function drawT2GrangerHeatmap(gr) {
  const el = document.getElementById("t2-granger-heatmap");
  const fMat = gr.fstat_matrix_df || {};
  if (!el || !fMat.z) return;

  Plotly.newPlot(
    el,
    [
      {
        type: "heatmap",
        x: fMat.x,
        y: fMat.y,
        z: fMat.z,
        colorscale: "Viridis",
        text: fMat.z,
        texttemplate: "%{z:.0f}",
        hovertemplate: "Source %{y} -> Target %{x}<br>Granger F-Stat: %{z:.2f}<extra></extra>",
      },
    ],
    darkPlotlyLayout({
      title: { text: "Directed Multi-Lag Granger F-Stat (Row -> Col)", font: { size: 13 } },
      hovermode: "closest",
      margin: { l: 84, r: 20, t: 44, b: 60 },
    }),
    PLOTLY_CONFIG
  );
}

function drawT2CrisisCurves(curveRows) {
  const el = document.getElementById("t2-crisis-chart");
  if (!el || !curveRows.length) return;

  const grouped = {};
  curveRows.forEach((r) => {
    if (!grouped[r.Ticker]) grouped[r.Ticker] = { name: `${r.AssetName} (${r.Ticker})`, x: [], y: [] };
    grouped[r.Ticker].x.push(r.TradeDate);
    grouped[r.Ticker].y.push(r.Indexed_100);
  });

  const traces = Object.keys(grouped).map((tk, idx) => ({
    type: "scatter",
    mode: "lines",
    name: grouped[tk].name,
    x: grouped[tk].x,
    y: grouped[tk].y,
    line: { width: tk === "^GSPC" || tk === "^NSEI" ? 2.6 : 1.7, color: PALETTE[idx % PALETTE.length] },
  }));

  Plotly.newPlot(
    el,
    traces,
    darkPlotlyLayout({
      yaxis: { title: "Crisis Replay (Start = 100)", gridcolor: "rgba(51,65,85,0.45)" },
      shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 100, y1: 100, line: { color: "#64748b", dash: "dot", width: 1 } }],
    }),
    PLOTLY_CONFIG
  );
}

async function updateT2CorrMode(mode) {
  _t2CorrMode = mode;
  document.querySelectorAll("#t2-corr-modes .sub-pill").forEach((b, i) => {
    const keys = ["indices_2d", "etfs_sync", "sectors_hedges"];
    b.classList.toggle("active", keys[i] === mode);
  });
  const a03Res = await apiGet(`/api/analytics/a03/contagion-bundle?mode=${encodeURIComponent(mode)}&vix_threshold=20&window_days=60`);
  const regC = a03Res.regime_contagion || {};
  const rollA = a03Res.rolling_absorption || {};
  drawT2CorrelationHeatmaps(regC);
  drawT2AbsorptionChart(rollA);
  const g1 = document.getElementById("t2-contagion-gsummary");
  if (g1) g1.innerHTML = renderGraphSummary(regC.notes && regC.notes.key_insight);
}

async function updateT2CrisisReplay() {
  const cSel = document.getElementById("t2-crisis-sel");
  const gSel = document.getElementById("t2-group-sel");
  if (cSel) _t2CrisisKey = cSel.value;
  if (gSel) _t2CrisisGroup = gSel.value;

  const repRes = await apiGet(
    `/api/analytics/a05/crisis-replay?crisis_key=${encodeURIComponent(_t2CrisisKey)}&group=${encodeURIComponent(_t2CrisisGroup)}`
  );
  drawT2CrisisCurves(repRes.curves_df || []);
  const nEl = document.getElementById("t2-crisis-notes");
  const gEl = document.getElementById("t2-crisis-gsummary");
  const tEl = document.getElementById("t2-crisis-table");
  if (nEl) nEl.innerHTML = renderRecruiterNotes(repRes.notes);
  if (gEl) gEl.innerHTML = renderGraphSummary(repRes.notes && repRes.notes.graph_summary);
  if (tEl) {
    tEl.innerHTML = renderDataTable(repRes.scorecard_df || [], [
      "Ticker",
      "AssetName",
      "WindowReturn_Pct",
      "PeakToTrough_DD_Pct",
      "Days_To_Trough",
      "RecoveryStatus",
      "Worst_1D_Pct",
      "DD_Cushion_vs_SP500_Pct",
    ]);
  }
}