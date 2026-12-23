/* ==========================================================================
   Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
   Tab 3: 9-Model Standalone AI/ML/Quant Suite (`frontend/tab3_models.js`)
   Supports interactive switching across Models M01 through M09:
     - M01: Mahalanobis Financial Turbulence (Ledoit-Wolf)
     - M02: Student-t GARCH(1,1) Cross-Vol & Dynamic 95% VaR
     - M03: Hamilton Markov-Switching Global Regimes
     - M04: Walk-Forward Isolation Forest Non-Linear Anomalies
     - M05: PCA Global Risk Factors + K-Means States & Historical Analogs
     - M06: Purged Walk-Forward Monotonic XGBoost + TreeSHAP (5D / 20D)
     - M07: Strict T-1 Ridge/Lasso India (^NSEI) Transmission
     - M08: Regime-Filtered Adaptive Safe-Haven Backtester (10 bps)
     - M09: Risk/Budget/Horizon Portfolio Companion + Block-Bootstrap MC
   ========================================================================== */

let _t3ActiveModel = "M06";
let _t3GarchTicker = "^NSEI";
let _t3XgbHorizon = 5;
let _t3BtMode = "GLOBAL_TOP5";
let _t3CompState = { asset_a: "NVDA", risk_appetite: "Moderate", budget: 10000, horizon_years: 3 };

const MODEL_CARDS = [
  { id: "M01", label: "M01 · Turbulence", sub: "Ledoit-Wolf Mahalanobis" },
  { id: "M02", label: "M02 · Student-t GARCH", sub: "Vol Cone & 95% VaR" },
  { id: "M03", label: "M03 · Global HMM", sub: "Markov Risk-On / Off" },
  { id: "M04", label: "M04 · Isolation Forest", sub: "Non-Linear Anomalies" },
  { id: "M05", label: "M05 · PCA + K-Means", sub: "Factors & Analogs" },
  { id: "M06", label: "M06 · Monotonic XGB", sub: "Purged OOS + TreeSHAP" },
  { id: "M07", label: "M07 · India Ridge/Lasso", sub: "T-1 Gap vs Intraday" },
  { id: "M08", label: "M08 · Tactical Backtest", sub: "Adaptive 10 bps Engine" },
  { id: "M09", label: "M09 · Portfolio Companion", sub: "Asset A + B Simulator" },
];

function renderTab3Models(container) {
  container.innerHTML = `
    <div class="card" style="padding:14px 18px">
      <div class="card-title-row" style="margin-bottom:10px">
        <div class="card-title">Quantitative, Econometric &amp; Machine Learning Models (9 Modular Engines)</div>
        <span class="badge badge-green">One Model = One File · Zero Look-Ahead Leakage</span>
      </div>
      <div class="control-row" id="t3-model-pills">
        ${MODEL_CARDS.map(
          (m) => `
          <button class="sub-pill ${m.id === _t3ActiveModel ? "active" : ""}" onclick="selectT3Model('${m.id}')" style="text-align:left;padding:8px 12px">
            <div style="font-weight:700;font-size:0.8rem">${escapeHtml(m.label)}</div>
            <div style="font-size:0.68rem;color:#94a3b8">${escapeHtml(m.sub)}</div>
          </button>`
        ).join("")}
      </div>
    </div>
    <div id="t3-model-viewport"></div>
  `;
  loadActiveT3Model();
}

function selectT3Model(modelId) {
  _t3ActiveModel = modelId;
  document.querySelectorAll("#t3-model-pills .sub-pill").forEach((btn, idx) => {
    btn.classList.toggle("active", MODEL_CARDS[idx].id === modelId);
  });
  loadActiveT3Model();
}

async function loadActiveT3Model() {
  const vp = document.getElementById("t3-model-viewport");
  if (!vp) return;
  vp.innerHTML = renderLoader(`Running ${_t3ActiveModel} (Zero-Leakage Quant / ML Engine)...`);

  try {
    if (_t3ActiveModel === "M01") await renderM01(vp);
    else if (_t3ActiveModel === "M02") await renderM02(vp);
    else if (_t3ActiveModel === "M03") await renderM03(vp);
    else if (_t3ActiveModel === "M04") await renderM04(vp);
    else if (_t3ActiveModel === "M05") await renderM05(vp);
    else if (_t3ActiveModel === "M06") await renderM06(vp);
    else if (_t3ActiveModel === "M07") await renderM07(vp);
    else if (_t3ActiveModel === "M08") await renderM08(vp);
    else if (_t3ActiveModel === "M09") await renderM09(vp);
  } catch (err) {
    vp.innerHTML = renderError(err);
  }
}

// ============================================================================
// MODEL 1: CAUSAL EXPANDING LEDOIT-WOLF MAHALANOBIS TURBULENCE
// ============================================================================
async function renderM01(vp) {
  const res = await apiGet("/api/models/m01/turbulence?horizon_days=2&tail_days=756");
  const ls = res.live_snapshot || {};
  const tl = res.timeline_df || [];

  vp.innerHTML = `
    <div class="card">
      <div class="card-title-row">
        <div class="card-title">Model 1: Global Financial Turbulence Index (Causal Ledoit-Wolf Mahalanobis)</div>
        <span class="latency-tag">Latency: ${res._meta.latency_ms} ms</span>
      </div>
      ${renderRecruiterNotes(res.notes)}
      <div class="grid-kpi">
        <div class="kpi-box"><div class="kpi-label">Live Turbulence (d)</div><div class="kpi-val">${ls.latest_turbulence_d}</div><div class="kpi-sub">10D MA: ${ls.latest_turbulence_10d_ma} (Normal = 1.0)</div></div>
        <div class="kpi-box"><div class="kpi-label">Causal Turmoil Pct</div><div class="kpi-val">${ls.latest_turmoil_pct}%</div><div class="kpi-sub">${escapeHtml(ls.latest_regime)}</div></div>
        <div class="kpi-box"><div class="kpi-label">Correlation Surprise</div><div class="kpi-val">${ls.latest_corr_surprise}x</div><div class="kpi-sub">Out-of-Model ^VIX: ${ls.external_vix}</div></div>
        <div class="kpi-box"><div class="kpi-label">Fwd 20D Vol Jump</div><div class="kpi-val">${ls.sp500_fwd20d_vol_multiplier}x</div><div class="kpi-sub">Nifty Fwd Vol Jump: ${ls.nifty_fwd20d_vol_multiplier}x</div></div>
      </div>
      <div id="m01-chart" class="plot-box"></div>
      ${renderGraphSummary(res.notes && res.notes.graph_summary)}
      <div class="grid-2" style="margin-top:16px">
        <div>
          ${renderDataTable(res.validation_df || [])}
          ${renderTableSummary(res.notes && res.notes.table_summary)}
        </div>
        <div>
          ${renderDataTable(res.attribution_df || [])}
        </div>
      </div>
    </div>
  `;

  Plotly.newPlot(
    document.getElementById("m01-chart"),
    [
      { type: "scatter", mode: "lines", name: "Turbulence (d_t)", x: tl.map((r) => r.TradeDate), y: tl.map((r) => r.Turbulence_d), line: { color: "rgba(56,189,248,0.45)", width: 1.2 } },
      { type: "scatter", mode: "lines", name: "10D Smoothed Turbulence", x: tl.map((r) => r.TradeDate), y: tl.map((r) => r.Turbulence_10D_MA), line: { color: "#f59e0b", width: 2.3 } },
    ],
    darkPlotlyLayout({ yaxis: { title: "Normalized Turbulence (d_t)", gridcolor: "rgba(51,65,85,0.45)" } }),
    PLOTLY_CONFIG
  );
}

// ============================================================================
// MODEL 2: STUDENT-t GARCH(1,1) CONDITIONAL VOLATILITY & 18-ASSET SCANNER
// ============================================================================
async function renderM02(vp) {
  const [gRes, scRes] = await Promise.all([
    apiGet(`/api/models/m02/garch?ticker=${encodeURIComponent(_t3GarchTicker)}`),
    apiGet("/api/models/m02/garch-scanner"),
  ]);
  const s = gRes.summary || {};
  const tl = gRes.timeline_df || [];
  const tickers = ["^GSPC", "^NDX", "^NSEI", "^N225", "^FTSE", "GC=F", "BZ=F", "BTC-USD", "NVDA", "TSM", "RELIANCE.NS", "XOM"];

  vp.innerHTML = `
    <div class="card">
      <div class="card-title-row">
        <div class="card-title">Model 2: Student-t GARCH(1,1) Volatility Cone, 80/20 OOS QLIKE &amp; Dynamic 95% VaR</div>
        <div class="control-row">
          <select id="m02-tk-sel" onchange="changeM02Ticker(this.value)">
            ${tickers.map((t) => `<option value="${t}" ${t === _t3GarchTicker ? "selected" : ""}>${t}</option>`).join("")}
          </select>
        </div>
      </div>
      ${renderRecruiterNotes(gRes.notes)}
      <div class="grid-kpi">
        <div class="kpi-box"><div class="kpi-label">Live GARCH Vol vs LR</div><div class="kpi-val">${s.Current_GARCH_Vol_Pct}%</div><div class="kpi-sub">Long-Run: ${s.LongRun_Equil_Vol_Pct}% (${s.Vol_Regime_Ratio}x)</div></div>
        <div class="kpi-box"><div class="kpi-label">Shock Half-Life</div><div class="kpi-val">${s.ShockHalfLife_Days ?? ">250"}d</div><div class="kpi-sub">Persistence α+β = ${s.Persistence_AlphaBeta}</div></div>
        <div class="kpi-box"><div class="kpi-label">Student-t Fat Tails (ν)</div><div class="kpi-val">${s.StudentT_DF_Nu}</div><div class="kpi-sub">AIC Edge vs Normal: +${s.StudentT_AIC_Advantage}</div></div>
        <div class="kpi-box"><div class="kpi-label">Dynamic 95% 1D VaR</div><div class="kpi-val val-neg">${s.Dynamic_95VaR_1D_Pct}%</div><div class="kpi-sub">Exceedance: ${s.VaR_Exceedance_Pct}% (Target 5%)</div></div>
      </div>
      <div id="m02-chart" class="plot-box"></div>
      ${renderGraphSummary(gRes.notes && gRes.notes.graph_summary)}
      <div class="grid-2" style="margin-top:16px">
        <div>
          ${renderDataTable(gRes.benchmark_df || [])}
          ${renderTableSummary(gRes.notes && gRes.notes.table_summary)}
        </div>
        <div>
          ${renderDataTable(gRes.term_structure_df || [])}
        </div>
      </div>
      <div style="margin-top:18px">
        <div class="card-title" style="margin-bottom:10px">Global 18-Asset Student-t GARCH(1,1) Stress Scanner</div>
        ${renderDataTable(scRes.scanner_df || [])}
        ${renderTableSummary(scRes.notes && scRes.notes.table_summary)}
      </div>
    </div>
  `;

  Plotly.newPlot(
    document.getElementById("m02-chart"),
    [
      { type: "scatter", mode: "lines", name: "GARCH Conditional Vol (%)", x: tl.map((r) => r.TradeDate), y: tl.map((r) => r.GARCH_AnnVol_Pct), line: { color: "#38bdf8", width: 2.2 } },
      { type: "scatter", mode: "lines", name: "20D Rolling Vol (%)", x: tl.map((r) => r.TradeDate), y: tl.map((r) => r.Roll20D_AnnVol_Pct), line: { color: "rgba(148,163,184,0.5)", width: 1.3 } },
      { type: "scatter", mode: "lines", name: "Long-Run Equilibrium Vol", x: tl.map((r) => r.TradeDate), y: tl.map((r) => r.LongRun_AnnVol_Pct), line: { color: "#f59e0b", dash: "dash", width: 1.4 } },
    ],
    darkPlotlyLayout({ yaxis: { title: "Annualized Volatility (%)", gridcolor: "rgba(51,65,85,0.45)" } }),
    PLOTLY_CONFIG
  );
}

function changeM02Ticker(tk) {
  _t3GarchTicker = tk;
  loadActiveT3Model();
}

// ============================================================================
// MODEL 3: HAMILTON MARKOV-SWITCHING GLOBAL RISK-ON / RISK-OFF REGIMES
// ============================================================================
async function renderM03(vp) {
  const res = await apiGet("/api/models/m03/hmm-regimes?target=GLOBAL_TOP5_COMPOSITE&k_regimes=2&tail_days=1260");
  const ls = res.live_snapshot || {};
  const tl = res.timeline_df || [];

  vp.innerHTML = `
    <div class="card">
      <div class="card-title-row">
        <div class="card-title">Model 3: Hamilton Markov-Switching Global Risk-On / Risk-Off Regime Detector</div>
        <span class="badge badge-green">${escapeHtml(ls.current_regime || "")}</span>
      </div>
      ${renderRecruiterNotes(res.notes)}
      <div class="grid-kpi">
        <div class="kpi-box"><div class="kpi-label">Causal Risk-Off Prob</div><div class="kpi-val">${ls.causal_riskoff_prob_pct}%</div><div class="kpi-sub">External ^VIX: ${ls.external_vix}</div></div>
        <div class="kpi-box"><div class="kpi-label">Crisis Vol Multiplier</div><div class="kpi-val">${ls.stress_vol_multiplier}x</div><div class="kpi-sub">OOS Separation: ${ls.oos_vol_multiplier}x</div></div>
        <div class="kpi-box"><div class="kpi-label">Risk-On Expected Stay</div><div class="kpi-val">${ls.riskon_expected_days}d</div><div class="kpi-sub">Risk-Off Storm Avg: ${ls.riskoff_expected_days}d</div></div>
      </div>
      <div id="m03-chart" class="plot-box"></div>
      ${renderGraphSummary(res.notes && res.notes.graph_summary)}
      <div class="grid-2" style="margin-top:16px">
        <div>${renderDataTable(res.regime_summary_df || [])}</div>
        <div>${renderDataTable(res.oos_validation_df || [])}</div>
      </div>
      <div style="margin-top:16px">
        <div class="card-title" style="margin-bottom:8px">Top Global Crisis Shields During Causal Risk-Off Storms</div>
        ${renderDataTable((res.resilience_df || []).slice(0, 12))}
        ${renderTableSummary(res.notes && res.notes.table_summary)}
      </div>
    </div>
  `;

  Plotly.newPlot(
    document.getElementById("m03-chart"),
    [
      { type: "scatter", mode: "lines", name: "Causal Filtered Risk-Off Prob (%)", x: tl.map((r) => r.TradeDate), y: tl.map((r) => r.Filtered_RiskOff_Prob_Pct), line: { color: "#f43f5e", width: 2 }, fill: "tozeroy", fillcolor: "rgba(244,63,94,0.16)" },
      { type: "scatter", mode: "lines", name: "Global Top-5 Composite (Base=100)", x: tl.map((r) => r.TradeDate), y: tl.map((r) => r.Index_Level), yaxis: "y2", line: { color: "#38bdf8", width: 1.8 } },
    ],
    darkPlotlyLayout({
      yaxis: { title: "Causal Risk-Off Prob (%)", range: [0, 105], gridcolor: "rgba(51,65,85,0.45)" },
      yaxis2: { title: "Global Composite Index", overlaying: "y", side: "right", showgrid: false },
    }),
    PLOTLY_CONFIG
  );
}

// ============================================================================
// MODEL 4: WALK-FORWARD ISOLATION FOREST NON-LINEAR ANOMALIES
// ============================================================================
async function renderM04(vp) {
  const res = await apiGet("/api/models/m04/isolation-forest?contamination=0.05&tail_days=756");
  const ls = res.live_snapshot || {};
  const tl = res.timeline_df || [];

  vp.innerHTML = `
    <div class="card">
      <div class="card-title-row">
        <div class="card-title">Model 4: Causal Walk-Forward Isolation Forest Non-Linear Anomaly Detector</div>
        <span class="badge badge-green">${escapeHtml(ls.latest_state || "")}</span>
      </div>
      ${renderRecruiterNotes(res.notes)}
      <div id="m04-chart" class="plot-box"></div>
      ${renderGraphSummary(res.notes && res.notes.graph_summary)}
      <div class="grid-2" style="margin-top:16px">
        <div>
          ${renderDataTable(res.validation_df || [])}
          ${renderTableSummary(res.notes && res.notes.table_summary)}
        </div>
        <div>
          ${renderDataTable(res.top_anomalies_df || [])}
        </div>
      </div>
    </div>
  `;

  const anoms = tl.filter((r) => r.Is_Anomaly);
  Plotly.newPlot(
    document.getElementById("m04-chart"),
    [
      { type: "scatter", mode: "lines", name: "Causal Anomaly Severity (0–100 Pct)", x: tl.map((r) => r.TradeDate), y: tl.map((r) => r.Causal_Severity_Pct), line: { color: "#a78bfa", width: 1.7 } },
      { type: "scatter", mode: "markers", name: "Flagged Non-Linear Shock", x: anoms.map((r) => r.TradeDate), y: anoms.map((r) => r.Causal_Severity_Pct), marker: { color: "#f43f5e", size: 8 } },
    ],
    darkPlotlyLayout({ yaxis: { title: "Causal Severity Percentile", range: [0, 105], gridcolor: "rgba(51,65,85,0.45)" } }),
    PLOTLY_CONFIG
  );
}

// ============================================================================
// MODEL 5: PCA GLOBAL RISK FACTORS + K-MEANS STATES & HISTORICAL ANALOGS
// ============================================================================
async function renderM05(vp) {
  const res = await apiGet("/api/models/m05/pca-kmeans?tail_days=1008");
  const ls = res.live_state || {};
  const tl = res.timeline_df || [];

  vp.innerHTML = `
    <div class="card">
      <div class="card-title-row">
        <div class="card-title">Model 5: PCA Global Risk Factors, K-Means Macro Archetypes &amp; Historical Analogs</div>
        <span class="badge badge-amber">Live State: ${escapeHtml(ls.current_archetype || "")}</span>
      </div>
      ${renderRecruiterNotes(res.notes)}
      <div class="grid-2">
        <div>
          <div id="m05-cluster-chart" class="plot-box" style="min-height:360px"></div>
          ${renderGraphSummary(res.notes && res.notes.graph_summary)}
        </div>
        <div>
          <div class="card-title" style="margin-bottom:8px">Top 5 Historical Macro Analogs Closest to Today (${escapeHtml(ls.as_of_date || "")})</div>
          ${renderDataTable(res.analogs_df || [])}
          ${renderTableSummary(res.notes && res.notes.table_summary)}
        </div>
      </div>
      <div class="grid-2" style="margin-top:16px">
        <div>${renderDataTable(res.profiles_df || [])}</div>
        <div>${renderDataTable(res.asset_factors_df || [])}</div>
      </div>
    </div>
  `;

  const archetypes = [...new Set(tl.map((r) => r.Macro_Archetype))];
  const traces = archetypes.map((arc, idx) => {
    const sub = tl.filter((r) => r.Macro_Archetype === arc);
    return {
      type: "scatter",
      mode: "markers",
      name: arc,
      x: sub.map((r) => r.State_PC1),
      y: sub.map((r) => r.State_PC2),
      marker: { size: 6, opacity: 0.72, color: PALETTE[idx % PALETTE.length] },
    };
  });
  const lastPt = tl[tl.length - 1];
  if (lastPt) {
    traces.push({
      type: "scatter",
      mode: "markers+text",
      name: `TODAY (${lastPt.TradeDate})`,
      x: [lastPt.State_PC1],
      y: [lastPt.State_PC2],
      text: ["TODAY"],
      textposition: "top center",
      marker: { size: 15, symbol: "star", color: "#ffffff", line: { color: "#f43f5e", width: 2 } },
    });
  }

  Plotly.newPlot(
    document.getElementById("m05-cluster-chart"),
    traces,
    darkPlotlyLayout({
      hovermode: "closest",
      xaxis: { title: "Macro Weather PC1", gridcolor: "rgba(51,65,85,0.45)" },
      yaxis: { title: "Macro Weather PC2", gridcolor: "rgba(51,65,85,0.45)" },
    }),
    PLOTLY_CONFIG
  );
}

// ============================================================================
// MODEL 6: PURGED WALK-FORWARD MONOTONIC XGBOOST + TREESHAP (5D / 20D)
// ============================================================================
async function renderM06(vp) {
  const res = await apiGet(`/api/models/m06/xgboost-turmoil?horizon_days=${_t3XgbHorizon}&tail_days=756`);
  const ls = res.live_snapshot || {};
  const tl = res.oos_timeline_df || [];
  const localShap = (res.local_shap_df || []).slice(0, 10).reverse();

  vp.innerHTML = `
    <div class="card">
      <div class="card-title-row">
        <div class="card-title">Model 6: Explainable Risk Attribution (Purged Monotonic XGBoost + TreeSHAP, ${_t3XgbHorizon}D)</div>
        <div class="control-row">
          <button class="sub-pill ${_t3XgbHorizon === 5 ? "active" : ""}" onclick="changeM06Horizon(5)">5-Day Horizon</button>
          <button class="sub-pill ${_t3XgbHorizon === 20 ? "active" : ""}" onclick="changeM06Horizon(20)">20-Day Horizon</button>
        </div>
      </div>
      ${renderRecruiterNotes(res.notes)}
      <div class="grid-kpi">
        <div class="kpi-box"><div class="kpi-label">Live ${_t3XgbHorizon}D Turmoil Prob</div><div class="kpi-val">${ls.live_ensemble_prob_pct}%</div><div class="kpi-sub">${escapeHtml(ls.live_alert)}</div></div>
        <div class="kpi-box"><div class="kpi-label">Purged OOS ROC-AUC</div><div class="kpi-val">${ls.ens_oos_roc_auc}</div><div class="kpi-sub">Mono-XGB: ${ls.xgb_oos_roc_auc} vs VIX: ${ls.vix_oos_roc_auc}</div></div>
        <div class="kpi-box"><div class="kpi-label">Purged OOS Brier Score</div><div class="kpi-val">${ls.ens_oos_brier}</div><div class="kpi-sub">Lower = Better Probability Calibration</div></div>
      </div>
      <div class="grid-2">
        <div>
          <div id="m06-prob-chart" class="plot-box" style="min-height:360px"></div>
          ${renderGraphSummary(res.notes && res.notes.graph_summary)}
        </div>
        <div>
          <div id="m06-shap-chart" class="plot-box" style="min-height:360px"></div>
          <div class="summary-callout"><strong>&#128202; Live TreeSHAP Waterfall (${escapeHtml(ls.as_of_date || "")}):</strong> Positive bars push forward turmoil probability UP; negative bars cool risk DOWN.</div>
        </div>
      </div>
      <div class="grid-2" style="margin-top:16px">
        <div>
          ${renderDataTable(res.benchmark_df || [])}
          ${renderTableSummary(res.notes && res.notes.table_summary)}
        </div>
        <div>
          ${renderDataTable(res.calibration_df || [])}
        </div>
      </div>
    </div>
  `;

  Plotly.newPlot(
    document.getElementById("m06-prob-chart"),
    [
      { type: "scatter", mode: "lines", name: "Hybrid Ensemble Prob (%)", x: tl.map((r) => r.TradeDate), y: tl.map((r) => r.Ensemble_Turmoil_Prob_Pct), line: { color: "#10b981", width: 2.1 } },
      { type: "scatter", mode: "lines", name: "VIX-Only Baseline (%)", x: tl.map((r) => r.TradeDate), y: tl.map((r) => r.VIX_Baseline_Prob_Pct), line: { color: "rgba(148,163,184,0.55)", dash: "dot", width: 1.4 } },
    ],
    darkPlotlyLayout({ yaxis: { title: `Forward ${_t3XgbHorizon}D Turmoil Prob (%)`, range: [0, 100], gridcolor: "rgba(51,65,85,0.45)" } }),
    PLOTLY_CONFIG
  );

  Plotly.newPlot(
    document.getElementById("m06-shap-chart"),
    [
      {
        type: "bar",
        orientation: "h",
        y: localShap.map((r) => `${r.Label} (${r.Today_Value})`),
        x: localShap.map((r) => r.Local_SHAP_LogOdds),
        marker: { color: localShap.map((r) => (r.Local_SHAP_LogOdds >= 0 ? "#f43f5e" : "#10b981")) },
      },
    ],
    darkPlotlyLayout({
      hovermode: "closest",
      margin: { l: 210, r: 20, t: 36, b: 42 },
      xaxis: { title: "Local TreeSHAP Impact (Log-Odds)", gridcolor: "rgba(51,65,85,0.45)" },
    }),
    PLOTLY_CONFIG
  );
}

function changeM06Horizon(hz) {
  _t3XgbHorizon = hz;
  loadActiveT3Model();
}

// ============================================================================
// MODEL 7: STRICT T-1 RIDGE / LASSO INDIA (^NSEI) OVERNIGHT TRANSMISSION
// ============================================================================
async function renderM07(vp) {
  const res = await apiGet("/api/models/m07/india-transmission?tail_days=504");
  const ls = res.live_snapshot || {};
  const wf = (res.live_waterfall_df || []).slice(0, 10).reverse();

  vp.innerHTML = `
    <div class="card">
      <div class="card-title-row">
        <div class="card-title">Model 7: Prior-Day (T-1) Global-to-India Nifty 50 Opening Gap &amp; Transmission</div>
        <span class="badge badge-green">Next Open Gap Cue: ${ls.live_pred_opengap_bps > 0 ? "+" : ""}${ls.live_pred_opengap_bps} bps</span>
      </div>
      ${renderRecruiterNotes(res.notes)}
      <div class="grid-kpi">
        <div class="kpi-box"><div class="kpi-label">9:15 AM Gap OOS R²</div><div class="kpi-val">${ls.gap_ridge_oos_r2_pct}%</div><div class="kpi-sub">Dir Hit: ${ls.gap_ridge_dir_hit_pct}% · Strong Hit: ${ls.gap_ridge_strong_hit_pct}%</div></div>
        <div class="kpi-box"><div class="kpi-label">Full Day OOS R²</div><div class="kpi-val">${ls.c2c_ridge_oos_r2_pct}%</div><div class="kpi-sub">3x Unregularized OLS (2.34%)</div></div>
        <div class="kpi-box"><div class="kpi-label">Mumbai Intraday R²</div><div class="kpi-val">${ls.intraday_ridge_oos_r2_pct}%</div><div class="kpi-sub">Proves Instant Opening Bell Efficiency</div></div>
      </div>
      <div class="grid-2">
        <div>
          <div id="m07-waterfall-chart" class="plot-box" style="min-height:360px"></div>
          ${renderGraphSummary(res.notes && res.notes.graph_summary)}
        </div>
        <div>
          ${renderDataTable(res.efficiency_df || [])}
          ${renderTableSummary(res.notes && res.notes.table_summary)}
        </div>
      </div>
      <div style="margin-top:16px">
        ${renderDataTable((res.coefs_df || []).slice(0, 12))}
      </div>
    </div>
  `;

  Plotly.newPlot(
    document.getElementById("m07-waterfall-chart"),
    [
      {
        type: "bar",
        orientation: "h",
        y: wf.map((r) => `${r.OvernightDriver} [${r.Latest_Global_Move}]`),
        x: wf.map((r) => r.Ridge_OpenGap_Contrib_bps),
        marker: { color: wf.map((r) => (r.Ridge_OpenGap_Contrib_bps >= 0 ? "#10b981" : "#f43f5e")) },
      },
    ],
    darkPlotlyLayout({
      hovermode: "closest",
      margin: { l: 230, r: 20, t: 36, b: 42 },
      xaxis: { title: "Implied Next-Session Opening Gap Contribution (bps)", gridcolor: "rgba(51,65,85,0.45)" },
    }),
    PLOTLY_CONFIG
  );
}

// ============================================================================
// MODEL 8: REGIME-FILTERED ADAPTIVE SAFE-HAVEN BACKTESTER (10 BPS SLIPPAGE)
// ============================================================================
async function renderM08(vp) {
  const res = await apiGet(`/api/models/m08/tactical-backtest?equity_mode=${encodeURIComponent(_t3BtMode)}&slippage_bps=10`);
  const la = res.live_allocation || {};
  const tl = res.timeline_df || [];

  vp.innerHTML = `
    <div class="card">
      <div class="card-title-row">
        <div class="card-title">Model 8: Regime-Filtered Adaptive Safe-Haven Backtester (Net of 10 bps Slippage)</div>
        <div class="control-row">
          ${["GLOBAL_TOP5", "SPY", "INDA"]
            .map(
              (m) =>
                `<button class="sub-pill ${m === _t3BtMode ? "active" : ""}" onclick="changeM08Mode('${m}')">${m}</button>`
            )
            .join("")}
        </div>
      </div>
      ${renderRecruiterNotes(res.notes)}
      <div class="grid-kpi">
        <div class="kpi-box"><div class="kpi-label">Live Tactical Regime</div><div class="kpi-val" style="font-size:1.05rem">${escapeHtml(la.live_regime)}</div><div class="kpi-sub">Composite Score: ${la.composite_turmoil_score}/100</div></div>
        <div class="kpi-box"><div class="kpi-label">Target Equities</div><div class="kpi-val">${la.target_equity_pct}%</div><div class="kpi-sub">Strict T-1 Execution Lag</div></div>
        <div class="kpi-box"><div class="kpi-label">Target Safe Havens</div><div class="kpi-val">${la.target_gld_pct}% GLD / ${la.target_tlt_pct}% TLT</div><div class="kpi-sub">100D SMA Trend-Gated</div></div>
        <div class="kpi-box"><div class="kpi-label">Target Cash Shield</div><div class="kpi-val">${la.target_cash_pct}%</div><div class="kpi-sub">Conservative 0% Cash Floor</div></div>
      </div>
      <div id="m08-wealth-chart" class="plot-box"></div>
      ${renderGraphSummary(res.notes && res.notes.graph_summary)}
      <div style="margin-top:16px">
        ${renderDataTable(res.leaderboard_df || [])}
        ${renderTableSummary(res.notes && res.notes.table_summary)}
      </div>
      <div class="grid-2" style="margin-top:16px">
        <div>${renderDataTable(res.crisis_survival_df || [])}</div>
        <div>${renderDataTable(res.slippage_stress_df || [])}</div>
      </div>
    </div>
  `;

  Plotly.newPlot(
    document.getElementById("m08-wealth-chart"),
    [
      { type: "scatter", mode: "lines", name: "Flagship Adaptive (GLD/TLT/Cash)", x: tl.map((r) => r.TradeDate), y: tl.map((r) => r.Flagship_Adaptive_Wealth), line: { color: "#10b981", width: 2.5 } },
      { type: "scatter", mode: "lines", name: "Buy & Hold Global Top-5", x: tl.map((r) => r.TradeDate), y: tl.map((r) => r.BuyHold_GlobalTop5_Wealth), line: { color: "#38bdf8", width: 1.9 } },
      { type: "scatter", mode: "lines", name: "Static 60/40 Portfolio", x: tl.map((r) => r.TradeDate), y: tl.map((r) => r.Static_60_40_Wealth), line: { color: "#a78bfa", width: 1.6 } },
      { type: "scatter", mode: "lines", name: "Naive VIX>20 (Uncontrolled)", x: tl.map((r) => r.TradeDate), y: tl.map((r) => r.Naive_VIX20_Wealth), line: { color: "#f43f5e", dash: "dot", width: 1.4 } },
    ],
    darkPlotlyLayout({ yaxis: { title: "Net Cumulative Wealth ($100 Start)", gridcolor: "rgba(51,65,85,0.45)" } }),
    PLOTLY_CONFIG
  );
}

function changeM08Mode(mode) {
  _t3BtMode = mode;
  loadActiveT3Model();
}

// ============================================================================
// MODEL 9: RISK-, BUDGET-, AND HORIZON-MATCHED PORTFOLIO COMPANION SIMULATOR
// ============================================================================
async function renderM09(vp) {
  const [uniRes, compRes] = await Promise.all([
    apiGet("/api/models/m09/universe"),
    apiPost("/api/models/m09/companion", _t3CompState),
  ]);
  const assets = uniRes.assets || [];
  const ps = compRes.profile_summary || {};
  const fan = compRes.fan_chart_df || [];

  vp.innerHTML = `
    <div class="card">
      <div class="card-title-row">
        <div>
          <div class="card-title">Model 9: Historical Stress &amp; Zero-Drift Risk Companion (&ldquo;Own Asset A &rarr; Pair with Companion B&rdquo;)</div>
          <span class="latency-tag">Clone-Blocked Crisis Correlation + Ledoit-Wolf + 1,000-Path Zero-Drift Risk Bootstrap (0% Expected Drift &mdash; Not a Return Forecast)</span>
        </div>
      </div>

      <!-- Interactive User Inputs Form -->
      <div class="control-row" style="background:var(--bg-surface-alt);padding:14px;border-radius:10px;border:1px solid var(--border-accent);margin-bottom:16px">
        <label style="font-size:0.78rem;color:#94a3b8">Existing Holding (Asset A):
          <select id="m09-asset-a">
            ${assets
              .map(
                (a) =>
                  `<option value="${escapeHtml(a.Ticker)}" ${a.Ticker === _t3CompState.asset_a ? "selected" : ""}>${escapeHtml(a.Ticker)} — ${escapeHtml(a.AssetName)}</option>`
              )
              .join("")}
          </select>
        </label>
        <label style="font-size:0.78rem;color:#94a3b8">Risk Appetite:
          <select id="m09-risk">
            ${["Conservative", "Moderate", "Aggressive"]
              .map((r) => `<option value="${r}" ${r === _t3CompState.risk_appetite ? "selected" : ""}>${r}</option>`)
              .join("")}
          </select>
        </label>
        <label style="font-size:0.78rem;color:#94a3b8">Budget:
          <input id="m09-budget" type="number" min="100" max="100000000" step="500" value="${_t3CompState.budget}" style="width:125px" />
        </label>
        <label style="font-size:0.78rem;color:#94a3b8">Horizon:
          <select id="m09-horizon">
            ${[1, 3, 5]
              .map((h) => `<option value="${h}" ${h === _t3CompState.horizon_years ? "selected" : ""}>${h} Year${h > 1 ? "s" : ""}</option>`)
              .join("")}
          </select>
        </label>
        <button class="btn-primary" onclick="submitM09Companion()">Optimize Companion B</button>
      </div>

      ${renderRecruiterNotes(compRes.notes)}

      <div class="grid-kpi">
        <div class="kpi-box"><div class="kpi-label">#1 Quantitative Companion B</div><div class="kpi-val">${escapeHtml(ps.top_companion_ticker)}</div><div class="kpi-sub">${escapeHtml(ps.top_companion_name)}</div></div>
        <div class="kpi-box"><div class="kpi-label">Optimal Budget Split</div><div class="kpi-val">${ps.alloc_a_pct}% / ${ps.alloc_b_pct}%</div><div class="kpi-sub">${escapeHtml(ps.currency)}${Number(ps.budget_a || 0).toLocaleString()} + ${escapeHtml(ps.currency)}${Number(ps.budget_b || 0).toLocaleString()}</div></div>
        <div class="kpi-box"><div class="kpi-label">Historical MaxDD Saved</div><div class="kpi-val val-pos">${ps.max_dd_saved_pts > 0 ? "+" : ""}${ps.max_dd_saved_pts} pts</div><div class="kpi-sub">Crisis Corr: ${ps.crisis_corr}</div></div>
        <div class="kpi-box"><div class="kpi-label">${ps.horizon_years}Y P10 Stress Floor Lift</div><div class="kpi-val val-pos">${escapeHtml(ps.currency)}${ps.p10_floor_gain > 0 ? "+" : ""}${Number(ps.p10_floor_gain || 0).toLocaleString()}</div><div class="kpi-sub">Loss Prob Cut: ${ps.loss_prob_cut_pts > 0 ? "+" : ""}${ps.loss_prob_cut_pts} pts</div></div>
      </div>

      <div id="m09-fan-chart" class="plot-box"></div>
      ${renderGraphSummary(compRes.notes && compRes.notes.graph_summary)}

      <div style="margin-top:16px">
        ${renderDataTable(compRes.top5_companions_df || [])}
        ${renderTableSummary(compRes.notes && compRes.notes.table_summary)}
      </div>

      <div class="grid-2" style="margin-top:16px">
        <div>${renderDataTable(compRes.comparison_df || [])}</div>
        <div>${renderDataTable(compRes.crisis_compare_df || [])}</div>
      </div>
      <div class="summary-callout" style="margin-top:14px;border-color:rgba(245,158,11,0.35)">
        <strong>&#9888; Compliance &amp; Hindsight Guardrail:</strong> ${escapeHtml(ps.disclaimer || "")}
      </div>
    </div>
  `;

  Plotly.newPlot(
    document.getElementById("m09-fan-chart"),
    [
      { type: "scatter", mode: "lines", name: `Blended (${ps.asset_a} + ${ps.top_companion_ticker}) P50 Median`, x: fan.map((r) => `M${r.Month}`), y: fan.map((r) => r.Blend_P50), line: { color: "#10b981", width: 2.6 } },
      { type: "scatter", mode: "lines", name: `Blended P10 Worst-Case Floor`, x: fan.map((r) => `M${r.Month}`), y: fan.map((r) => r.Blend_P10), line: { color: "#34d399", dash: "dash", width: 1.8 } },
      { type: "scatter", mode: "lines", name: `100% ${ps.asset_a} Alone P50 Median`, x: fan.map((r) => `M${r.Month}`), y: fan.map((r) => r.SoloA_P50), line: { color: "#38bdf8", width: 2 } },
      { type: "scatter", mode: "lines", name: `100% ${ps.asset_a} Alone P10 Floor`, x: fan.map((r) => `M${r.Month}`), y: fan.map((r) => r.SoloA_P10), line: { color: "#f43f5e", dash: "dot", width: 1.8 } },
    ],
    darkPlotlyLayout({ yaxis: { title: `Zero-Drift Risk Envelope (${ps.currency}, 0% Mean Return)`, gridcolor: "rgba(51,65,85,0.45)" } }),
    PLOTLY_CONFIG
  );
}

function submitM09Companion() {
  const aEl = document.getElementById("m09-asset-a");
  const rEl = document.getElementById("m09-risk");
  const bEl = document.getElementById("m09-budget");
  const hEl = document.getElementById("m09-horizon");
  if (aEl) _t3CompState.asset_a = aEl.value;
  if (rEl) _t3CompState.risk_appetite = rEl.value;
  if (bEl) _t3CompState.budget = Math.max(100, Number(bEl.value) || 10000);
  if (hEl) _t3CompState.horizon_years = Number(hEl.value) || 3;
  loadActiveT3Model();
}