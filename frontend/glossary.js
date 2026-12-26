/* ==========================================================================
   Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
   Modular Plain-English Glossary, Tool Guide & Hover Tooltips (`glossary.js`)
   ========================================================================== */

const WATCHDOG_GLOSSARY = {
  start: {
    label: "Start Here & Thought Process",
    intro:
      "New to finance, data science, or Six Sigma? This guide explains what this platform answers, why each tool was chosen, and how to read every number in plain English.",
    items: [
      {
        term: "What question does this app answer?",
        where: "Top Banner & All 4 Tabs",
        plain:
          "How stressed are the world's top 5 equity markets today (US, UK/Europe, Japan, China/HK, India), how quickly do Wall Street shocks spill into Asia, and how much does a disciplined risk filter reduce false-alarm trading costs?",
        why:
          "Most dashboards show prices without context. This console pairs market returns with cross-asset macro stress, 9 statistical/ML models, and Six Sigma quality controls in one transparent workflow.",
      },
      {
        term: "How to read the 4 tabs in 60 seconds",
        where: "Main Navigation",
        plain:
          "Tab 1 (Markets) shows who is winning/losing and which macro gauges are stretched. Tab 2 (Contagion) shows how crises spread across borders. Tab 3 (Models) runs 9 specialized risk & India opening-gap engines. Tab 4 (Risk Brief) combines everything into one 0–100 Turmoil Gauge plus Six Sigma governance.",
        why:
          "Layered from high-level executive summary down to model-level verification so both non-technical readers and technical reviewers can inspect at their own depth.",
      },
      {
        term: "End-of-Day (EOD) Public Data Boundary",
        where: "All Charts & /api/health",
        plain:
          "Every price and model uses 100% free, public daily closing bars (one closing price per exchange trading day, 2015–Present). There is no simulated intraday tick feed.",
        why:
          "Keeps the entire pipeline reproducible at $0/month and prevents false claims of live intraday execution. News headlines on Tab 2 are clearly labeled as live RSS feeds.",
      },
      {
        term: "Why combine Finance + Data Science + Six Sigma?",
        where: "Entire Platform",
        plain:
          "Finance defines what makes economic sense, Data Science builds leakage-free models, and Six Sigma measures defect rates (whipsaws, slippage drag, schema errors) like a quality engineering lab.",
        why:
          "Real-world analytics rarely fail because of fancy math—they fail from silent data drift, look-ahead bias, and noisy false alarms.",
      },
    ],
  },
  finance: {
    label: "Finance & Markets",
    intro:
      "Plain-English definitions of every return, risk, and market-structure metric shown across Tabs 1–4.",
    items: [
      {
        term: "Base-100 Normalized Race",
        where: "Tab 1 · Chart 1",
        plain:
          "Starts every market at 100 on the first day of your chosen date window. A reading of 115 means +15% gain; 92 means -8% loss.",
        why:
          "Lets you compare Nifty 50 (~24,000 pts) and S&P 500 (~6,000 pts) fairly on the exact same scale.",
      },
      {
        term: "Absolute % Return vs. CAGR (%)",
        where: "Tab 1 · Scorecard",
        plain:
          "Short windows (1D to 1Y, YTD) show exact simple % change. Longer multi-year windows (3Y, 5Y, Full) show CAGR—the smooth yearly compounding rate that takes you from start to finish.",
        why:
          "We never annualize windows shorter than 1 year because annualizing a tiny 5-day rally produces misleading triple-digit numbers.",
      },
      {
        term: "Price Return vs. Total Return (DAX vs. Cash Indices)",
        where: "Tab 1 · Return Basis Column",
        plain:
          "Most cash indices (S&P 500, FTSE 100, Nifty 50, Nikkei) track stock prices only (excluding dividends). Germany's DAX 40 natively reinvests dividends (Total Return). ETFs (SPY, EWU, INDA) also include dividend adjustments.",
        why:
          "Comparing DAX directly to FTSE without noting dividends overstates Germany's lead. Switch the Scorecard layer to Equity_ETF for apples-to-apples dividend-adjusted comparisons.",
      },
      {
        term: "Max Drawdown (Max DD) & Current DD",
        where: "Tab 1, Tab 2, Tab 3",
        plain:
          "The steepest peak-to-trough percentage drop an investor would have endured from the highest prior peak. Current DD shows how far below its all-time high an asset sits today.",
        why:
          "Volatility treats big rallies and crashes the same; Drawdown measures the actual pain of losses.",
      },
      {
        term: "Sharpe Ratio & All-N Sortino Ratio (rf = 0%)",
        where: "Tab 1, Tab 2, Tab 3",
        plain:
          "Sharpe = return earned per unit of total volatility. Sortino = return earned per unit of downside (losing-day) volatility only, averaged across all N trading days. Higher is better.",
        why:
          "We use a 0% excess-return floor across multi-currency indices (USD, INR, JPY, GBP, EUR, CNY) so a single US interest rate doesn't distort foreign markets.",
      },
      {
        term: "Basis Points (bps) & Slippage (10 bps)",
        where: "Tab 2, Tab 3, Tab 4",
        plain:
          "100 basis points = 1.00% (so 10 bps = 0.10%). Slippage models realistic real-world trading friction (bid-ask spread + market impact) every time a strategy trades.",
        why:
          "Ignoring trading costs makes noisy strategies look artificially profitable on paper.",
      },
      {
        term: "Safe Haven vs. Defensive Equity & Crash Beta",
        where: "Tab 1 · Safe Haven Audit",
        plain:
          "Crash Beta measures how much an asset moves on the S&P 500's worst 5% crash days. A True Safe Haven (like TLT) rises when stocks crash (negative beta). Defensive Equity (like Consumer Staples XLP, beta ~0.53) still falls, but roughly half as hard as the market.",
        why:
          "Prevents confusing a lower-beta stock sector with a crisis hedge that actually rises during panics.",
      },
      {
        term: "VIX, DXY & US 10Y Yield (^TNX)",
        where: "Tab 1 · Macro Radar",
        plain:
          "VIX is Wall Street's 'fear gauge' priced by options traders. DXY tracks US Dollar strength (a surging dollar tightens global liquidity). ^TNX is the 10-year US Treasury interest rate.",
        why:
          "Equity crashes rarely start in stocks alone—stress usually flashes first in bond yields, currency liquidity, or options volatility.",
      },
    ],
  },
  ds: {
    label: "Data Science & ML",
    intro:
      "How our 9 models prevent look-ahead bias, handle fat-tailed market data, and explain every prediction.",
    items: [
      {
        term: "Strict T-1 Cross-Timezone Lag (Anti-Leakage)",
        where: "Pipeline, Tab 2, Model 7",
        plain:
          "Because Wall Street closes hours after Mumbai and Tokyo have already shut for the day, predicting India on Day T is only allowed to see US/European closes from Day T-1.",
        why:
          "Using same-day US returns to 'predict' India is a classic time-zone leak that creates fake accuracy.",
      },
      {
        term: "252-Day Rolling Z-Score (+Spike vs. -Selloff)",
        where: "Tab 1 · Macro Stress Radar",
        plain:
          "Measures how many standard deviations today's level sits above (+) or below (-) its past 1-year (252 trading day) average. Beyond ±2.0σ signals an unusual dislocation.",
        why:
          "Unlike raw 11-year price percentiles—which mislabel trending assets like Gold or Bitcoin—rolling Z-scores stay grounded to the current year's regime.",
      },
      {
        term: "Student-t GARCH(1,1) Volatility (Model 2)",
        where: "Tab 3 · Model 2",
        plain:
          "Estimates today's evolving market turbulence by reacting quickly to recent shocks, using a fat-tailed Student-t curve instead of a normal bell curve.",
        why:
          "Market shocks cluster together (calm weeks followed by stormy weeks) and have far fatter crash tails than normal distributions assume.",
      },
      {
        term: "Hamilton Markov-Switching HMM (Model 3)",
        where: "Tab 3 · Model 3",
        plain:
          "A statistical regime detector that estimates the daily probability that global markets are in a 'Calm / Risk-On' state versus a 'Turbulent / Risk-Off' state using strictly causal (filtered) probabilities.",
        why:
          "Helps separate normal daily dips from genuine multi-week stress regimes without peeking at future prices.",
      },
      {
        term: "Timestamp-Purged Walk-Forward CV (Model 6)",
        where: "Tab 3 · Model 6",
        plain:
          "Trains models only on past years, enforces a gap (purge) so multi-day future targets cannot overlap the test start date, and tests strictly forward in time.",
        why:
          "Standard random train/test splits leak neighboring days in financial time series and wildly overstate model accuracy.",
      },
      {
        term: "Monotonic XGBoost + Exact TreeSHAP (Model 6)",
        where: "Tab 3 · Model 6",
        plain:
          "Gradient-boosted decision trees constrained to obey economic logic (e.g., higher VIX cannot lower risk), paired with TreeSHAP to decompose each day's risk score into exact feature contributions.",
        why:
          "VIX alone captures most implied stress (0.767 AUC); this overlay benchmarks incremental cross-asset lift and makes the model transparent rather than a black box.",
      },
      {
        term: "India Opening Gap vs. Intraday OOS R² (Model 7)",
        where: "Tab 3 · Model 7 & Top Brief",
        plain:
          "Regularized Ridge/Lasso regression tests how much of Nifty 50's move is predictable from prior-day global closes. Out-of-sample, global cues explain ~25% of the 9:15 AM opening gap, dropping to ~0% after the open.",
        why:
          "Empirically demonstrates market efficiency: overnight global news gets priced almost instantly at the 9:15 AM opening bell.",
      },
      {
        term: "Zero-Drift Moving Block Bootstrap (Model 9)",
        where: "Tab 3 · Model 9",
        plain:
          "Resamples 10-day chunks of historical returns (preserving real crash clustering) after centering average returns at 0% so past bull runs (like NVIDIA) are never projected as future wealth guarantees.",
        why:
          "Measures honest downside risk reduction (bad-luck P10 loss floor) without recency-bias return hype.",
      },
    ],
  },
  sixsigma: {
    label: "Six Sigma & Cloud",
    intro:
      "How industrial quality engineering (Six Sigma DMAIC) and modern $0 cloud infrastructure keep this platform auditable and fast.",
    items: [
      {
        term: "DMAIC (Define, Measure, Analyze, Improve, Control)",
        where: "Tab 4 · Governance & docs_consulting/",
        plain:
          "A 5-stage structured problem-solving lifecycle: define the scope, measure baseline data quality, analyze root causes, build improvements, and lock in automated controls.",
        why:
          "Turns a one-off data project into a repeatable, documented engineering system with full audit traceability.",
      },
      {
        term: "CTQ (Critical to Quality)",
        where: "Tab 1 KPI & /api/health",
        plain:
          "Measurable pass/fail performance standards that matter to end users—such as < 250 ms warm API latency, 0.00% leakage, and exact cross-table return parity.",
        why:
          "Replaces vague 'it works on my laptop' claims with concrete, testable acceptance criteria.",
      },
      {
        term: "DPMO (Defects Per Million Opportunities)",
        where: "Tab 4 · SPC & Whipsaw Audit",
        plain:
          "Standardizes how often defects happen (such as missing data cells, -3σ shock days, or <=20-day losing whipsaw trades) per 1,000,000 opportunities.",
        why:
          "Lets you compare defect reduction cleanly across strategies and datasets of different lengths.",
      },
      {
        term: "COPQ (Cost of Poor Quality)",
        where: "Tab 4 · Slippage COPQ Audit",
        plain:
          "The measurable financial cost caused by noisy, low-quality signals—here measured as annualized basis points lost to trading slippage from unnecessary false-alarm whipsaw trades.",
        why:
          "Translates statistical signal filtering directly into tangible cost savings (cutting slippage drag by ~60%).",
      },
      {
        term: "Shewhart I-MR (±3σ Control Limits) & Cpk",
        where: "Tab 4 · Control Charts",
        plain:
          "Control charts separate normal day-to-day market noise from extreme 'special-cause' shocks outside ±3σ limits. Cpk measures how reliably a market stays inside a ±2% daily lane.",
        why:
          "Clearly disclosed as in-sample descriptive baselines on fat-tailed equity returns (not forward trading signals).",
      },
      {
        term: "Poka-Yoke (Mistake-Proofing) & SR 26-2–Aligned Validation (Apr 2026)",
        where: "CI/CD & docs_consulting/05_...",
        plain:
          "Automated tests that deliberately inject broken inputs (stale dates, corrupted values, missing columns) to verify our code catches errors loudly instead of failing silently, inspired by Federal Reserve SR 26-2 model risk principles (which superseded SR 11-7 in April 2026).",
        why:
          "Honestly framed as developer self-validation & automated regression gates (since formal regulatory bank sign-off requires an independent second-line validator).",
      },
      {
        term: "DuckDB + FastAPI + Cloud Run + BigQuery Sandbox",
        where: "System Architecture",
        plain:
          "DuckDB stores all 35 assets in a fast local analytical database (~27 MB). FastAPI serves 25 read-only endpoints with in-memory TTL caching on serverless Google Cloud Run (scales to zero when idle = $0/mo), while GitHub Actions refreshes BigQuery + Looker Studio.",
        why:
          "Delivers fast interactive analytics and dual-tier BI reporting on a 100% free, reproducible open-source stack.",
      },
    ],
  },
};

const COL_TOOLTIPS = {
  ReturnBasis: "Total Return includes reinvested dividends (DAX 40 & ETFs); Price Return tracks index price only (S&P 500, FTSE, Nifty, Nikkei).",
  CAGR_1Y_Pct: "Exact trailing 1-year return (synchronized to Chart 1 to 0.00%). Never annualized below 1 year.",
  CAGR_5Y_Pct: "Compound Annual Growth Rate over trailing 5 years.",
  CAGR_Full_Pct: "Compound Annual Growth Rate across full available history (2015–Present).",
  AnnVol_Pct: "Annualized standard deviation of daily returns (higher = bumpier ride).",
  Sharpe: "Return per unit of total volatility (rf = 0.0% across multi-currency markets).",
  Sortino: "Return per unit of downside-only volatility across all N trading days (rf = 0.0%).",
  MaxDD_Pct: "Worst peak-to-trough percentage drop in the period.",
  CurrentDD_Pct: "Current percentage distance below the asset's prior peak.",
  Calmar: "Full CAGR divided by absolute Max Drawdown.",
  TrendState: "Whether the latest close sits above or below its 200-day Simple Moving Average.",
  Pct_252D: "Percentile rank of today's level strictly within the trailing 1 year (252 trading days).",
  ZScore_252D: "Standard deviations above (+) or below (-) the trailing 252-day mean.",
  Crash_Beta_vs_SP500: "Asset's average move divided by S&P 500's drop on the worst 5% crash days (<0 = Safe Haven, <0.75 = Defensive).",
  Outbound_DeltaR2_Sum: "Total gross explanatory power (ΔR²) exported by this market to all 7 global peers.",
  Inbound_DeltaR2_Sum: "Total explanatory power (ΔR²) absorbed by this market from global peers.",
  Net_Spillover_Score: "Strict T-1..T-3 Outbound ΔR² minus Inbound ΔR² (positive = net shock exporter; negative = net receiver).",
  Mean_Outbound_FStat: "Average multi-lag (T-1..T-3) Granger F-statistic exported to all 7 global peers.",
  Sig_Out_Edges: "Count of peer markets (out of 7) significantly Granger-caused at p < 0.01.",
  Cpk_2PctLane: "Six Sigma Process Capability inside a ±2.0% daily return lane (higher = calmer market).",
  Downside_Shock_DPMO: "Defects Per Million Opportunities: frequency of extreme negative -3σ daily shocks.",
  Avg_Whipsaw_DPMO: "Losing short-term round-trip trades (<=20 trading days) per 1,000,000 evaluated trading days.",
  Avg_Slippage_COPQ_bps_yr: "Cost of Poor Quality: annualized basis points lost to 10 bps trading slippage.",
  Whipsaw_Defects: "Count of losing short-term round-trip trades lasting <= 20 trading days.",
};

let _glossaryActiveCat = "start";

function openGlossaryModal(initialCat = "start") {
  _glossaryActiveCat = WATCHDOG_GLOSSARY[initialCat] ? initialCat : "start";
  let modal = document.getElementById("glossary-modal-root");
  if (!modal) {
    modal = document.createElement("div");
    modal.id = "glossary-modal-root";
    document.body.appendChild(modal);
  }
  renderGlossaryModal("");
  document.body.style.overflow = "hidden";
}

function closeGlossaryModal() {
  const modal = document.getElementById("glossary-modal-root");
  if (modal) modal.innerHTML = "";
  document.body.style.overflow = "";
}

function switchGlossaryCat(catKey) {
  _glossaryActiveCat = catKey;
  const searchEl = document.getElementById("glossary-search-input");
  renderGlossaryModal(searchEl ? searchEl.value : "");
}

function filterGlossary(query) {
  renderGlossaryModal(query || "");
}

function renderGlossaryModal(searchQuery = "") {
  const modal = document.getElementById("glossary-modal-root");
  if (!modal) return;
  const q = searchQuery.trim().toLowerCase();

  let items = [];
  let introText = "";
  if (q) {
    introText = `Showing matching terms across all 4 guides for "${searchQuery.trim()}":`;
    Object.values(WATCHDOG_GLOSSARY).forEach((cat) => {
      cat.items.forEach((it) => {
        const hay = `${it.term} ${it.plain} ${it.why} ${it.where}`.toLowerCase();
        if (hay.includes(q)) items.push(Object.assign({ category: cat.label }, it));
      });
    });
  } else {
    const active = WATCHDOG_GLOSSARY[_glossaryActiveCat];
    introText = active.intro;
    items = active.items.map((it) => Object.assign({ category: active.label }, it));
  }

  const tabsHtml = Object.entries(WATCHDOG_GLOSSARY)
    .map(
      ([k, v]) =>
        `<button class="sub-pill ${!q && k === _glossaryActiveCat ? "active" : ""}" onclick="switchGlossaryCat('${k}')">${escapeHtml(v.label)}</button>`
    )
    .join("");

  const cardsHtml =
    items.length === 0
      ? `<div class="loader-box">No glossary terms matched "${escapeHtml(searchQuery)}". Try searching "Sharpe", "DPMO", "GARCH", or "T-1".</div>`
      : items
          .map(
            (it) => `
          <div class="glossary-card">
            <div class="glossary-card-head">
              <div class="glossary-term">${escapeHtml(it.term)}</div>
              <span class="badge badge-neutral">${escapeHtml(it.where)}</span>
            </div>
            <div class="glossary-plain"><strong>In plain English:</strong> ${escapeHtml(it.plain)}</div>
            <div class="glossary-why"><strong>Why we use it here:</strong> ${escapeHtml(it.why)}</div>
          </div>
        `
          )
          .join("");

  modal.innerHTML = `
    <div class="glossary-backdrop" onclick="if(event.target===this) closeGlossaryModal()">
      <div class="glossary-modal" role="dialog" aria-modal="true" aria-label="Glossary and Guide">
        <div class="glossary-header">
          <div>
            <div class="glossary-title">&#128214; Plain-English Glossary &amp; Architecture Guide</div>
            <div class="glossary-sub">Designed for finance, data science, Six Sigma, and curious first-time visitors alike</div>
          </div>
          <button class="glossary-close" onclick="closeGlossaryModal()" aria-label="Close Glossary">&times;</button>
        </div>
        <div class="glossary-toolbar">
          <div class="control-row">${tabsHtml}</div>
          <input
            id="glossary-search-input"
            class="glossary-search"
            type="search"
            placeholder="Search any term (e.g. COPQ, Sharpe, GARCH, T-1, DAX, CTQ)..."
            value="${escapeHtml(searchQuery)}"
            oninput="filterGlossary(this.value)"
          />
        </div>
        <div class="glossary-intro">${escapeHtml(introText)}</div>
        <div class="glossary-grid">${cardsHtml}</div>
      </div>
    </div>
  `;

  if (q) {
    const inp = document.getElementById("glossary-search-input");
    if (inp) {
      inp.focus();
      inp.setSelectionRange(inp.value.length, inp.value.length);
    }
  }
}

function renderTermTip(label, tipText) {
  if (!tipText) return escapeHtml(label);
  return `<span class="term-tip" tabindex="0" data-tip="${escapeHtml(tipText)}">${escapeHtml(label)} <span class="info-dot">&#9432;</span></span>`;
}

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeGlossaryModal();
});