# DMAIC Phase 1 — Project Charter: Global Top-5 Markets Quant & Turmoil Watchdog (Project 2B)

**Project Owner:** Vatsala Kamble  
**Project Code:** Portfolio Project 2B (`global-quant-watchdog`)  
**Start Date:** December 9, 2026  
**Methodology:** Six Sigma DMAIC + 6-Role Enterprise Architecture  
**Deployment Target:** $0/month Free Stack (DuckDB + FastAPI + Dark-Mode Plotly.js on Google Cloud Run + Automated GitHub Actions -> BigQuery Sandbox -> Live Google Data Studio BI Deck)

---

## 1. Executive Problem Statement
* **As-Is Baseline:** Global macro analysts and multi-asset investors monitor US, UK/European, Japanese, Chinese, and Indian equity benchmarks across fragmented charts and news feeds. Because global exchanges close in staggered timezones and observe distinct national holidays—and because Nasdaq and NYSE Arca transitioned to 23×5 weekday trading on December 6, 2026—naive cross-market spreadsheets routinely suffer from **look-ahead bias (data leakage)**, miss sudden **cross-border correlation spikes** during crises, ignore 24/7 weekend liquidity shocks, and incur costly **trading whipsaws** when evaluating tactical signals without slippage.
* **To-Be Target State:** Build a 100% programmatic, zero-leakage, cloud-deployed **Global Top-5 Markets Quant & Turmoil Watchdog** (`2015–Present`) backed by a compact DuckDB Lakehouse (`< 6 MB`) that enforces **strict T-1 timezone alignment**, decomposes US Overnight vs. Core Intraday returns, quantifies cross-market contagion and Granger spillovers in **`< 250 ms`**, detects systemic turmoil via **Multivariate Mahalanobis Distance & Six Sigma SPC**, backtests regime-filtered tactical signals net of **10 bps slippage**, and delivers both an interactive **4-Tab Dark-Mode Console** and a **Live Auto-Refreshing Executive BI Presentation**.

---

## 2. Locked Hybrid Asset Universe (~30 Free `yfinance` Tickers, 2015–Present)

### Layer 1: Top-5 Global Equity Markets (Indices + Liquid ETF Backtest Proxies)
| Region | Primary Index Ticker(s) | Liquid ETF Proxy | Analytical Role |
| :--- | :--- | :--- | :--- |
| **1. United States** | `^GSPC` (S&P 500), `^NDX` (Nasdaq 100) | `SPY`, `QQQ` | Global risk-on/risk-off engine & tech bellwether |
| **2. UK / Europe** | `^FTSE` (FTSE 100), `^GDAXI` (DAX 40) | `EWU`, `VGK` | European industrial, banking & rate sensitivity |
| **3. Japan** | `^N225` (Nikkei 225) | `EWJ` | Yen carry-trade & APAC liquidity barometer |
| **4. China / HK** | `^HSI` (Hang Seng), `000001.SS` (Shanghai) | `FXI` | Emerging-market & policy-shock barometer |
| **5. India (Bridge)** | `^NSEI` (Nifty 50) | `INDA` | Connects global macro contagion directly back to India |

### Layer 2: Six Macro Stress & Safe-Haven Gauges
| Gauge | Ticker | Backtest / Hedge Proxy | Economic Shock Channel |
| :--- | :--- | :--- | :--- |
| **US Fear Index** | `^VIX` | — | Implied 30-day S&P 500 equity panic |
| **US Dollar Index** | `DX-Y.NYB` | — | Global FX liquidity drain on Emerging Markets |
| **US 10-Year Yield** | `^TNX` | `TLT` (20Y+ Treasury ETF) | Global discount-rate gravity & bond safe haven |
| **Gold** | `GC=F` | `GLD` | Crisis safe-haven & inflation hedge |
| **Brent Crude Oil** | `BZ=F` | `USO` | Energy inflation tax (critical for India/Japan/EU) & recession demand gauge |
| **Bitcoin (24/7)** | `BTC-USD` | `BTC-USD` | Speculative dollar liquidity & **Weekend Shock Early-Warning Radar** |

### Layer 3: Five Global Stock Categories (Macro Sector & Factor ETFs)
* `SMH` (Semiconductors / AI Capex), `XLF` (Financials / Credit), `XLE` (Energy), `XLP` (Defensive Consumer Staples), `IWM` (US Small-Cap Breadth).

### Layer 4: Six Systemic Global Bellwether Drill-Down Stocks *(Isolated Outside Core Macro Covariance)*
* `NVDA` (Global AI/Semis), `AAPL` (Global Consumer/China Supply Chain), `JPM` (Global Banking/Rates), `XOM` (US Oil Major), `TSM` (Asia-US Semiconductor Bridge), **`RELIANCE.NS`** (India Oil-to-Telecom Giant — directly bridges Brent Crude `BZ=F` to Nifty 50).

---

## 3. Non-Negotiable Anti-Leakage & Market-Structure Rules
1. **Strict T-1 East/West Lag Rule:** Tokyo (06:30 UTC), Shanghai (07:00 UTC), Hong Kong (08:00 UTC), Mumbai (10:00 UTC), and London/Frankfurt (16:30 UTC) close *before* New York's 4:00 PM ET Official Closing Price (21:00 UTC). Any Western feature predicting an Eastern market on Date `T` MUST use Date `T-1`. Same-day causal transmission is permitted strictly East -> West.
2. **December 6, 2026 Wall Street 23×5 Microstructure Rule:** Although Nasdaq and NYSE Arca launched 23-hour weekday trading (9:00 PM ET–8:00 PM ET next day, with 9:00 PM–midnight ET trades stamped `T+1`), daily EOD bars remain anchored to the **9:30 AM–4:00 PM ET Regular Market Official Closing Price**. DuckDB explicitly engineers `Overnight_Return` (`Open_t / Close_{t-1} - 1`), `Core_Intraday_Return` (`Close_t / Open_t - 1`), and `Is_US_23x5_Era` (`Date >= '2026-12-06'`) to audit post-launch volatility shifts.
3. **24/7 Crypto Calendar Separation:** `BTC-USD` trades 365 days/year (00:00 UTC close). Before joining to the weekday equity calendar, DuckDB extracts a dedicated **`BTC_Weekend_Return`** (Fri 00:00 UTC -> Mon 00:00 UTC) so weekend geopolitical shocks are never silently dropped or leaked.
4. **Holiday Alignment Without Fake Returns:** National holidays are forward-filled strictly for state continuity with `IsTradingDay = False` and `DailyReturn = 0.0` (zero backward-filling).
5. **Chronological Walk-Forward Validation:** Zero random train/test shuffling across all ML and backtesting modules.

---

## 4. Scope & Modular Deliverables

### Phase A — 7 Standalone Analytics Modules (`src/analytics/` — One Analytics = One File)
1. `analytics01_market_pulse.py`: Multi-horizon returns (1M–10Y), underwater drawdowns, & Plotly animated Risk-vs-Return frames.
2. `analytics02_macro_drivers.py`: VIX, USD, US10Y, Gold, Brent Oil, & BTC Weekend shock sensitivity & safe-haven audit.
3. `analytics03_correlation_contagion.py`: Calm (`VIX < 20`) vs. Crisis (`VIX >= 20`) rolling correlation breakdown.
4. `analytics04_granger_spillover.py`: T-1 aligned cross-market Granger Causality & lead-lag shock transmission matrix.
5. `analytics05_crisis_stress_test.py`: Historical crisis replay (2020 COVID, 2022 Inflation/Rates, Aug 2024 Yen Unwind, 2025–2026 Macro/Tariff Shocks).
6. `analytics06_spc_turmoil_control.py`: Six Sigma Shewhart I-MR ($\pm 3\sigma$) global shock control charts & Whipsaw DPMO / COPQ audit.
7. `analytics07_bellwether_drilldown.py`: 6-Bellwether quantitative performance, Macro Shock Stress Betas (incl. Brent -> `RELIANCE.NS` vs. `XOM`), & TTL-cached live `yfinance` headline VADER sentiment.

### Phase B — 9 Standalone AI/ML/Quant Models (`src/models/` — One Model = One File)
1. `model01_mahalanobis_turbulence.py`: Multivariate Global Financial Turbulence Index (Kritzman-Li).
2. `model02_garch_cross_vol.py`: Student-$t$ GARCH(1,1) conditional volatility & dynamic 95% VaR across all 5 markets.
3. `model03_hmm_global_regimes.py`: Hamilton Markov-Switching Global Risk-On / Risk-Off latent regime detector (causal filtered vs. smoothed).
4. `model04_isolation_forest_shocks.py`: Multivariate cross-asset anomaly detector catching hidden decoupling shocks.
5. `model05_pca_global_factors.py`: PCA Global Risk Factors + K-Means market-state clustering.
6. `model06_xgboost_turmoil_clf.py`: Walk-forward calibrated XGBoost 5D/20D global turmoil classifier + TreeSHAP explainability.
7. `model07_ridge_india_transmission.py`: Strict T-1 overnight global-to-India (`^NSEI`) transmission regressor (OLS vs. Ridge vs. Lasso).
8. `model08_tactical_backtester.py`: Regime-filtered tactical allocation engine (Equities vs. Gold/Treasuries/Cash) net of **10 bps slippage** vs. Buy-and-Hold.
9. `model09_portfolio_companion.py`: Risk-, Budget-, and Horizon-Matched Diversification Companion Simulator ("Own Asset A -> Pair with Companion B" via Crisis Correlation + Ledoit-Wolf Shrinkage + Block-Bootstrap Monte Carlo; strictly educational analytics, non-advisory).

### Phase C — Live Web Console & Live Auto-Refreshing BI Deck
* **4-Tab Dark-Mode Cloud Run Console:** Tab 1 (Global Pulse & Macro Radar), Tab 2 (Contagion, Spillover & Bellwether Drill-Down), Tab 3 (9-Model AI/ML & Companion Suite), Tab 4 (Six Sigma Turmoil Control & Unified Watchdog Brief) — with Recruiter Rationale Cards and mandatory Graph & Table Summaries.
* **Live Executive BI Presentation:** Automated weekday GitHub Actions refresh -> DuckDB + BigQuery Sandbox (`WRITE_TRUNCATE` preventing 60-day table expiry) -> Live **Google Data Studio (formerly Looker Studio)** scorecard linked directly from the web app header.

---

## 5. Six Sigma CTQs, Regulatory Guardrails & Out-of-Scope Boundaries
* **CTQ 1 (Latency):** Warm FastAPI responses `< 250 ms` on Google Cloud Run (`min-instances=0`, $0 idle cost).
* **CTQ 2 (Data Integrity):** Zero look-ahead leakage; ingestion defect rate `< 500 DPMO` across all ~30 tickers.
* **CTQ 3 (Backtest Honesty):** Every tactical signal reported gross AND net of `10 bps` round-trip slippage, audited for Whipsaw DPMO and COPQ drag.
* **Regulatory Compliance:** Strictly educational quantitative research using 100% public `yfinance` market data; zero personalized SEBI/SEC buy/sell recommendations.
* **Out of Scope:** Intraday tick/HFT order-book feeds, paid market-data vendors, broker trade-execution APIs, and penny/unverified stocks outside the locked 30-ticker universe.