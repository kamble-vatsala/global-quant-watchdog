# Global Top-5 Markets Quant & Turmoil Watchdog (`v2.1`)

**An end-to-end quantitative risk, cross-market contagion, 9-model econometric/ML, and Six Sigma SPC monitoring prototype** covering **35 global market assets** across the **US, UK/Europe, Japan, China/HK, and India** (`2015–Present`), built on a 100% free open-source stack.

> **Educational Analytics Only — Not Investment Advice:** Uses 100% public end-of-day (EOD) market data. US closes are lagged 1 trading day (`T-1`) for Asia/India to prevent timezone leakage, and tactical backtests include `10 bps` one-way trading slippage.

---

## Live Deployments & Verification Links

| Layer | Live Link | What It Verifies / Shows |
| :--- | :--- | :--- |
| **Interactive Dark-Theme Web App** | **[https://global-quant-watchdog-kamblevatsala.cloud.run/](https://global-quant-watchdog-kamblevatsala.cloud.run/)** | 4-Tab Plotly console (`Markets`, `Contagion`, `Models`, `Risk Brief`), custom EOD date pickers, hover tooltips & searchable plain-English Glossary |
| **FastAPI OpenAPI Explorer** | **[https://global-quant-watchdog-kamblevatsala.cloud.run/docs](https://global-quant-watchdog-kamblevatsala.cloud.run/docs)** | 25 read-only `GET` endpoints + 1 Pydantic-bounded stateless `POST` simulator (no public write/retrain endpoints) |
| **Health, Freshness & CTQ Probe** | **[https://global-quant-watchdog-kamblevatsala.cloud.run/api/health](https://global-quant-watchdog-kamblevatsala.cloud.run/api/health)** | Verifies DuckDB readiness (`35` assets), `latest_market_date`, `data_age_days`, `is_stale` alert, and `< 250 ms` warm CTQ |
| **Executive BI Deck (Looker Studio)** | **[Live 4-Page Looker Studio Dashboard](https://lookerstudio.google.com/reporting/be6b77a7-f4b3-4816-876f-c149a981f08e)** | Backed by 6 Gold BigQuery Sandbox marts (`128` verified fields) generated from the same unified brief logic |
| **Audit Trail & Automated CI Runs** | **[DMAIC CAPA Log (`05_DMAIC`)](docs_consulting/05_DMAIC_Control_and_Damage_Control.md)** · **[GitHub Actions](https://github.com/kamble-vatsala/global-quant-watchdog/actions)** | Full log of `16` closed CAPAs (Rounds 1–4, including external peer-review fixes) and live `10/10` CI/CD regression runs |

---

## Core Empirical Findings & Engineering Controls

* **India Global Transmission & Market Efficiency (`M07`):** Prior-day (`T-1`) global closes (including settled Friday-to-Monday 24/7 Bitcoin weekend moves) explain **`~24.8%` out-of-sample R²** of Nifty 50's **9:15 AM IST Opening Gap**, dropping to **`~7.0%`** on Full-Day returns and **`~-0.5%`** on Post-Open Intraday trading—empirically showing that global news gets priced almost immediately at the Mumbai open.
* **Cost of False Signals — Whipsaw DPMO & Slippage COPQ (`A06` & `M08`):**
  * Across 7 US-listed global ETFs on an independent NYSE 252-day calendar (`10 bps` slippage, `rf = 0.0%`), upgrading from a standard 200D SMA trend filter to a regime-filtered cooldown (`50/200 + VIX < 28 + 10D Hold`) cuts annual slippage drag (**COPQ**) by **`~60%`** (`85.0 -> 33.8 bps/yr`) and cuts short-term (`<= 20D`) whipsaw defects sharply.
  * In the 6-strategy tactical backtester (`M08`), the adaptive safe-haven sleeve (`GLD/TLT/Cash`, Day-0 Cash init) cuts `<= 20D` whipsaws by **`~71%`** vs. a naive `VIX > 20` trigger.
* **SR 11-7–Aligned Self-Validation & `7/7` Poka-Yoke Regression Gate (`verify_all_outputs.py`):** Inspired by Federal Reserve SR 11-7 model risk principles (framed transparently as **developer self-validation and automated regression testing**, not an independent regulatory bank audit). Every CI run executes `10/10` gates: cross-mart date sync, independent NYSE calendar coverage (`SPY missing = 0`), cell-level `BronzeDPMO = 0.00`, `7/7` active Poka-Yoke controls (stale-date rejection, 5% ETF outage rejection, OHLC cell cap, closed-form All-N Sortino parity, `0.00%` 8-index 1Y parity, `XLP` Crash Beta classification, and Zero-Drift `M09` protection), and exact ordered BigQuery schema parity.

---

## 9-Model Inventory, Simple Baselines & Known Limits

| Model | File (`src/models/`) | Question Answered | Simple Baseline | Empirical Proof / Key Output | Key Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **M01** | `model01_mahalanobis_turbulence.py` | Are cross-market correlations breaking today? | Rolling univariate vol | Expanding Ledoit-Wolf Mahalanobis percentile | Backward-looking EOD covariance |
| **M02** | `model02_garch_cross_vol.py` | Is volatility accelerating across 18 global assets? | 20D historical std | Student-t GARCH(1,1) + 80/20 OOS QLIKE & 95% VaR | Assumes stationary GARCH parameters |
| **M03** | `model03_hmm_global_regimes.py` | Are global equities in a Calm or Risk-Off regime? | Static VIX threshold | Strictly causal (filtered) Hamilton 2-state HMM | Lagged transitions during sudden crashes |
| **M04** | `model04_isolation_forest_shocks.py` | Are multi-asset moves structurally anomalous? | Linear Z-score | Walk-forward non-linear cross-asset anomaly score | Unsupervised (flags unusual rallies too) |
| **M05** | `model05_pca_global_factors.py` | Which past market eras resemble today? | Correlation table | PCA risk factors + K-Means historical analogs | Historical analogs do not repeat identically |
| **M06** | `model06_xgboost_turmoil_clf.py` | Which cross-asset drivers explain 5D/20D stress? | VIX-Only & 20D Vol | Timestamp-purged Monotonic XGB + exact TreeSHAP (`0.00e+00` err); incremental lift over VIX (`~0.78` vs `0.77`) | EOD attribution overlay; cannot foresee unpriced overnight exogenous shocks |
| **M07** | `model07_ridge_india_transmission.py` | How do prior-day global moves hit Nifty 50? | Zero / AR(1) lag | Strict `T-1` Ridge/Lasso + Campbell–Thompson OOS R² (`~24.8%` Open Gap vs `~-0.5%` Intraday) | Public EOD lower bound; excludes paid pre-open GIFT Nifty & intraday USD/INR |
| **M08** | `model08_tactical_backtester.py` | Does regime filtering cut drawdowns & slippage? | Buy & Hold, 60/40, Naive VIX>20 | 6-strategy backtest (10 bps slippage, `rf = 0%`, All-N Sortino, `<= 20D` whipsaws) | Dev-era rule thresholds; stylized uniform slippage |
| **M09** | `model09_portfolio_companion.py` | How much does Companion B shrink tail risk? | 100% Solo Asset A | Clone-blocked Ledoit-Wolf + 1,000-path **Zero-Drift** Block Bootstrap + 4-crisis replay | Zero-drift (`0%` mean) risk envelope only — **not** a future return forecast |

*(Supported by 7 standalone analytical modules in `src/analytics/`: `A01` Market Pulse & Custom EOD Race, `A02` 6 Macro Stress Gauges & Crash Beta Safe Havens, `A03` Calm vs. Crisis Contagion, `A04` Gross vs. Net Granger Spillover, `A05` 5-Crisis Stress Replay, `A06` Shewhart ±3σ SPC & COPQ, and `A07` Systemic Bellwethers & Live RSS News.)*

---

## Two-Tier Free Cloud Architecture (`$0/mo` Guardrails)

```text
                       [ Public EOD Market Feeds: 35 Global Assets ]
                                           |
              +----------------------------+----------------------------+
              |                                                         |
              v                                                         v
   [ TIER 1: BATCH BI PIPELINE ]                         [ TIER 2: INTERACTIVE WEB & API ]
   GitHub Actions (Daily CI/CD)                          GitHub `main` -> Cloud Build
     1. fetch_global_markets.py (Bronze Parquet)           1. Non-root Python 3.11 Dockerfile
     2. build_quant_lakehouse.py (DuckDB + NYSE Cal)       2. Fresh DuckDB Lakehouse
     3. export_bi_marts.py (6 Explicit-Schema Marts)       3. FastAPI + Pre-Warmed Tab 1 & 9-Model Cache
     4. verify_all_outputs.py (10/10 Gates, 7/7 PY)        4. Google Cloud Run (Scale-to-Zero)
              |                                               Min=0 | Max=3 | Request-Based
              v                                                         |
     Google BigQuery Sandbox (128 Verified Fields)                      v
              |                                          HTTPS Custom Domain (.cloud.run)
              v                                            - Dark-Theme 4-Tab Console + Glossary (/)
     Looker Studio (4-Page Executive BI Deck)              - Read-Only OpenAPI Swagger Docs (/docs)
```

---

## Local Quickstart

```bash
# 1. Create & activate Python 3.11 virtual environment
python -m venv venv
venv\Scripts\activate            # Windows PowerShell (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

# 2. Fetch fresh public EOD data & build the DuckDB lakehouse
python src/pipeline/fetch_global_markets.py
python src/pipeline/build_quant_lakehouse.py

# 3. Export 6 Gold BI Marts & run the local 9/9 verification gate (7/7 Poka-Yoke controls)
python src/pipeline/export_bi_marts.py
python src/pipeline/verify_all_outputs.py --from-csv

# 4. Run 24/24 FastAPI smoke tests or launch the local Dark-Theme Web App
python -m src.api.test_api_smoke
uvicorn src.api.main:app --reload --port 8080
```

---

## Known Limitations, Operational Guardrails & Engineering Role of AI

* **Warm vs. Cold-Start Latency:** Google Cloud Run scales to zero (`Min=0`, `Max=3`) to stay strictly at `$0/month`. After idle periods, the first cold-start request takes **~4–8 seconds** while the container boots and pre-warms Tab 1; subsequent warm API requests serve under the **`< 250 ms` CTQ** target.
* **Data Freshness & Dual-Tier Sync:** Tier 1 (BigQuery/Looker Studio) refreshes via scheduled GitHub Actions, while Tier 2 (Cloud Run's embedded DuckDB) refreshes on `main` pushes/rebuilds. Both surfaces display an explicit **`EOD As-Of` date**, and `/api/health` flags `is_stale: true` if data exceeds 4 calendar days. BigQuery Sandbox enforces free-tier quotas (1 TB/mo queries, no DML); if Sandbox limits were ever hit, the DuckDB + Cloud Run app continues operating independently.
* **Finance & Statistical Boundaries:** Cash equity indices (`^GSPC`, `^FTSE`, `^NSEI`, `^N225`) are **Price Return** (excluding dividends), while Germany's `^GDAXI` natively includes dividends (**Total Return**) — labeled explicitly via `ReturnBasis` (use `Equity_ETF` for dividend-adjusted comparisons). All multi-currency Sharpe and All-N Sortino ratios use `rf = 0.0%`. Shewhart `±3σ` SPC limits are in-sample descriptive baselines on fat-tailed returns. US 23×5 extended-hours results (`n ≈ 11` post-Dec 6 sessions) are explicitly flagged as a low-power pilot. Tactical thresholds in `M08`/`A06` reflect dev-era calibration; true untouched prospective tracking starts post-Dec 2026.
* **Engineering Workflow & Role of AI:** Architecture, problem framing, Six Sigma DMAIC governance, market-domain selection, deployment operations, and final QA sign-off were driven by the author; AI assistants were used transparently as coding accelerators and adversarial code/UX red-team reviewers (alongside independent human peer review, whose findings are logged in `CAPA-11` through `CAPA-16` inside `docs_consulting/05_DMAIC_Control_and_Damage_Control.md`).
