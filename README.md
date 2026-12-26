# Global Quant & Turmoil Watchdog (`v2.2`)

**What do global markets signal for India's Nifty 50 open — and how stressed are the world's top 5 markets today?**

An end-to-end quantitative risk, cross-market contagion, 9-model econometric/ML, and Six Sigma SPC monitoring prototype covering **35 global market assets** across the **US, UK/Europe, Japan, China/HK, and India** (`2015–Present`) on a 100% free open-source stack.

> **Headline Empirical Finding (`M07`):** Prior-day (`T-1`) global closes (including settled 24/7 Friday-to-Monday Bitcoin moves) explain **`~24.7%` out-of-sample R²** of Nifty 50's **9:15 AM IST Opening Gap** — dropping to **`~6.9%`** on Full-Day returns and **`~-0.5%`** on Post-Open Intraday trading. Global shocks are priced almost immediately at the Mumbai opening bell rather than remaining tradable after the open.

> **Educational Analytics Only — Not Investment Advice:** Uses 100% public end-of-day (EOD) market data (`Yahoo Finance EOD` + separate live RSS headlines on Tab 2). US closes are lagged 1 trading day (`T-1`) for Asia/India to prevent timezone leakage, and tactical backtests include `10 bps` one-way slippage.

---

## Live Deployments & Verification Links

| Layer | Live Link | What It Shows / Verifies |
| :--- | :--- | :--- |
| **Interactive Dark-Theme Web App** | **[https://global-quant-watchdog-kamblevatsala.cloud.run/](https://global-quant-watchdog-kamblevatsala.cloud.run/)** | 4-Tab Plotly console (`Markets`, `Contagion`, `Models`, `Risk Brief`), custom EOD date pickers, compact/full tables & plain-English Glossary |
| **FastAPI OpenAPI Explorer** | **[https://global-quant-watchdog-kamblevatsala.cloud.run/docs](https://global-quant-watchdog-kamblevatsala.cloud.run/docs)** | 25 read-only `GET` endpoints + 1 Pydantic-bounded stateless `POST` risk simulator |
| **Health, Freshness & CTQ Probe** | **[https://global-quant-watchdog-kamblevatsala.cloud.run/api/health](https://global-quant-watchdog-kamblevatsala.cloud.run/api/health)** | Live `latest_market_date`, `last_refreshed_utc`, `data_age_days`, `is_stale` alert & `< 250 ms` warm CTQ |
| **Executive BI Deck (Looker Studio)** | **[Live 4-Page Looker Studio Dashboard](https://lookerstudio.google.com/reporting/be6b77a7-f4b3-4816-876f-c149a981f08e)** | Backed by 6 Gold BigQuery Sandbox marts (`128` explicit-schema fields) refreshed via GitHub Actions |
| **CAPA Audit Log & CI Runs** | **[DMAIC CAPA Log (`05_DMAIC`)](docs_consulting/05_DMAIC_Control_and_Damage_Control.md)** · **[GitHub Actions](https://github.com/kamble-vatsala/global-quant-watchdog/actions)** | Transparent log of `22` closed CAPAs (human peer review + AI-assisted review) & automated CI/CD runs |

---

## Automated Verification & Governance (`SR 26-2–Aligned Self-Validation`)

Inspired by **Federal Reserve SR 26-2** (*Revised Guidance on Model Risk Management*, April 2026, superseding SR 11-7) — framed transparently as **developer self-validation and automated CI/CD regression testing**, not a formal second-line bank audit:

* **Standardized Verification Gates (`9/9` Local | `10/10` Cloud):** Every `verify_all_outputs.py` run executes 9 local gates (cross-mart date sync, 7-pillar bounds, 35-asset + GARCH completeness, timeline/wealth parity, 5-crisis recovery, ML/SHAP/India/M8 benchmarks, SPC/COPQ/All-N Sortino reconciliation, independent NYSE calendar + `0.00` cell-level `BronzeDPMO`, and **Gate 9: `9/9` active Poka-Yoke regression controls**) plus **Gate 10** (exact ordered `128`-field BigQuery schema parity in cloud CI).
* **Full API Smoke Suite in CI:** GitHub Actions also runs `python -m src.api.test_api_smoke` (**`24/24` HTTP 200 & `< 250 ms` warm CTQ**) on every refresh.
* **Cost of False Signals (`A06` & `M08`):** Across 7 US-listed global ETFs on an independent NYSE 252-day calendar (`10 bps` slippage, `rf = 0.0%`), upgrading from standard 200D SMA trend to a regime-filtered cooldown (`50/200 + VIX < 28 + 10D Hold`) cuts annual slippage drag (**COPQ**) by **`~60%`** (`84.8 -> 33.9 bps/yr`). In the 6-strategy backtester (`M08`), the adaptive safe-haven sleeve (`GLD/TLT/Cash`, `22/37` whipsaws) cuts `<= 20D` whipsaw defects by **`~70%`** vs. naive `VIX > 20` (`74/93`).

---

## 9-Model Inventory, Simple Baselines & Known Limits

| Model | File (`src/models/`) | Question Answered | Simple Baseline | Empirical Proof / Key Output | Key Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **M01** | `model01_mahalanobis_turbulence.py` | Are cross-market correlations breaking today? | Rolling univariate vol | Expanding Ledoit-Wolf Mahalanobis percentile | Backward-looking EOD covariance |
| **M02** | `model02_garch_cross_vol.py` | Is volatility accelerating across 18 assets? | 20D historical std | Student-t GARCH(1,1) vs. empirical baseline vol + 80/20 OOS QLIKE & 95% VaR | Assumes stationary GARCH parameters |
| **M03** | `model03_hmm_global_regimes.py` | Are equities in a Calm or Risk-Off regime? | Static VIX threshold | Strictly causal (filtered) Hamilton 2-state HMM | Lagged transitions on sudden crashes |
| **M04** | `model04_isolation_forest_shocks.py` | Are multi-asset moves structurally anomalous? | Linear Z-score | Walk-forward non-linear cross-asset anomaly score | Unsupervised (flags sharp rallies too) |
| **M05** | `model05_pca_global_factors.py` | Which past market eras resemble today? | Correlation table | PCA risk factors + K-Means historical analogs | Historical analogs do not repeat identically |
| **M06** | `model06_xgboost_turmoil_clf.py` | Which cross-asset drivers explain 5D/20D stress? | VIX-Only & 20D Vol | Timestamp-purged Monotonic XGB + exact TreeSHAP (`0.00e+00` err); marginal lift over VIX (`~0.78` vs `0.77`), valued for driver attribution | EOD attribution overlay; cannot foresee unpriced overnight shocks |
| **M07** | `model07_ridge_india_transmission.py` | How do prior-day global moves hit Nifty 50? | Zero / S&P-only / AR(1) | Strict `T-1` Ridge/Lasso + Campbell–Thompson OOS R² (`~24.7%` Open Gap vs `~-0.5%` Intraday) | Public EOD lower bound; excludes paid pre-open GIFT Nifty & intraday USD/INR |
| **M08** | `model08_tactical_backtester.py` | Does regime filtering cut drawdowns & slippage? | Buy & Hold, 60/40, Naive VIX>20 | 6-strategy backtest (10 bps slippage, `rf = 0%`, All-N Sortino, `<= 20D` whipsaws) | Dev-era rule thresholds; stylized uniform slippage |
| **M09** | `model09_portfolio_companion.py` | How much does Companion B shrink tail risk? | 100% Solo Asset A | Clone-blocked Ledoit-Wolf + 1,000-path **Zero-Drift** Block Bootstrap + 4-crisis replay | Zero-drift (`0%` mean) risk envelope only — **not** a future return forecast |

*(Supported by 7 standalone analytical modules in `src/analytics/`: `A01` Market Pulse & Custom EOD Race, `A02` 6 Macro Stress Gauges & Crash Beta Safe Havens, `A03` Calm vs. Crisis Contagion, `A04` Strict `T-1..T-3` Granger Spillover, `A05` 5-Crisis Stress Replay, `A06` Shewhart ±3σ SPC & COPQ, and `A07` Systemic Bellwethers & Live RSS News.)*

---

## Two-Tier Free Cloud Architecture (`$0/mo` Guardrails)

```text
                       [ Public EOD Market Feeds: 35 Global Assets ]
                                           |
              +----------------------------+----------------------------+
              |                                                         |
              v                                                         v
   [ TIER 1: DAILY CI/CD & BI ]                          [ TIER 2: INTERACTIVE WEB & API ]
   GitHub Actions (Mon-Fri 22:30 UTC)                    Cloud Build -> Google Cloud Run
     1. fetch_global_markets.py (EOD Settlement Guard)     1. Non-root Python 3.11 Dockerfile
     2. build_quant_lakehouse.py (DuckDB + NYSE Cal)       2. Fresh DuckDB Lakehouse
     3. export_bi_marts.py (6 Explicit-Schema Marts)       3. FastAPI + Pre-Warmed Tab 1 & Cache
     4. verify_all_outputs.py (10/10 Cloud, 9/9 PY)        4. Scale-to-Zero (Min=0 | Max=3)
     5. test_api_smoke.py (24/24 Endpoints, <250ms)                     |
     6. Optional Cloud Run Daily Sync (when configured)                 v
              |                                          HTTPS Custom Domain (.cloud.run)
              v                                            - Dark-Theme 4-Tab Console + Glossary
     Google BigQuery Sandbox (128 Verified Fields)         - Read-Only OpenAPI Swagger (/docs)
              |
              v
     Looker Studio (4-Page Executive BI Deck)
```

---

## Local Quickstart

```bash
# 1. Create & activate Python 3.11+ virtual environment
python -m venv venv
venv\Scripts\activate            # Windows PowerShell (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

# 2. Fetch settled public EOD data & build the DuckDB lakehouse
python src/pipeline/fetch_global_markets.py
python src/pipeline/build_quant_lakehouse.py

# 3. Export 6 Gold BI Marts & run all 9/9 local verification gates (9/9 Poka-Yoke controls)
python src/pipeline/export_bi_marts.py
python src/pipeline/verify_all_outputs.py --from-csv

# 4. Run 24/24 FastAPI smoke tests or launch the local Dark-Theme Web App
python -m src.api.test_api_smoke
uvicorn src.api.main:app --reload --port 8080
```

---

## Known Limitations, Operational Guardrails & Role of AI

* **Warm vs. Cold-Start Latency:** Google Cloud Run scales to zero (`Min=0`, `Max=3`) to stay strictly at `$0/month`. After idle periods, the first cold-start request takes **~10–30 seconds** while the container boots and hydrates the brief; subsequent warm API requests serve under the **`< 250 ms` CTQ** target.
* **Data Freshness & Dual-Tier Sync:** Tier 1 (BigQuery/Looker Studio) refreshes via scheduled GitHub Actions (`daily_refresh.yml`), while Tier 2 (Cloud Run's embedded DuckDB) rebuilds on `main` pushes or when the optional workflow Cloud Run sync variable is configured. Both surfaces display explicit **`EOD As-Of` dates**, and `/api/health` exposes `last_refreshed_utc` plus `is_stale: true` if data exceeds 4 calendar days.
* **Finance & Statistical Boundaries:** Cash equity indices (`^GSPC`, `^FTSE`, `^NSEI`, `^N225`) are **Price Return**, while Germany's `^GDAXI` natively includes dividends (**Total Return**) — disclosed via `ReturnBasis`. Multi-currency Sharpe/All-N Sortino use `rf = 0.0%` (which modestly flatters low-vol Sharpe ratios by ~0.15–0.25 vs. USD cash rates). Shewhart `±3σ` SPC limits are descriptive in-sample baselines on fat-tailed returns. US 23×5 extended-hours figures (`n = 11` post-Dec 6 sessions) are rounded to 1 decimal and flagged as a low-power pilot. Tactical thresholds in `M08`/`A06` reflect dev-era calibration.
* **Engineering Workflow & Role of AI:** Architecture, problem framing, DMAIC governance, market-domain selection, deployment operations, and QA sign-off were driven by the author; AI tools (Gemini, Claude, ChatGPT, DeepSeek) were used transparently as coding accelerators and AI-assisted reviewers alongside independent human peer review (`CAPA-01` through `CAPA-22` in `docs_consulting/05_DMAIC_Control_and_Damage_Control.md`).
