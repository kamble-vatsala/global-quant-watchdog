# Global Top-5 Markets Quant & Turmoil Watchdog

**An end-to-end, SR 11-7 audited quantitative risk, cross-market contagion, 9-model AI/ML, and Six Sigma SPC monitoring platform** covering **35 global market assets** across the **US, UK/Europe, Japan, China/HK, and India** (`2015–2026`).

---

## Live Production Deployments

| Layer | Live Endpoint | Purpose |
| :--- | :--- | :--- |
| **Interactive Dark-Theme Web App** | **[https://global-quant-watchdog-kamblevatsala.cloud.run/](https://global-quant-watchdog-kamblevatsala.cloud.run/)** | 4-Tab Plotly UI, live 7-pillar turmoil gauge, crisis replays & interactive portfolio stress tester (`M09`) |
| **FastAPI Swagger API Docs** | **[https://global-quant-watchdog-kamblevatsala.cloud.run/docs](https://global-quant-watchdog-kamblevatsala.cloud.run/docs)** | Interactive OpenAPI 3.1 explorer across all 24 production endpoints |
| **Live Health & CTQ Probe** | **[https://global-quant-watchdog-kamblevatsala.cloud.run/api/health](https://global-quant-watchdog-kamblevatsala.cloud.run/api/health)** | Verifies DuckDB readiness (`35` assets) & `< 250 ms` Six Sigma latency CTQ (`1.32 ms` live) |
| **Executive BI Deck (Looker Studio)** | **[Live 4-Page Looker Studio Dashboard](https://lookerstudio.google.com/reporting/be6b77a7-f4b3-4816-876f-c149a981f08e)** | Boardroom BI backed by 6 automated Gold BigQuery Sandbox marts refreshed via GitHub Actions |

> **Compliance Notice:** *100% public End-of-Day (EOD) market data. Educational quantitative analytics and model risk engineering prototype ONLY — not personalized SEBI/SEC investment advice.*

---

## Executive Highlights (Verified in Live CI/CD Run #5 — As Of Dec 2026)

* **Full SR 11-7 Model Risk Sign-Off (`10/10` CAPAs Closed):** Subjected all 7 high-risk pipeline, ML, backtesting, and BI modules to **3 rounds of independent adversarial red-teaming**, closing 10/10 verified CAPAs and 5 Round-2 control-design findings (`[GO FOR DEPLOYMENT]`).
* **Automated 10/10 CI/CD & Poka-Yoke Regression Gate:** Every GitHub Actions run executes `verify_all_outputs.py` covering cross-mart sync, independent NYSE session completeness (`SPY = 3,009/3,009`, `missing = 0`), mutually exclusive cell-level **`BronzeDPMO = 0.00`**, **`4/4` Poka-Yoke negative-injection tests** (stale-date rejection, 5% ETF outage rejection, OHLC cell-cap enforcement, closed-form All-N Sortino parity), and **exact ordered `125`-field BigQuery schema verification**.
* **India Global Transmission & Market Efficiency Proof (`M07`):** Strictly causal `T-1` Ridge/Lasso models (with Friday-to-Monday 24/7 Bitcoin weekend settlement) explain **`24.72%` OOS R²** of Nifty 50's **9:15 AM IST Opening Gap**, dropping to **`6.89%`** on Full-Day returns and **`-0.50%`** on Intraday trading—empirically confirming rapid global shock pricing at the Mumbai open.
* **Six Sigma Whipsaw & Slippage COPQ Reduction (`A06` & `M08`):**
  * **6-Strategy Tactical Backtester (`M08`):** Flagship Adaptive Safe-Haven allocation (`GLD/TLT/Cash`, Day-0 Cash init, 10 bps one-way slippage, `rf = 0%` Arithmetic Sharpe & All-N Sortino) cuts non-tautological `<= 20D` Whipsaw DPMO by **`70.3%`** vs. Naive `VIX > 20` (`$169.55` vs. `$95.13` ending wealth on `$100`).
  * **Six Sigma SPC & COPQ Audit (`A06`):** Upgrading from Standard 200D SMA Trend to the Six Sigma Regime Filter (`50/200 + VIX < 28 + 10D Hold`) across 7 US-listed global ETFs on an independent NYSE 252-day calendar reduces annual slippage CAGR drag (**COPQ**) by **`59.9%`** (`84.8 -> 34.0 bps/yr`, All-N Sortino = **`0.55`**).
* **Explainable Forward Turmoil ML (`M06`):** Timestamp-purged (`Target_End_Date < Test_Start_Date`) Monotonic XGBoost + L2 Logistic Hybrid Ensemble beats both VIX-Only and Trailing 20D Vol baselines on PR-AUC and Brier Score across 5D and 20D horizons, with verified **`0.00e+00` TreeSHAP additivity error**.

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
     2. build_quant_lakehouse.py (DuckDB + NYSE Cal)       2. Fresh SR 11-7 DuckDB Lakehouse
     3. export_bi_marts.py (6 Explicit-Schema Marts)       3. FastAPI + Background 9-Model Warmup
     4. verify_all_outputs.py (10/10 Gates + Neg-Inj)      4. Google Cloud Run (Scale-to-Zero)
              |                                               Min=0 | Max=3 | Request-Based
              v                                                         |
     Google BigQuery Sandbox (125 Verified Fields)                      v
              |                                          HTTPS Custom Domain (.cloud.run)
              v                                            - Dark-Theme 4-Tab Plotly App (/)
     Looker Studio (4-Page Executive BI Deck)              - OpenAPI Swagger Docs (/docs)
```

---

## Modular Repository Structure (`One Model = One File`)

```text
global-quant-watchdog/
├── docs_consulting/              # 5-Phase Six Sigma DMAIC Consulting Pack
│   ├── 01_Project_Charter_and_Define.md
│   ├── 02_DMAIC_Measure_and_Data_Audit.md
│   ├── 03_DMAIC_Analyze_and_Modeling.md
│   ├── 04_DMAIC_Improve_and_Backtest.md
│   └── 05_DMAIC_Control_and_Damage_Control.md   # Full SR 11-7 CAPA Log (Rounds 1-3)
├── src/
│   ├── pipeline/                 # Lakehouse, BI Exporter & 10/10 Verification Gate
│   │   ├── fetch_global_markets.py
│   │   ├── build_quant_lakehouse.py             # Independent NYSE Calendar & 8/8 T-1 Lag Checks
│   │   ├── audit_ground_truth.py
│   │   ├── export_bi_marts.py                   # Fail-Fast _require_select & Explicit BQ Schemas
│   │   └── verify_all_outputs.py                # 10/10 Automated + Poka-Yoke Neg-Injection Suite
│   ├── analytics/                # Phase A: 7 Standalone Quantitative Analytics Modules (A01-A07)
│   ├── models/                   # Phase B: 9 Standalone AI/ML & Econometric Models (M01-M09)
│   └── api/                      # Phase C: Modular FastAPI Routers, TTL Cache & Smoke Suite
├── frontend/                     # Modular Dark-Theme UI Shell + 4 Separate Tab Modules
├── .github/workflows/            # Automated Daily CI/CD Refresh & 10/10 Gate
├── Dockerfile                    # Hardened Non-Root Production Container (libgomp1 + OMP=1)
├── .dockerignore
└── requirements.txt
```

---

## Model & Analytics Inventory

* **Phase A — 7 Analytics Modules (`src/analytics/`):** `A01` Global Market Scorecard & US 23x5 Microstructure · `A02` 6-Pillar Macro Drivers & 24/7 BTC Weekend Radar · `A03` Calm vs. Crisis Correlation Contagion · `A04` Granger Lead-Lag Spillover · `A05` 5-Crisis Historical Stress Replay (Native Trading & Calendar Recovery) · `A06` Six Sigma Shewhart I-MR (±3σ) SPC & Slippage COPQ · `A07` 6 Global Bellwethers & Live News Sentiment.
* **Phase B — 9 Quantitative & ML Models (`src/models/`):** `M01` Mahalanobis Multi-Asset Turbulence · `M02` Student-t GARCH(1,1) Stress Scanner (18 Assets) · `M03` Causal Hamilton Markov-Switching HMM · `M04` Isolation Forest Structural Shock Detector · `M05` PCA + K-Means Historical Regime Analogs · `M06` Timestamp-Purged Monotonic XGBoost + Exact TreeSHAP (5D & 20D) · `M07` India `T-1` Ridge/Lasso Transmission (Campbell–Thompson OOS R²) · `M08` 6-Strategy Tactical Safe-Haven Backtester · `M09` Interactive Portfolio Stress Companion.

---

## Local Quickstart

```bash
# 1. Create & activate Python 3.11 virtual environment
python -m venv venv
venv\Scripts\activate            # Windows PowerShell (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

# 2. Fetch Bronze EOD data & build the SR 11-7 verified DuckDB lakehouse
python src/pipeline/fetch_global_markets.py
python src/pipeline/build_quant_lakehouse.py

# 3. Export 6 Gold BI Marts & run local 9/9 SR 11-7 + Poka-Yoke verification gate
python src/pipeline/export_bi_marts.py
python src/pipeline/verify_all_outputs.py --from-csv

# 4. Run 24/24 FastAPI smoke tests or launch the local Dark-Theme Web App
python -m src.api.test_api_smoke
uvicorn src.api.main:app --reload --port 8080
```

---

## Transparent Methodological Boundaries (SR 11-7 Disclosure)

As documented in `docs_consulting/05_DMAIC_Control_and_Damage_Control.md`, this platform is designed as a **research and risk-monitoring prototype**: tactical rule thresholds (SMA100 safe-haven gates, VIX `28/32`, 10D cooldown) reflect development-era calibration (`2022–2026` sub-periods are explicitly labeled as dev-era backtests); backtests assume uniform `10 bps` one-way ETF slippage (stress-tested to `50 bps`) and a `0.0%` Cash floor consistent with `rf = 0.0%` excess Sharpe/Sortino; and Model 7 represents a strict `T-1` pre-open causal lower bound excluding live GIFT Nifty or overnight futures.