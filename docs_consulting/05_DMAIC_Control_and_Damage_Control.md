# Phase 5 (Control): Six Sigma Control Plan, Live MLOps Automation & Damage Control Playbook
**Project:** Global Top-5 Markets Quant & Turmoil Watchdog (`US · UK/EU · Japan · China/HK · India`)  
**Framework:** Lean Six Sigma DMAIC — Control Phase (`05_DMAIC_Control_and_Damage_Control.md`)  
**Compliance Guardrail:** Educational Quantitative Analytics Only — Not Personalized SEBI/SEC Investment Advice.

---

## 1. Executive Control Objective
Prevent post-launch regression across **data freshness, statistical calibration, API latency, and cloud cost** through automated Poka-Yoke (mistake-proofing) quality gates, Shewhart SPC monitoring, and zero-cost cloud guardrails.

---

## 2. Production CTQ Control Matrix

| Control Metric (CTQ) | Target / Spec Limit | Measurement Mechanism | Monitoring Frequency | Escalation / Automated Action |
| :--- | :--- | :--- | :--- | :--- |
| **Lakehouse Freshness** | Latest global EOD close ($\le 1$ trading day lag) | `audit_ground_truth.py` (Audit 1) | Every weekday `22:30 UTC` | GitHub Actions email alert; retains last good BigQuery tables |
| **Schema & Key Integrity** | `0` duplicates, `0` negative/NaN closes, `35/35` assets | `audit_ground_truth.py` (Audit 1) | Every weekday `22:30 UTC` | Non-zero exit blocks BigQuery `WRITE_TRUNCATE` |
| **T-1 Zero-Leakage Guarantee** | Max shift diff `< 1e-12`; `0` non-zero holiday returns | `audit_ground_truth.py` (Audit 4) | Every weekday `22:30 UTC` | Hard CI fail; prevents leaky features entering Models M06–M08 |
| **Warm API Response Latency** | `< 250 ms` (Actual verified: `0.02–2.62 ms`) | `src/api/test_api_smoke.py` | Pre-deploy CI + `/api/meta/lakehouse-health` | Verify `OMP_NUM_THREADS=1` & TTL cache hit rate (`> 60%`) |
| **Whipsaw Defect Rate (DPMO)** | `< 500 DPMO` (`>= 4.8σ`) & Slippage COPQ `< 40 bps/yr` | Module A06 & Model 8 (`10 bps` slippage) | Daily refresh | Enforce 10-day minimum regime hold + 100D SMA trend gate |
| **Model 6 Calibration Drift** | Purged OOS ROC-AUC `> VIX-Only` & Brier `< 0.18` | Model 6 walk-forward benchmark (`bi_mart_05`) | Weekly review | Trigger stationary feature & monotonic constraint re-audit |
| **Monthly Cloud Spend** | Strictly `$0.00 / month` | BigQuery Sandbox + Cloud Run (`min-instances=0`) | Continuous | Hard `max-instances=2` cap + Sandbox no-card billing lock |

---

## 3. Automated MLOps Refresh Architecture (Zero-Touch)
1. **Trigger:** GitHub Actions Cron (`30 22 * * 1-5` UTC) or 1-click manual `workflow_dispatch`.
2. **Ingest & Transform:** `fetch_global_markets.py` $\rightarrow$ `build_quant_lakehouse.py` rebuilds all Silver and Gold causal DuckDB views from 2015 to current EOD.
3. **Six Sigma Quality Gate:** `audit_ground_truth.py` must return **`6/6 PASS`** (`exit 0`). Any upstream Yahoo Finance ticker outage or mathematical drift aborts Step 8 cleanly.
4. **Atomic BI Publish:** `export_bi_marts.py --upload-bq` atomically overwrites all 6 Gold BI Mart tables (`bi_mart_01`–`bi_mart_06`) in BigQuery Sandbox (`WRITE_TRUNCATE`), automatically resetting Sandbox's 60-day table expiration clock and feeding live data into the 4-Page Looker Studio Executive BI Deck.

---

## 4. Dedicated "Damage Control" Playbook (Risk & Failure Recovery)

| Failure Scenario | Early Warning Signal | Immediate Damage Control Action | Long-Term Root-Cause Fix |
| :--- | :--- | :--- | :--- |
| **1. Yahoo Finance API Throttle / Outage** | Step 4 fails or missing ticker in Audit 1 (`< 35/35`) | Quality Gate aborts BigQuery overwrite; Looker Studio continues displaying last verified EOD cleanly | Re-run via manual `workflow_dispatch` 30 min later; retry backoff already built into ingestion |
| **2. Covariate / Regime Shift (e.g., Interest Rate Reset)** | Model 6 TreeSHAP signs invert or Brier rises `> 0.20` | Rely on 7-Pillar Composite consensus (prevents single-model failure) | Keep stationary velocity/Z-score features + monotonic constraints (established in DMAIC v2 rescue) |
| **3. APAC vs. US Exchange Calendar Lag** | US/UK close shows `T`, Tokyo/Mumbai EOD shows `T-1` | Causal `gold_causal_east_features` strictly holds last settled close without forward leakage | Naturally resolves on next trading settlement; no artificial price interpolation allowed |
| **4. Looker Studio Stale Cache** | BigQuery updated, but BI deck shows yesterday's date | Click `⋮ -> Refresh data` in Looker Studio or set Data Freshness to `12 hours` per data source | BigQuery `WRITE_TRUNCATE` + 12-hour Looker freshness window keeps public deck synchronized |
| **5. Cloud Run Cold-Start Timeout / High Memory** | First visit takes `> 15s` or container OOM | Background daemon pre-warm in `src/api/main.py` keeps `/` health probe `< 100 ms`; `OMP_NUM_THREADS=1` prevents CPU spinlock | Allocate `2 GiB` memory / `1 vCPU` on Cloud Run Free Tier (`min-instances=0`, `max-instances=2`) |
| **6. Accidental Credential Exposure** | Secret scanner alert on commit | Immediately delete JSON key in GCP IAM $\rightarrow$ Service Accounts and generate a new key | Enforce `.gitignore` for `*.json` keys; load credentials strictly via GitHub Secrets |

---

## Independent SR 11-7 Red-Team Audit & CAPA Remediation Log (Pre-Deployment Sign-Off)

Before deploying to Google Cloud Run, the seven highest-risk quantitative, ML, backtesting, and BI-export modules (`build_quant_lakehouse.py`, `analytics05`, `analytics06`, `model06`, `model07`, `model08`, `export_bi_marts.py`) were bundled into a self-contained audit packet (`178.4 KB`) and subjected to an adversarial **Federal Reserve SR 11-7 Model Risk Challenge** across three independent AI auditors (**ChatGPT, DeepSeek, and Claude**).

Every finding was triaged in a formal **Model Risk Committee** pass into three buckets: **(A) Verified Code Defects Fixed**, **(B) Honest Methodological Disclosures**, and **(C) Auditor False Alarms Rebutted with Code Evidence**.

### A. CAPA Remediation Matrix (Verified Code Defects Closed & Regression-Locked)

| ID | Module | Red-Team Finding (Root Cause) | Corrective Action Implemented (Fix) | Preventive Control & Verification Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **CAPA-01** | `model08_tactical_backtester.py` | **Day-0 `.bfill()` Boundary Look-Ahead & Unanchored MaxDD:** `target_w_df.shift(1).bfill()` copied Day-0 closing weights back onto Day 0; `np.maximum.accumulate(net_curve)` omitted initial `$100` capital. | Initialized Day 0 strictly in **100% Cash** (`[0, 0, 0, 1]`), deployed capital on Day 1 from Day-0 close (paying initial 10 bps entry slippage), and prepended `$100.0` (`$1.0` in slices) to running peaks. | Standalone audit verified (`2016–2026`); Day-0 cash warmup excluded from annualized stats. |
| **CAPA-02** | `model08_tactical_backtester.py`<br>`analytics06_spc_turmoil_control.py` | **Sharpe & Sortino Mathematical Distortion:** Used geometric CAGR instead of arithmetic mean return, subtracted a static `4.25%` `rf` while paying `0.0%` on Cash, and computed Sortino downside deviation over negative days only (`net_r < 0`) instead of all $N$ days. | Standardized both modules to **Textbook Arithmetic Excess Sharpe** ($\frac{252\bar{r}}{\sigma\sqrt{252}}$) and **All-$N$ Downside-Deviation Sortino** ($\sqrt{\frac{1}{N}\sum\min(r_t,0)^2}\sqrt{252}$) with `rf = 0.0%` matching the `0.0%` Cash floor. | Flagship Arithmetic Sharpe = **`0.47`**, All-$N$ Sortino = **`0.65`**, MaxDD = **`-22.90%`** (vs. Buy & Hold `-32.40%`). |
| **CAPA-03** | `model08_tactical_backtester.py`<br>`analytics06_spc_turmoil_control.py` | **10-Day Whipsaw Tautology & Denominator Clarity:** A 10-day cooldown guaranteed an 11-day hold against a `<= 10D` whipsaw rule (forcing artificial `0.0` DPMO even on random noise); DPMO used trading days as denominator. | Widened whipsaw test window to **`<= 20` trading days (~1 month)** so the 10D cooldown is genuinely stress-tested; added **`Defensive_Cycles`**, **`Whipsaw_Cycle_Pct`**, and **`Avg_Whipsaw_RoundTrip_Pct`** alongside explicitly labeled per-million-days DPMO. | Non-tautological proof: Model 8 cuts `<= 20D` Whipsaw DPMO by **`-71.6%`** (`27,106.2 -> 7,692.3`; `58.3%` vs `80.4%` cycle rate). Locked in Gate 6. |
| **CAPA-04** | `model08_tactical_backtester.py` | **Path-Dependent `i % 21` Refresh & Turnover Convention:** Safe-haven trend refresh depended on dataset start date; turnover summed buys + sells (2x standard). | Switched defensive refresh to true **calendar-month boundaries** (`months[i] != months[i-1]`), reported conventional **one-way turnover** ($0.5\sum|\Delta w|$), added `>= 98%` ETF feed coverage guards, and replaced hardcoded `2026-12-09` with dynamic `None`. | Eliminated start-date sensitivity and silent missing-ETF zero-fills. |
| **CAPA-05** | `analytics06_spc_turmoil_control.py` | **Wrong Annualization Calendar (~257 Weekdays / 252) & Holiday-Padded Sync Mean:** US-listed ETF audit ran on the global Mon–Fri grid (including US holidays as `0.0` rows); `Mean_Global_Ret_Pct` averaged in holiday zeros; trace LCL rounding differed from scorecard. | Filtered all 7 US-listed ETFs strictly to active **NYSE/SPY trading sessions (`252d/yr`)**, masked non-trading holidays before averaging `Mean_Global_Ret_Pct`, and aligned trace breach detection to exact unrounded LCL/UCL. | Calendar correction adjusted COPQ cleanly by ~2%: **`85.0 -> 33.8 bps/yr`** (**`-60.2%` COPQ drag**), `20.5%` vs `72.8%` round-trip whipsaws, `0.41` Arithmetic Sharpe. |
| **CAPA-06** | `analytics05_crisis_stress_test.py` | **Holiday-Inflated Recovery Days & Silent `0.0` Defaults:** `Recovery_TradingDays` counted aligned Mon–Fri rows including local exchange holidays; hardcoded `"2026-12-09"` end date; returned `0.0` when `^GSPC` or `< 5` obs missing. | Counted strictly native **`IsTradingDay == True`** sessions for `Days_To_Trough` & `Recovery_TradingDays`, added **`Recovery_CalendarDays`** & **`Crises_Covered`**, resolved `"LATEST"` dynamically, and returned `NaN` on missing stats. | Verified 2020 COVID native recovery: Nifty 50 = **`157` trading d / `228` cal d**; S&P 500 = **`103` trading d / `148` cal d**; all 15 assets `5/5` crises covered. |
| **CAPA-07** | `model07_ridge_india_transmission.py` | **Live Friday→Monday BTC Weekend Bug & Silent `.get(..., 0.0)` Defaults:** Hardcoded `BTC_Weekend_Ret_T = 0.0` ("Weekday") even on Friday closes ahead of Monday Mumbai open; lacked Campbell–Thompson OOS $R^2$ and alpha grid-edge checks. | Resolved Friday closes against `silver_btc_weekend_shocks` (applying settled Fri→Sun return or flagging `"Pending Sun UTC Close"`), enforced strict missing-ticker failure, added **Campbell–Thompson OOS $R^2$**, widened alpha grids, and audited `^NSEI` open prints. | Opening Gap OOS $R^2$ = **`24.80%`** (**CT-OOS $R^2$ = `24.93%`**), `^NSEI` flat-open rate = **`0.03%`** (`99.97%` genuine 9:15 AM prints), Ridge/Lasso alpha grids interior = **`True/True`**. |
| **CAPA-08** | `build_quant_lakehouse.py` | **Hardcoded Audit Constants & Silent Trading-Day `0.0` Fills:** Hardcoded `BronzeDPMO = 9.4` and literal `"PASS (max_diff=0.0)"`; forward-filled missing BTC weekends; filled missing trading-day Opens/Day-0 returns with `0.0`; `bool(NaN) == True` risk. | Computed live **`BronzeDPMO`** directly from Bronze OHLCV, verified `8/8` `_Tm1` features with measured `max_diff`, preserved genuine `NaN` on trading days & missing Mondays (`BTC_Weekend_Available_T`), rejected weekend ffill, and asserted `0` internal mid-series gaps across `35/35` tickers. | Live rebuild verified: **`BronzeDPMO = 0.00`** (`0 / 424,672` cells), **`8/8` T-1 lag checks (`max_diff=0.00e+00`)**, **`623`** complete BTC weekends (`0` skipped). Locked in Gate 8. |
| **CAPA-09** | `model06_xgboost_turmoil_clf.py` | **Positional Purge Only, Discarded TreeSHAP `bias`, Erroneous `sqrt(252)` on Dispersion & Missing Ensemble Calibration:** Relied on row-index subtraction for purge; ignored TreeSHAP base value; multiplied cross-sectional std by `sqrt(252)`; lacked live-row freshness check. | Enforced explicit **timestamp purge assertions (`max(train Target_End_Date) < Test_Start_Date`)** per fold, verified exact **TreeSHAP additivity** (`sigmoid(bias + sum(SHAP)) == P_XGB`), removed `sqrt(252)` & holiday zeros from dispersion, added live-date freshness guard, audited **Hybrid Ensemble calibration**, and added **Trailing 20D Vol baseline**. | Both 5D & 20D passed: **`Date-Purge = True`**, **`TreeSHAP Err = 0.00e+00`**, Ensemble calibration **`Monotonic = True`**, beating both VIX-Only and Trailing 20D Vol (`0.7800` vs `0.7668` / `0.7073` on 5D; `0.7634` vs `0.7573` / `0.7045` on 20D). |
| **CAPA-10** | `export_bi_marts.py`<br>`verify_all_outputs.py` | **Silent Column Drops (`_safe_select`), Model Label Aliasing, Min/Max COPQ Guessing, Unlabeled Stacked Metrics & `autodetect=True`:** Mart 3 aliased `Ensemble_5D` as `XGB_5D`; Mart 6 picked COPQ via `.max()`/`.min()`; Mart 5 lacked metric units; BigQuery used `autodetect=True`. | Replaced `_safe_select()` with fail-fast **`_require_select()`** (immediately exposing & restoring **5 missing GARCH columns in Mart 2 + `Turmoil_Pct` & `HMM_Causal_Regime` in Mart 3**!), separated `XGB_5D` vs `Ensemble_5D`, matched Mart 6 COPQ strictly by strategy name, added Mart 5 `Metric_Name`/`Metric_Unit` (using `"Not_Applicable"` instead of CSV-null `"N/A"`), and enforced **explicit BigQuery `SchemaField` schemas**. | All fixes locked permanently as automated regression assertions in `verify_all_outputs.py`: **`8/8` local PASS** (`9/9` with live BigQuery row, schema & KPI parity). |

---

### B. Transparent SR 11-7 Methodological Disclosures (Research & Monitoring Prototype Boundaries)

To maintain complete intellectual honesty in technical reviews and interviews, this platform explicitly discloses the following design assumptions:

1. **Development-Era Validation vs. Untouched Future Holdout (`model06`, `model08`, `analytics06`):** `model06` v2's stationary 14-feature monotonic architecture was engineered after diagnosing v1 covariate-shift failure (`US10Y_Level`) on 2020–2026 OOS data, and `model08`/`analytics06` rule thresholds (SMA100 safe-haven trend gates, VIX `28/32`, 10-day cooldown) were formulated with awareness of the 2022 bond bear market. Accordingly, 2022–2026 sub-periods are labeled **`Recent High-Rate Regime (Dev-Era Backtest)`** rather than an untouched future holdout; true untouched out-of-sample tracking begins prospectively after Dec 2026.
2. **Overlapping Forward Horizons (`model06`):** Daily 5D and 20D forward turmoil labels overlap across consecutive trading days; effective independent OOS sample sizes are explicitly reported alongside daily counts (**$N_{\text{eff}} \approx 348$** for 5D and **$\approx 86$** for 20D). Global TreeSHAP feature importance reflects descriptive in-sample production fits.
3. **Stylized Execution Microstructure (`model08` & `analytics06`):** Backtests assume a uniform **`10 bps` one-way ETF slippage** (stress-tested up to **`50 bps`**), a conservative **`0.0%` Cash floor** (consistent with `rf = 0.0%` excess Sharpe/Sortino), close-to-close execution timing, and daily equal-weight rebalancing inside the `GLOBAL_TOP5` ETF sleeve. Live institutional execution would additionally face variable bid-ask spreads during volatility spikes, market impact, FX/tax frictions, and VIX 16:15 ET vs. 16:00 ET equity close timing.
4. **Strict T-1 Pre-Open Lower Bound (`model07`):** The Global-to-India transmission model uses strictly prior-day global closes (6+ hour causality margin before Mumbai's 9:15 AM IST bell) and intentionally excludes live pre-open GIFT Nifty, US overnight index futures, and early Tokyo trading—representing a clean causal lower bound rather than a live pre-market trading desk feed.
5. **Descriptive SPC & Varying Crisis Window Lengths (`analytics05` & `analytics06`):** Shewhart I-MR `±3σ` control limits are descriptive full-sample tail diagnostics on fat-tailed financial returns (`Cpk ≈ Cp` since daily equity means are near zero). Historical crisis stress-test windows span differing durations (from 2.3 months for Aug 2024 Yen Unwind to ~2 years for the 2025–2026 Macro Regime) and measure window-local drawdowns from each regime's in-window peak.
6. **Sequential BigQuery Refresh & External Spot Check:** BigQuery Sandbox tables refresh sequentially per table (`WRITE_TRUNCATE` with deterministic explicit schemas), followed immediately by **Gate 9** post-upload round-trip row, schema, and KPI parity verification.

---

### C. Auditor False Alarms Verified & Rebutted With Code Evidence

Consistent with SR 11-7 **Effective Challenge**, three automated auditor claims were audited directly against source code and formally closed as false alarms:

* **DeepSeek C11 (Missing Files Claim):** DeepSeek truncated the `178.4 KB` audit packet mid-way through `model06` due to its upload context limit; both ChatGPT and Claude audited all 7 complete modules verbatim.
* **DeepSeek C2 (`23x5` Era Audit Corrupted by `fillna(0.0)`):** Code inspection of `build_quant_lakehouse.py` confirmed `era_audit` queries `silver_market_daily WHERE Ticker = '^GSPC' AND OvernightReturn IS NOT NULL`, excluding missing opens natively.
* **DeepSeek C9 (Holiday-Zero Padding in `model06` Forward Target):** Code inspection confirmed `model06` filters strictly to active `SPY` NYSE sessions (`active_idx = piv_trd["SPY"][piv_trd["SPY"]].index`) prior to computing forward 5D/20D volatility and drawdown targets.