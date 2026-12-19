# DMAIC Phase 2 — Measure Baseline: Data Quality, Anti-Leakage & Latency Audit
## Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog

- **Bronze Ingestion Artifact:** `data/raw/raw_market_ohlcv.parquet` + `dim_assets.parquet` (**4.13 MB**)
- **Silver/Gold Lakehouse Artifact:** `data/global_quant_lakehouse.duckdb` (**27.26 MB**; built in **9.49 sec**)
- **Universe Coverage:** **35 / 35 tickers (100.0%)** across 5 Global Equity Markets, 6 Macro Stress Gauges, 5 Sector ETFs, 3 Hedge ETFs, and 6 Systemic Bellwethers (incl. `RELIANCE.NS`)
- **Historical Span:** `2015-01-01` -> `2026-12-09` (**3,115 Master Weekdays**)

---

## 1. Lakehouse Table Inventory

| Table Name | Role | Row Count / Scope |
| :--- | :--- | :---: |
| `dim_assets` | Master 35-ticker Hybrid Universe metadata (`TimezoneGroup`, `CloseUTC_Hour`, `IncludeInCoreMacro`) | 35 |
| `silver_market_daily` | Native exchange trading days with Returns, Overnight vs. Core Intraday split, Vol, SMAs, Drawdowns, `Is_US_23x5_Era` | 106,100 |
| `silver_btc_weekend_shocks` | 24/7 Sat+Sun Bitcoin moves extracted before weekday join (`78` shocks `>= 5%`) | 623 weekends |
| `silver_aligned_weekday_panel` | Unified Mon–Fri calendar (`IsTradingDay` flagged, holidays `DailyReturn_Aligned = 0.0`, zero backfill) | 109,025 |
| `gold_causal_east_features` | Strict **T-1 lagged Western/Macro matrix** for Asia/India (`^NSEI`, `^N225`, `RELIANCE.NS`) predictions | 3,115 |
| `gold_causal_west_features` | Strict **East(T) + West(T-1)** causal matrix for US (`^GSPC`, `^NDX`, `SPY`) predictions | 3,115 |
| `lakehouse_audit_summary` | Six Sigma quality & latency telemetry powering FastAPI health banner | 1 |

---

## 2. Six Sigma Data Quality, Anti-Leakage & Latency Baseline

| CTQ / Audit Gate | Measured Baseline | Target Spec | Status |
| :--- | :---: | :---: | :---: |
| **Ticker Ingestion Completeness** | `35 / 35` (`100.0%`) | `>= 90.0%` | **PASS** |
| **Bronze Ingestion Defect Rate (DPMO)** | `1` bad-close defect (`000001.SS`) / `106,101` rows = **`9.4 DPMO`** | `< 500 DPMO` | **PASS (~5.75σ)** |
| **Anti-Leakage Assertion 1: Strict T-1 Lag** | `max_diff = 0.0` (`^GSPC` lag verified to `1e-12`) | `0.0` | **PASS** |
| **Anti-Leakage Assertion 2: Holiday Zero-Return** | `max_ret = 0.0` across all `IsTradingDay = False` rows | `0.0` | **PASS** |
| **Warm Silver-Layer SQL Latency** | **`81.85 ms`** | `< 250 ms` | **PASS (3.1× headroom)** |

---

## 3. Live Macro Baseline & Wall Street 23×5 Microstructure Snapshot (`2026-12-09`)

* **6 Macro Stress Gauges:** `^VIX = 21.53` (`-1.37%`), `^TNX = 4.97%` (`-4 bps`), `DXY = 104.71` (`-0.03%`), `Gold = $3,807.40` (`+0.27%`), `Brent Crude = $87.73` (`-3.33%`), `Bitcoin = $50,725.96` (`+7.25%`).
* **Wall Street Dec 6, 2026 23×5 Regime Baseline (`^GSPC`):**
  * Pre-Dec 6, 2026 Legacy (`2,998` sessions): Mean `|OvernightReturn| = 0.313%` vs. Mean `|CoreIntradayReturn| = 0.597%`.
  * Post-Dec 6, 2026 23×5 Era (`3` sessions): Mean `|OvernightReturn| = 0.314%` vs. Mean `|CoreIntradayReturn| = 0.278%` *(ongoing Control Plan monitoring window).*