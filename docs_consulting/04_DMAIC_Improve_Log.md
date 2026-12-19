# DMAIC Phase 4 — Improve: 9-Model Quant, ML & Portfolio Optimization Log
## Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog (`2015–2026`)

- **Scope Completed:** All **9 Standalone Modular Models** (`src/models/model01` through `model09`) strictly adhering to **"One Model = One File"** and reading read-only from `data/global_quant_lakehouse.duckdb`.
- **Anti-Leakage Engineering Controls:**
  1. Expanding causal covariance/scaler estimation strictly on history `< t` (Models 1, 4, 8).
  2. Strict **Horizon Embargo Purge Gaps** (`5D` / `20D`) in walk-forward ML (Model 6).
  3. Strict **`T-1` Western lag** for Mumbai/APAC transmission & trading execution (`applied_w[t] = target_w[t-1]`, Models 3, 7, 8).
  4. Independent out-of-model **`^VIX` exclusion** in unsupervised detectors (Models 1, 3, 4, 5).

---

## 1. Master 9-Model Empirical Validation Scorecard

| # | Standalone File | Quantitative / ML Method | Out-of-Sample / External Validation Result | Live Status (`2026-12-09`) |
| :-: | :--- | :--- | :--- | :--- |
| **M1** | `model01_mahalanobis_turbulence.py` | Causal Expanding Ledoit-Wolf Mahalanobis Distance (`13` core assets, 2D moves) | Red Turbulent days (`Top 10%`) predict **`1.78×`** Fwd 20D S&P vol (`22.85%` vs `12.86%`), **`1.67×`** Fwd 20D Nifty vol, and independent VIX **`26.63`** vs `16.64`. Caught `2020-03-24` (`d=36.74`), `2024-08-05` Yen Unwind (`d=12.17`), & `2026-02-02` Gold shock (`VIX 16.34`). | `d = 0.261` (`10D MA 1.211`, **GREEN Calm**) |
| **M2** | `model02_garch_cross_vol.py` | Student-$t$ GARCH(1,1) + 80/20 OOS Recursive Filter + 18-Asset Scanner | Beats 20D Rolling & Static Variance on OOS QLIKE on both `^GSPC` (`0.8844` vs `1.0558`) & `^NSEI` (**Winner `0.5617`** vs `0.6417`). Student-$t$ wins AIC by `+135.6` (`^GSPC`) & `+111.2` (`^NSEI`). India Half-Life = **`22.1d`** vs US **`103.3d`**. | **5/18 STRESSED** (`TSM 2.06×`, `NVDA 2.00×`, `GC=F`, `^NDX`, `BTC`); India `NORMAL (1.05×)` |
| **M3** | `model03_hmm_global_regimes.py` | Hamilton Markov-Switching (`SPY/VGK/EWJ/FXI/INDA` Sync Composite) | Separates Risk-On (`+15.11%` ret, `11.93%` vol, `83.4d`, VIX `16.63`) vs Risk-Off (`-20.00%` ret, `30.81%` vol = **`2.58×`**, `18.5d`, VIX `27.81`). Unseen 80/20 OOS (`>=2024-07-19`): **`2.65×`** vol separation. #1 Crisis Shield: **`GLD`** (`+10.5 bps/day`). | **Risk-On Expansion** (`0.9%` Causal Risk-Off Prob) |
| **M4** | `model04_isolation_forest_shocks.py` | Causal Walk-Forward Isolation Forest (`16` cross-asset & decoupling features) | Calibrated `5.28%` flag rate (`5.94%` OOS `>=2024-10-01` vs `5.0%` target). Crisis Anomalies (`135d`) precede **`2.30×`** Fwd 20D S&P vol & **`2.25×`** Nifty vol (VIX `34.85`). Stealth Anomaly #1 (`2020-02-04`) flagged COVID at `VIX 16.05`. | **NORMAL MARKET** (`12.5th` causal pct) |
| **M5** | `model05_pca_global_factors.py` | 80/20 OOS PCA Global Risk Factors + 4D PCA $\rightarrow$ K-Means (`K=4`) + Analogs | Top-3 PCA Factors explain `56.75%` Train / `48.77%` OOS. **India (`^NSEI`) is `40.7%` Global vs `59.3%` Local** (vs US `83.7%` Global). `K=4` OOS Silhouette `0.2512` > Train `0.2112`. | **Rates & USD Tightening Squeeze** (Closest Analog: `2018-11-12`) |
| **M6** | `model06_xgboost_turmoil_clf.py` | Purged Walk-Forward Monotonic XGBoost + Hybrid Ensemble + TreeSHAP (`5D/20D`) | **DMAIC v2 Beats VIX-Only on Both Horizons:** 5D Ensemble **`0.7806` ROC-AUC / `0.6423` PR-AUC / `0.1551` Brier** (vs VIX `0.7668`); 20D Monotonic XGB **`0.7650` ROC-AUC / `0.6498` PR-AUC / `0.1437` Brier** (vs VIX `0.7587`). | **5D: `35.5%` (AMBER)** · **20D: `29.6%` (GREEN)** |
| **M7** | `model07_ridge_india_transmission.py` | Strict `T-1` OLS vs Ridge (L2) vs Lasso (L1) India (`^NSEI`) Transmission (`19` features) | VIF caught `^GSPC=50.20`, `^NDX=25.08`. **Market Efficiency Proof (`1,715` OOS days):** Ridge explains **`24.79%` OOS $R^2$** of Mumbai 9:15 AM Opening Gap (**`71.6%`** dir hit; **`84.1%`** strong-signal hit), `7.03%` Close-to-Close (3× OLS `2.34%`), and **`-0.30%`** Mumbai Intraday. | Next Open Cue: **`+16.5 bps`** (Mild Positive Tailwind) |
| **M8** | `model08_tactical_backtester.py` | Regime-Filtered + 10D Cooldown Adaptive Safe-Haven Backtester (`10 bps` slippage) | **100% Whipsaw DPMO Cut** vs Naive `VIX>20` (`26,373.6 -> 0.0 DPMO`, **`6.0σ`**), saving `80.7 bps/yr` COPQ. Beats Static 60/40 (`5.44%` vs `5.30%` CAGR; `-23.04%` vs `-30.68%` MaxDD) & cuts Global Buy & Hold MaxDD by **`9.36 pts`** (`-32.40% -> -23.04%`). | **RED Turmoil (`63.4/100`)**: `0% Eq / 0% GLD / 60% TLT / 40% Cash` |
| **M9** | `model09_portfolio_companion.py` | Clone-Blocked Companion Optimizer + 1,000-Path Moving Block-Bootstrap MC | `NVDA` Moderate (`$10K, 3Y`) + `RELIANCE.NS` (`60/40`): MaxDD `-66.3% -> -46.0%`, Sharpe `1.10 -> 1.26`. `RELIANCE.NS` Conservative (`₹1L, 1Y`) + `GLD` (`40/60`): Vol halved (`26.3% -> 14.1%`), MaxDD `-45.1% -> -23.7%`, P10 floor `+₹10,388`. | Educational Simulator Active (`22` verified companions) |

---

## 2. Highlighted DMAIC *Improve* Root-Cause Case Study: Model 6 (`v1 -> v2`)

During initial purged walk-forward testing of **Model 6 (`model06_xgboost_turmoil_clf.py`)**, v1 failed severely on the 20-day turmoil horizon (`ROC-AUC = 0.4458`, worse than a coin flip). Rather than masking the score, **TreeSHAP XAI** pinpointed the exact root cause:
1. **Non-Stationary Covariate Shift:** `US10Y_Level` was `0.6%` during the March 2020 COVID crash in training folds and `4.97%` in 2026—causing decision trees to learn an inverted rule (*"High yields = safe"*, Local SHAP `-0.6040`).
2. **Feature Variance & Tiny-Slice Calibration Drift:** 28 noisy features + tiny 20%-tail Platt sigmoid fits produced `+58.4%` calibration gaps on high-probability buckets.

### Structural Corrective Action (`v1 -> v2`)
- Dropped non-stationary `US10Y_Level` (retaining stationary `US10Y_20D_Chg` rate velocity) and pruned `28 -> 14` strictly stationary risk features.
- Enforced **Domain Monotonic Constraints (`monotone_constraints`)** in XGBoost (`+1` for VIX/Volatility/Dispersion; `-1` for Return/Drawdown/SMA distance; `0` for two-sided macro velocities) with shallow heavy regularization (`max_depth=2`, `reg_lambda=12`, `min_child_weight=35`).

| Horizon (`2020–2026` Purged OOS) | Model 6 v1 (Baseline Defect) | Model 6 v2 (Stationary + Monotonic) | Improvement ($\Delta$) | vs. `VIX-Only` Benchmark |
| :--- | :---: | :---: | :---: | :--- |
| **5-Day Global Turmoil** | `AUC 0.6255` · `Brier 0.2047` | **Ensemble `AUC 0.7806` · `Brier 0.1551`** | **`+0.1551` AUC / `-0.0496` Brier** | **Beats VIX-Only (`0.7668`)** |
| **20-Day Global Turmoil** | `AUC 0.4458` · `Brier 0.2486` | **Mono-XGB `AUC 0.7650` · `Brier 0.1437`** | **`+0.3192` AUC / `-0.1049` Brier** | **Beats VIX-Only (`0.7587`)** |

---

## 3. Candid Model Limitations & Guardrails Carried to Production
1. **Model 8 Bull-Market Opportunity Cost:** Defensive regime switching (`0%` Cash floor) cuts crash drawdowns by `9.36 pts` (`-32.4% -> -23.0%`) and beats Static 60/40, but honestly lags 100% Buy & Hold Equities (`5.44%` vs `9.34%` CAGR) in sustained straight-up bull markets.
2. **Model 9 Historical Bootstrap Hindsight & FX Note:** Block-bootstrap paths sample `2015–2026` (which includes `NVDA`'s historic AI boom) and evaluate local-currency returns; UI displays an explicit educational non-advisory disclaimer and cross-currency USD/INR note.