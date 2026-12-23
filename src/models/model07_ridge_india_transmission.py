"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase B — Model 7 of 9 (One Model = One File) [SR 11-7 Remediated]:
Strict T-1 Overnight Global-to-India (Nifty 50 ^NSEI) Transmission Regressor
(Multicollinearity VIF Audit + Walk-Forward OLS vs. Ridge vs. Lasso + Opening Gap vs. Intraday Efficiency)

Reads strictly from data/global_quant_lakehouse.duckdb (read-only):
  - Input Matrix: 19 strictly stationary, strict T-1 global overnight features from `gold_causal_east_features`
    (zero same-day timezone leakage; strict pre-open lower bound omitting GIFT Nifty / live US futures).
  - SR 11-7 Remediations:
      1. Live Friday -> Monday BTC Weekend Shock Resolution: Looks up settled weekend return from
         `silver_btc_weekend_shocks` for Monday sessions instead of hardcoding 0.0; flags clearly if
         run Friday evening prior to Sunday 23:59 UTC settlement.
      2. Strict Live Feed Completeness Guard: Rejects missing/NaN source tickers (zero silent 0.0 fill),
         while explicitly tagging legitimate regional exchange holidays (IsTradingDay=False).
      3. Campbell-Thompson OOS R2 (vs expanding historical mean) reported alongside sklearn OOS R2,
         plus widened Ridge/Lasso alpha grids with automated interiority (grid-edge) verification.
      4. Data Quality Audit on ^NSEI 9:15 AM IST Open prints (% exact Open == PrevClose check).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

# =============================================================================
# 1. CONSTANTS & 19 STRICTLY STATIONARY T-1 GLOBAL FEATURES FOR INDIA (^NSEI)
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

# (gold_causal_east_features col, HumanLabel, DriverGroup, LiveSourceTicker, LiveMetricType)
INDIA_T1_FEATURES: list[tuple[str, str, str, str, str]] = [
    ("GSPC_Ret_Tm1", "US S&P 500 (T-1)", "US Equity", "^GSPC", "ret"),
    ("NDX_Ret_Tm1", "US Nasdaq 100 (T-1)", "US Equity", "^NDX", "ret"),
    ("FTSE_Ret_Tm1", "UK FTSE 100 (T-1)", "Europe Equity", "^FTSE", "ret"),
    ("GDAXI_Ret_Tm1", "EU DAX 40 (T-1)", "Europe Equity", "^GDAXI", "ret"),
    ("N225_Ret_Tm1", "Japan Nikkei 225 (T-1)", "APAC Peer", "^N225", "ret"),
    ("HSI_Ret_Tm1", "HK Hang Seng (T-1)", "APAC Peer", "^HSI", "ret"),
    ("NSEI_Ret_Tm1", "India Nifty 50 Own Lag (T-1)", "India AR(1)", "^NSEI", "ret"),
    ("VIX_Change_Tm1", "US VIX 1D Change (T-1)", "Macro Stress", "^VIX", "chg"),
    ("DXY_Ret_Tm1", "US Dollar Index DXY (T-1)", "Macro Stress", "DX-Y.NYB", "ret"),
    ("TNX_Change_Tm1", "US 10Y Yield 1D Change (T-1)", "Macro Stress", "^TNX", "chg"),
    ("GOLD_Ret_Tm1", "Gold Futures (T-1)", "Macro Stress", "GC=F", "ret"),
    ("BRENT_Ret_Tm1", "Brent Crude Oil (T-1)", "Macro Stress", "BZ=F", "ret"),
    ("BTC_Ret_Tm1", "Bitcoin 1D Return (T-1)", "Macro Stress", "BTC-USD", "ret"),
    ("BTC_Weekend_Ret_T", "Bitcoin Weekend Shock (Sun->Mon)", "24/7 Crypto", "BTC_WKND", "wknd"),
    ("SMH_Ret_Tm1", "Semiconductors ETF SMH (T-1)", "Global Sector", "SMH", "ret"),
    ("XLF_Ret_Tm1", "US Financials ETF XLF (T-1)", "Global Sector", "XLF", "ret"),
    ("XLE_Ret_Tm1", "US Energy ETF XLE (T-1)", "Global Sector", "XLE", "ret"),
    ("XLP_Ret_Tm1", "Defensive Staples ETF XLP (T-1)", "Global Sector", "XLP", "ret"),
    ("IWM_Ret_Tm1", "US Small-Cap Breadth IWM (T-1)", "Global Sector", "IWM", "ret"),
]

FEATURE_COLS = [f[0] for f in INDIA_T1_FEATURES]
FEATURE_LABELS = {f[0]: f[1] for f in INDIA_T1_FEATURES}
FEATURE_GROUPS = {f[0]: f[2] for f in INDIA_T1_FEATURES}

# Widened regularization grids to avoid boundary clipping
RIDGE_ALPHAS = np.logspace(-1, 5, 40)  # 0.1 -> 100,000
LASSO_ALPHAS = np.logspace(-2, 2, 40)  # 0.01 -> 100.0 bps scale


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


# =============================================================================
# 2. DATA LOADER (GOLD CAUSAL EAST + NIFTY SPLIT + LIVE WEEKEND BTC LOOKUP)
# =============================================================================
def _load_india_transmission_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads strict T-1 global overnight features for active India (^NSEI) trading days,
    joined with Nifty 50's native Close-to-Close, Opening Gap (OvernightReturn), and
    Mumbai Core Intraday Return (in basis points, 100 bps = 1.00%).
    Also returns the latest global close panel and BTC weekend shocks table for live scoring.
    """
    con = _get_conn()
    try:
        east = con.execute(
            """
            SELECT *
            FROM gold_causal_east_features
            WHERE NSEI_IsTrading_T = TRUE
            ORDER BY TradeDate
            """
        ).fetchdf()

        nifty_native = con.execute(
            """
            SELECT TradeDate, Close AS NSEI_Close, DailyReturn, OvernightReturn, CoreIntradayReturn
            FROM silver_market_daily
            WHERE Ticker = '^NSEI'
            ORDER BY TradeDate
            """
        ).fetchdf()

        latest_panel = con.execute(
            """
            SELECT TradeDate, Ticker, DailyReturn_Aligned, DailyChange_Aligned, IsTradingDay
            FROM silver_aligned_weekday_panel
            WHERE TradeDate = (SELECT MAX(TradeDate) FROM silver_aligned_weekday_panel)
            """
        ).fetchdf()

        btc_wknd = con.execute(
            """
            SELECT MondayDate, FridayDate, SundayDate, BTC_Weekend_Return
            FROM silver_btc_weekend_shocks
            ORDER BY MondayDate
            """
        ).fetchdf()
    finally:
        con.close()

    east["TradeDate"] = pd.to_datetime(east["TradeDate"])
    nifty_native["TradeDate"] = pd.to_datetime(nifty_native["TradeDate"])
    if not btc_wknd.empty:
        btc_wknd["MondayDate"] = pd.to_datetime(btc_wknd["MondayDate"])

    merged = pd.merge(east, nifty_native, on="TradeDate", how="inner").sort_values("TradeDate")

    # Distinct economic horizons in basis points (100 bps = 1.00%):
    #   1) Opening Gap = overnight repricing into 9:15 AM IST bell
    #   2) Close-to-Close = overnight + Mumbai intraday combined
    #   3) Intraday = 9:15 AM -> 3:30 PM IST post-open trading
    merged["Target_CloseToClose_bps"] = merged["NSEI_Ret_T"].astype(float) * 10000.0
    merged["Target_OpenGap_bps"] = merged["OvernightReturn"].astype(float) * 10000.0
    merged["Target_Intraday_bps"] = merged["CoreIntradayReturn"].astype(float) * 10000.0

    keep_cols = ["TradeDate", "NSEI_Close", "Target_CloseToClose_bps", "Target_OpenGap_bps", "Target_Intraday_bps"] + FEATURE_COLS
    clean_df = merged[keep_cols].dropna().reset_index(drop=True)

    return clean_df, latest_panel, btc_wknd


# =============================================================================
# 3. MULTICOLLINEARITY AUDIT (VARIANCE INFLATION FACTOR — VIF)
# =============================================================================
def _compute_vif_table(X_df: pd.DataFrame) -> pd.DataFrame:
    """Computes Variance Inflation Factor (VIF) on standardized T-1 features to diagnose collinearity."""
    scaler = StandardScaler()
    Z = scaler.fit_transform(X_df.to_numpy(dtype=np.float64))
    rows: list[dict[str, Any]] = []
    for j, col in enumerate(X_df.columns):
        vif_val = float(variance_inflation_factor(Z, j))
        status = "SEVERE (>10)" if vif_val > 10.0 else ("HIGH (5-10)" if vif_val > 5.0 else "CLEAN (<5)")
        rows.append(
            {
                "Feature": col,
                "OvernightDriver": FEATURE_LABELS[col],
                "Group": FEATURE_GROUPS[col],
                "VIF": round(vif_val, 2),
                "Collinearity_Flag": status,
            }
        )
    return pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)


# =============================================================================
# 4. EXPANDING WALK-FORWARD OOS REGRESSION BENCHMARK (NESTED TIMESERIESSPLIT)
# =============================================================================
def _walk_forward_benchmark(
    X_arr: np.ndarray,
    y_bps: np.ndarray,
    dates: pd.Series,
    gspc_idx: int,
    oos_start_year: int = 2020,
    retrain_step: int = 126,
) -> dict[str, Any]:
    """
    Runs strictly causal expanding walk-forward validation (2020-Latest) comparing:
      1. Naive Expanding Historical Mean Baseline
      2. S&P 500-Only Linear Regression (1 feature)
      3. Unregularized OLS (all 19 T-1 global features)
      4. Ridge Regression L2 (nested TimeSeriesSplit CV alpha selection)
      5. Lasso Regression L1 (nested TimeSeriesSplit CV alpha selection)
    Reports both sklearn OOS R2 and strict Campbell-Thompson OOS R2 (vs expanding historical mean).
    """
    n_obs = len(y_bps)
    oos_cand = np.where(dates >= pd.Timestamp(f"{oos_start_year}-01-01"))[0]
    first_oos = int(oos_cand[0]) if len(oos_cand) else int(n_obs * 0.50)

    oos_idx: list[int] = []
    pred_mean: list[float] = []
    pred_sp: list[float] = []
    pred_ols: list[float] = []
    pred_ridge: list[float] = []
    pred_lasso: list[float] = []
    fold_alphas_ridge: list[float] = []
    fold_alphas_lasso: list[float] = []

    for test_start in range(first_oos, n_obs, retrain_step):
        test_end = min(test_start + retrain_step, n_obs)
        # Strict causal split for 1-session target: train on [0 : test_start], test on [test_start : test_end]
        X_tr, y_tr = X_arr[:test_start], y_bps[:test_start]
        X_te = X_arr[test_start:test_end]
        if len(y_tr) < 300:
            continue

        scaler = StandardScaler()
        Z_tr = scaler.fit_transform(X_tr)
        Z_te = scaler.transform(X_te)

        tscv = TimeSeriesSplit(n_splits=4)

        p_m = np.full(len(X_te), float(np.mean(y_tr)))
        m_sp = LinearRegression().fit(Z_tr[:, [gspc_idx]], y_tr)
        p_sp = m_sp.predict(Z_te[:, [gspc_idx]])

        m_ols = LinearRegression().fit(Z_tr, y_tr)
        p_ols = m_ols.predict(Z_te)

        m_ridge = RidgeCV(alphas=RIDGE_ALPHAS, cv=tscv).fit(Z_tr, y_tr)
        p_ridge = m_ridge.predict(Z_te)
        fold_alphas_ridge.append(float(m_ridge.alpha_))

        m_lasso = LassoCV(alphas=LASSO_ALPHAS, cv=tscv, max_iter=5000, random_state=42).fit(Z_tr, y_tr)
        p_lasso = m_lasso.predict(Z_te)
        fold_alphas_lasso.append(float(m_lasso.alpha_))

        oos_idx.extend(range(test_start, test_end))
        pred_mean.extend(p_m.tolist())
        pred_sp.extend(p_sp.tolist())
        pred_ols.extend(p_ols.tolist())
        pred_ridge.extend(p_ridge.tolist())
        pred_lasso.extend(p_lasso.tolist())

    y_oos = y_bps[oos_idx]
    oos_dates = dates.iloc[oos_idx].reset_index(drop=True)
    p_hist_mean = np.asarray(pred_mean, dtype=np.float64)
    sse_hist_mean = float(np.sum((y_oos - p_hist_mean) ** 2))

    preds_map = {
        "Ridge Regression - L2 (19 Global T-1)": np.asarray(pred_ridge, dtype=np.float64),
        "Lasso Regression - L1 (Sparse Global T-1)": np.asarray(pred_lasso, dtype=np.float64),
        "Unregularized OLS (19 Global T-1)": np.asarray(pred_ols, dtype=np.float64),
        "S&P 500-Only Linear Baseline (1 Feature)": np.asarray(pred_sp, dtype=np.float64),
        "Naive Expanding Mean Baseline": p_hist_mean,
    }

    rows: list[dict[str, Any]] = []
    for name, p in preds_map.items():
        r2_pct = float(r2_score(y_oos, p) * 100.0)
        # Strict Campbell-Thompson OOS R2 benchmarked against expanding historical mean (zero future mean peeking)
        sse_model = float(np.sum((y_oos - p) ** 2))
        ct_r2_pct = float((1.0 - sse_model / max(sse_hist_mean, 1e-12)) * 100.0)

        rmse = float(np.sqrt(mean_squared_error(y_oos, p)))
        mae = float(mean_absolute_error(y_oos, p))
        corr = float(np.corrcoef(y_oos, p)[0, 1]) if np.std(p) > 1e-8 else 0.0
        dir_acc = float(np.mean(np.sign(y_oos) == np.sign(p)) * 100.0)

        strong_m = np.abs(p) >= 25.0
        n_strong = int(strong_m.sum())
        strong_acc = float(np.mean(np.sign(y_oos[strong_m]) == np.sign(p[strong_m])) * 100.0) if n_strong >= 20 else np.nan

        rows.append(
            {
                "Model": name,
                "OOS_R2_Pct": round(r2_pct, 2),
                "CT_OOS_R2_Pct": round(ct_r2_pct, 2),
                "OOS_Corr": round(corr, 3),
                "OOS_RMSE_bps": round(rmse, 1),
                "OOS_MAE_bps": round(mae, 1),
                "Dir_HitRate_Pct": round(dir_acc, 1),
                "StrongSig_Days": n_strong,
                "StrongSig_HitRate_Pct": round(strong_acc, 1) if np.isfinite(strong_acc) else np.nan,
            }
        )

    bench_df = pd.DataFrame(rows).sort_values("OOS_R2_Pct", ascending=False).reset_index(drop=True)
    med_ridge = float(np.median(fold_alphas_ridge))
    med_lasso = float(np.median(fold_alphas_lasso))
    ridge_grid_ok = bool((med_ridge > RIDGE_ALPHAS[0] * 1.05) and (med_ridge < RIDGE_ALPHAS[-1] * 0.95))
    lasso_grid_ok = bool((med_lasso > LASSO_ALPHAS[0] * 1.05) and (med_lasso < LASSO_ALPHAS[-1] * 0.95))

    return {
        "benchmark_df": bench_df,
        "oos_dates": oos_dates,
        "y_oos": y_oos,
        "preds_map": preds_map,
        "median_ridge_alpha": round(med_ridge, 1),
        "median_lasso_alpha": round(med_lasso, 2),
        "ridge_grid_ok": ridge_grid_ok,
        "lasso_grid_ok": lasso_grid_ok,
    }


# =============================================================================
# 5. MASTER MODEL 7 RUNNER (INDIA TRANSMISSION + GAP VS. INTRADAY AUDIT)
# =============================================================================
def run_india_transmission_engine(
    oos_start_year: int = 2020,
    retrain_step: int = 126,
) -> dict[str, Any]:
    """
    Executes full Global-to-India (^NSEI) Strict T-1 Overnight Transmission Modeling:
      1. VIF Multicollinearity Pre-Audit across all 19 stationary T-1 global features
      2. 5-Model Walk-Forward OOS Benchmark (with both sklearn & Campbell-Thompson OOS R2)
      3. Market Efficiency Decomposition: Opening Gap (9:15 AM IST) vs Close-to-Close vs Intraday
      4. Full-Sample Production OLS vs Ridge vs Lasso Coefficient Shrinkage Comparison
      5. Live Next-Session Mumbai Pre-Market Global Transmission Impulse Waterfall
         (with Friday->Monday BTC Weekend Shock resolution & strict feed completeness check)
    """
    df, latest_panel, btc_wknd = _load_india_transmission_dataset()
    X_df = df[FEATURE_COLS]
    X_arr = X_df.to_numpy(dtype=np.float64)
    dates = df["TradeDate"]
    gspc_idx = FEATURE_COLS.index("GSPC_Ret_Tm1")

    # Data quality audit: verify ^NSEI Open is a real 9:15 AM IST print (not stale PrevClose)
    nsei_flat_open_pct = round(float(np.mean(np.isclose(df["Target_OpenGap_bps"], 0.0, atol=1e-6)) * 100.0), 2)

    # 1. Multicollinearity (VIF) Audit
    vif_df = _compute_vif_table(X_df)
    high_vif_cnt = int((vif_df["VIF"] > 5.0).sum())

    # 2. Walk-Forward OOS Benchmark across ALL 3 Nifty 50 Trading Segments
    wf_close = _walk_forward_benchmark(X_arr, df["Target_CloseToClose_bps"].to_numpy(dtype=np.float64), dates, gspc_idx, oos_start_year, retrain_step)
    wf_gap = _walk_forward_benchmark(X_arr, df["Target_OpenGap_bps"].to_numpy(dtype=np.float64), dates, gspc_idx, oos_start_year, retrain_step)
    wf_intra = _walk_forward_benchmark(X_arr, df["Target_Intraday_bps"].to_numpy(dtype=np.float64), dates, gspc_idx, oos_start_year, retrain_step)

    eff_rows: list[dict[str, Any]] = []
    segment_specs = [
        ("1. Mumbai 9:15 AM Opening Gap (Overnight)", wf_gap, "Overnight global repricing absorbed into the 9:15 AM IST opening bell"),
        ("2. Full Trading Day (Close-to-Close)", wf_close, "Combined Opening Gap + Mumbai intraday session return"),
        ("3. Mumbai Intraday (9:15 AM -> 3:30 PM IST)", wf_intra, "Post-open domestic trading (near-zero predictability from stale T-1 closes)"),
    ]
    for seg_name, wf_obj, interp in segment_specs:
        r_row = wf_obj["benchmark_df"][wf_obj["benchmark_df"]["Model"].str.startswith("Ridge")].iloc[0]
        l_row = wf_obj["benchmark_df"][wf_obj["benchmark_df"]["Model"].str.startswith("Lasso")].iloc[0]
        o_row = wf_obj["benchmark_df"][wf_obj["benchmark_df"]["Model"].str.startswith("Unregularized")].iloc[0]
        eff_rows.append(
            {
                "Nifty50_Session_Segment": seg_name,
                "Ridge_OOS_R2_Pct": r_row["OOS_R2_Pct"],
                "Ridge_CT_OOS_R2_Pct": r_row["CT_OOS_R2_Pct"],
                "Lasso_OOS_R2_Pct": l_row["OOS_R2_Pct"],
                "OLS_OOS_R2_Pct": o_row["OOS_R2_Pct"],
                "Ridge_OOS_Corr": r_row["OOS_Corr"],
                "Ridge_RMSE_bps": r_row["OOS_RMSE_bps"],
                "Ridge_DirHit_Pct": r_row["Dir_HitRate_Pct"],
                "Ridge_StrongHit_Pct": r_row["StrongSig_HitRate_Pct"],
                "Economic_Takeaway": interp,
            }
        )
    efficiency_df = pd.DataFrame(eff_rows)

    # 3. Full-Sample Production Models (Close-to-Close & Opening Gap)
    scaler_full = StandardScaler()
    Z_full = scaler_full.fit_transform(X_arr)
    tscv_full = TimeSeriesSplit(n_splits=5)

    y_c2c = df["Target_CloseToClose_bps"].to_numpy(dtype=np.float64)
    y_gap = df["Target_OpenGap_bps"].to_numpy(dtype=np.float64)

    ols_c2c = LinearRegression().fit(Z_full, y_c2c)
    ridge_c2c = RidgeCV(alphas=RIDGE_ALPHAS, cv=tscv_full).fit(Z_full, y_c2c)
    lasso_c2c = LassoCV(alphas=LASSO_ALPHAS, cv=tscv_full, max_iter=5000, random_state=42).fit(Z_full, y_c2c)
    ridge_gap = RidgeCV(alphas=RIDGE_ALPHAS, cv=tscv_full).fit(Z_full, y_gap)

    vif_map = dict(zip(vif_df["Feature"], vif_df["VIF"]))
    coef_rows: list[dict[str, Any]] = []
    for j, col in enumerate(FEATURE_COLS):
        coef_rows.append(
            {
                "Feature": col,
                "OvernightDriver": FEATURE_LABELS[col],
                "Group": FEATURE_GROUPS[col],
                "VIF": vif_map[col],
                "OLS_bps_per_1SD": round(float(ols_c2c.coef_[j]), 2),
                "Ridge_bps_per_1SD": round(float(ridge_c2c.coef_[j]), 2),
                "Lasso_bps_per_1SD": round(float(lasso_c2c.coef_[j]), 2),
                "Ridge_OpenGap_bps": round(float(ridge_gap.coef_[j]), 2),
                "Lasso_Selected": "KEPT" if abs(float(lasso_c2c.coef_[j])) > 0.05 else "Pruned (0)",
            }
        )
    coefs_df = (
        pd.DataFrame(coef_rows)
        .assign(_abs=lambda d: d["Ridge_bps_per_1SD"].abs())
        .sort_values("_abs", ascending=False)
        .drop(columns=["_abs"])
        .reset_index(drop=True)
    )
    lasso_kept_cnt = int((coefs_df["Lasso_Selected"] == "KEPT").sum())

    # 4. LIVE NEXT-SESSION MUMBAI PRE-MARKET TRANSMISSION BRIEF (SR 11-7 FEED & WEEKEND GUARDS)
    if latest_panel.empty:
        raise ValueError("Latest global panel snapshot is empty in silver_aligned_weekday_panel.")

    latest_global_ts = pd.to_datetime(latest_panel["TradeDate"].iloc[0])
    latest_global_date = latest_global_ts.strftime("%Y-%m-%d")

    lp_ret = dict(zip(latest_panel["Ticker"], latest_panel["DailyReturn_Aligned"]))
    lp_chg = dict(zip(latest_panel["Ticker"], latest_panel["DailyChange_Aligned"]))
    lp_trd = dict(zip(latest_panel["Ticker"], latest_panel["IsTradingDay"].fillna(False).astype(bool)))

    # Strict live feed completeness verification (reject missing/NaN source tickers rather than silent 0.0!)
    missing_live: list[str] = []
    for _, _, _, src_tk, m_type in INDIA_T1_FEATURES:
        if m_type == "ret":
            if src_tk not in lp_ret or pd.isna(lp_ret[src_tk]):
                missing_live.append(src_tk)
        elif m_type == "chg":
            if src_tk not in lp_chg or pd.isna(lp_chg[src_tk]):
                missing_live.append(src_tk)
    if missing_live:
        raise ValueError(f"Live Model 7 inference aborted: missing/NaN tickers on {latest_global_date}: {missing_live}")

    # SR 11-7 Fix: Properly resolve Friday -> Monday BTC Weekend Shock instead of hardcoding 0.0
    is_friday_close = latest_global_ts.dayofweek == 4
    btc_wknd_val = 0.0
    btc_wknd_disp = "0.00% (Tue-Fri Session)"
    btc_wknd_status = "Not Applicable (Mid-Week)"

    if is_friday_close:
        next_monday = latest_global_ts + pd.Timedelta(days=3)
        wknd_match = btc_wknd[btc_wknd["MondayDate"] == next_monday] if not btc_wknd.empty else pd.DataFrame()
        if not wknd_match.empty and pd.notna(wknd_match["BTC_Weekend_Return"].iloc[0]):
            btc_wknd_val = float(wknd_match["BTC_Weekend_Return"].iloc[0])
            btc_wknd_disp = f"{btc_wknd_val * 100.0:+.2f}% (Settled Sun UTC)"
            btc_wknd_status = f"Settled Weekend Shock Applied (Mon {next_monday.strftime('%Y-%m-%d')})"
        else:
            btc_wknd_val = 0.0
            btc_wknd_disp = "0.00% (Pending Sun UTC Close)"
            btc_wknd_status = f"Pending Weekend Settlement (Mon {next_monday.strftime('%Y-%m-%d')} — Fri EOD Preview)"

    live_x_vals: list[float] = []
    live_display_strs: list[str] = []
    for col, lbl, grp, src_tk, m_type in INDIA_T1_FEATURES:
        if m_type == "ret":
            v = float(lp_ret[src_tk])
            hol_tag = "" if lp_trd.get(src_tk, False) else " (Closed / Feed Lag)"
            disp = f"{v * 100.0:+.2f}%{hol_tag}"
        elif m_type == "chg":
            v = float(lp_chg[src_tk])
            hol_tag = "" if lp_trd.get(src_tk, False) else " (Closed / Feed Lag)"
            disp = (f"{v * 100.0:+.0f} bps" if src_tk == "^TNX" else f"{v:+.2f} pts") + hol_tag
        else:
            v = btc_wknd_val
            disp = btc_wknd_disp
        live_x_vals.append(v)
        live_display_strs.append(disp)

    live_X_arr = np.asarray(live_x_vals, dtype=np.float64).reshape(1, -1)
    live_Z = scaler_full.transform(live_X_arr)[0]

    pred_c2c_bps = float(ridge_c2c.intercept_ + np.dot(ridge_c2c.coef_, live_Z))
    pred_gap_bps = float(ridge_gap.intercept_ + np.dot(ridge_gap.coef_, live_Z))
    pred_lasso_bps = float(lasso_c2c.intercept_ + np.dot(lasso_c2c.coef_, live_Z))

    contrib_rows: list[dict[str, Any]] = []
    for j, col in enumerate(FEATURE_COLS):
        c_c2c = float(ridge_c2c.coef_[j] * live_Z[j])
        c_gap = float(ridge_gap.coef_[j] * live_Z[j])
        contrib_rows.append(
            {
                "Feature": col,
                "OvernightDriver": FEATURE_LABELS[col],
                "Latest_Global_Move": live_display_strs[j],
                "Z_Score": round(float(live_Z[j]), 2),
                "Ridge_FullDay_Contrib_bps": round(c_c2c, 1),
                "Ridge_OpenGap_Contrib_bps": round(c_gap, 1),
            }
        )
    live_waterfall_df = (
        pd.DataFrame(contrib_rows)
        .assign(_abs=lambda d: d["Ridge_OpenGap_Contrib_bps"].abs())
        .sort_values("_abs", ascending=False)
        .drop(columns=["_abs"])
        .reset_index(drop=True)
    )

    oos_timeline_df = pd.DataFrame(
        {
            "TradeDate": wf_gap["oos_dates"].dt.strftime("%Y-%m-%d"),
            "Actual_OpenGap_bps": np.round(wf_gap["y_oos"], 1),
            "Pred_Ridge_OpenGap_bps": np.round(wf_gap["preds_map"]["Ridge Regression - L2 (19 Global T-1)"], 1),
            "Actual_CloseToClose_bps": np.round(wf_close["y_oos"], 1),
            "Pred_Ridge_CloseToClose_bps": np.round(wf_close["preds_map"]["Ridge Regression - L2 (19 Global T-1)"], 1),
        }
    )

    gap_r = efficiency_df.iloc[0]
    c2c_r = efficiency_df.iloc[1]
    int_r = efficiency_df.iloc[2]
    top_c2c_model = wf_close["benchmark_df"].iloc[0]
    top_gap_model = wf_gap["benchmark_df"].iloc[0]

    ols_l2_norm = round(float(np.linalg.norm(ols_c2c.coef_)), 1)
    ridge_l2_norm = round(float(np.linalg.norm(ridge_c2c.coef_)), 1)
    impulse_bias = "Mild Positive Tailwind" if pred_gap_bps >= 10.0 else ("Mild Negative Headwind" if pred_gap_bps <= -10.0 else "Flat / Neutral Pre-Market Cue")

    live_snapshot = {
        "latest_global_close_date": latest_global_date,
        "oos_period": f"{wf_close['oos_dates'].iloc[0].strftime('%Y-%m-%d')} -> {wf_close['oos_dates'].iloc[-1].strftime('%Y-%m-%d')}",
        "oos_days": int(len(wf_close["y_oos"])),
        "high_vif_features_gt5": high_vif_cnt,
        "max_vif_feature": f"{vif_df.iloc[0]['OvernightDriver']} (VIF={vif_df.iloc[0]['VIF']})",
        "ols_coef_l2_norm": ols_l2_norm,
        "ridge_coef_l2_norm": ridge_l2_norm,
        "lasso_kept_features": lasso_kept_cnt,
        "gap_ridge_oos_r2_pct": float(gap_r["Ridge_OOS_R2_Pct"]),
        "gap_ridge_ct_oos_r2_pct": float(gap_r["Ridge_CT_OOS_R2_Pct"]),
        "gap_ridge_dir_hit_pct": float(gap_r["Ridge_DirHit_Pct"]),
        "gap_ridge_strong_hit_pct": float(gap_r["Ridge_StrongHit_Pct"]),
        "c2c_ridge_oos_r2_pct": float(c2c_r["Ridge_OOS_R2_Pct"]),
        "c2c_ridge_dir_hit_pct": float(c2c_r["Ridge_DirHit_Pct"]),
        "intraday_ridge_oos_r2_pct": float(int_r["Ridge_OOS_R2_Pct"]),
        "live_pred_opengap_bps": round(pred_gap_bps, 1),
        "live_pred_c2c_ridge_bps": round(pred_c2c_bps, 1),
        "live_pred_c2c_lasso_bps": round(pred_lasso_bps, 1),
        "live_impulse_bias": impulse_bias,
        "btc_weekend_status": btc_wknd_status,
        "nsei_flat_open_pct": nsei_flat_open_pct,
        "ridge_alpha_grid_ok": bool(wf_gap["ridge_grid_ok"] and wf_close["ridge_grid_ok"]),
        "lasso_alpha_grid_ok": bool(wf_gap["lasso_grid_ok"] and wf_close["lasso_grid_ok"]),
    }

    notes = {
        "finance_context": (
            "Before Mumbai's NSE opens at 9:15 AM IST, desks estimate how prior-day Wall Street, European, Dollar, "
            "Crude, and Bitcoin closes transmit into India's Nifty 50 across Opening Gap, Close-to-Close, and Post-Open Intraday. "
            "Scope note: 100% free public EOD baseline (excludes paid pre-open GIFT Nifty futures and live intraday USD/INR feeds)."
        ),
        "ds_methodology": (
            f"Uses 19 strictly stationary, strict T-1 global closes from `gold_causal_east_features` (verified 6+ hour "
            f"causality margin before 9:15 AM IST). VIF diagnoses severe US equity collinearity ({high_vif_cnt} features > 5.0; "
            f"max = {live_snapshot['max_vif_feature']}), motivating Ridge (L2) & Lasso (L1) via nested TimeSeriesSplit "
            f"across {live_snapshot['oos_days']:,} unseen OOS days. Reports both sklearn OOS R2 and strict Campbell-Thompson "
            f"OOS R2 (vs expanding historical mean). Disclosure: Strict T-1 lower bound (omits pre-open GIFT Nifty, "
            f"US overnight futures & early Tokyo session); ^NSEI exact flat-open rate = {nsei_flat_open_pct}%."
        ),
        "key_insight": (
            f"Market Efficiency Decomposition (Walk-Forward OOS {live_snapshot['oos_period']}): Strict T-1 global closes "
            f"explain {gap_r['Ridge_OOS_R2_Pct']}% OOS R2 (Campbell-Thompson: {gap_r['Ridge_CT_OOS_R2_Pct']}%) of Nifty 50's "
            f"9:15 AM Opening Gap (Dir Hit = {gap_r['Ridge_DirHit_Pct']}%; Strong |Pred|>=25 bps Hit = "
            f"{gap_r['Ridge_StrongHit_Pct']}%) and {c2c_r['Ridge_OOS_R2_Pct']}% of Full-Day Close-to-Close returns—while "
            f"post-open Mumbai Intraday OOS R2 drops to {int_r['Ridge_OOS_R2_Pct']}%, consistent with rapid opening-bell "
            f"repricing of prior-day global closes. L2 shrinkage reduced OLS weight norm from {ols_l2_norm} -> {ridge_l2_norm}. "
            f"Live Cue ({latest_global_date} Global Close | BTC Weekend: {btc_wknd_status}): Implied Opening Gap = "
            f"{pred_gap_bps:+.1f} bps ({impulse_bias})."
        ),
        "graph_summary": (
            f"Opening Gap Winner: '{top_gap_model['Model']}' (OOS R2 = {top_gap_model['OOS_R2_Pct']}%, "
            f"CT-R2 = {top_gap_model['CT_OOS_R2_Pct']}%, Dir Hit = {top_gap_model['Dir_HitRate_Pct']}%). "
            f"Full-Day Winner: '{top_c2c_model['Model']}' (OOS R2 = {top_c2c_model['OOS_R2_Pct']}%)."
        ),
        "table_summary": (
            f"Compares OLS vs. Ridge (L2) vs. Lasso (L1) standardized sensitivities (bps per +1SD global move), VIF "
            f"collinearity diagnostics, and live next-session Mumbai transmission contributions."
        ),
    }

    return {
        "live_snapshot": live_snapshot,
        "vif_df": vif_df,
        "efficiency_df": efficiency_df,
        "benchmark_gap_df": wf_gap["benchmark_df"],
        "benchmark_c2c_df": wf_close["benchmark_df"],
        "coefs_df": coefs_df,
        "live_waterfall_df": live_waterfall_df,
        "oos_timeline_df": oos_timeline_df,
        "notes": notes,
    }


# =============================================================================
# 6. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 122)
    print("PHASE B — MODEL 7 OF 9 (model07_ridge_india_transmission.py) [SR 11-7 REMEDIATED] — STANDALONE TERMINAL AUDIT")
    print("=" * 122)

    res = run_india_transmission_engine(oos_start_year=2020, retrain_step=126)
    ls = res["live_snapshot"]

    print(
        f"\nLIVE PRE-MARKET INDIA TRANSMISSION CUE (From {ls['latest_global_close_date']} Global Close -> Next Mumbai Open):"
    )
    print(f"   * Implied Nifty 50 9:15 AM Opening Gap (Ridge) : {ls['live_pred_opengap_bps']:+.1f} bps  [{ls['live_impulse_bias']}]")
    print(f"   * Implied Full-Day Close-to-Close Transmission : Ridge = {ls['live_pred_c2c_ridge_bps']:+.1f} bps | Lasso = {ls['live_pred_c2c_lasso_bps']:+.1f} bps")
    print(f"   * BTC Weekend Shock Resolution                 : {ls['btc_weekend_status']}")
    print(f"   * SR 11-7 Diagnostics                          : ^NSEI Flat-Open Rate = {ls['nsei_flat_open_pct']}% | Ridge Grid Interior = {ls['ridge_alpha_grid_ok']} | Lasso Grid Interior = {ls['lasso_alpha_grid_ok']}")
    print(f"   * Regularization Impact (Bias-Variance Audit)  : OLS L2-Norm = {ls['ols_coef_l2_norm']} -> Ridge L2-Norm = {ls['ridge_coef_l2_norm']} | Lasso Kept {ls['lasso_kept_features']}/19 Features")

    print(f"\n1. MULTICOLLINEARITY PRE-AUDIT (TOP 8 HIGHEST VIF T-1 FEATURES | {ls['high_vif_features_gt5']} FEATURES > 5.0):")
    print(res["vif_df"].head(8).to_string(index=False))

    print(f"\n2. MARKET EFFICIENCY DECOMPOSITION — OPENING GAP VS. FULL DAY VS. MUMBAI INTRADAY (OOS {ls['oos_period']}):")
    e_cols = [
        "Nifty50_Session_Segment", "Ridge_OOS_R2_Pct", "Ridge_CT_OOS_R2_Pct", "Lasso_OOS_R2_Pct",
        "OLS_OOS_R2_Pct", "Ridge_OOS_Corr", "Ridge_RMSE_bps", "Ridge_DirHit_Pct", "Ridge_StrongHit_Pct",
    ]
    print(res["efficiency_df"][e_cols].to_string(index=False))

    print(f"\n3. 5-MODEL WALK-FORWARD OOS BENCHMARK — NIFTY 50 9:15 AM IST OPENING GAP (N={ls['oos_days']:,} UNSEEN DAYS):")
    print(res["benchmark_gap_df"].to_string(index=False))

    print(f"\n4. LIVE NEXT-SESSION TRANSMISSION WATERFALL (TOP 6 ACTIVE GLOBAL PUSHERS FROM {ls['latest_global_close_date']}):")
    print(res["live_waterfall_df"].head(6).to_string(index=False))

    print(f"\n   [Key Insight] {res['notes']['key_insight']}")
    print("=" * 122)