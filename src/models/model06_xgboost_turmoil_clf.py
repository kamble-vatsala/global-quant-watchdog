"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase B — Model 6 of 9 (One Model = One File) [SR 11-7 Remediated]:
Purged Walk-Forward Monotonic XGBoost & Hybrid Ensemble 5D / 20D Global Turmoil Classifier + TreeSHAP

SR 11-7 Remediations & Disclosures:
  1. Timestamp-Verified Purge Gap: Every walk-forward fold filters and asserts strictly by
     `Target_End_Date < Test_Start_Date` (proving mathematically zero forward-label overlap).
  2. Zero Silent ETF Reweighting / Zero-Fill: Requires >= 98% active SPY-calendar coverage across
     all 5 synchronous ETFs and drops incomplete rows rather than filling missing returns with 0.0.
  3. Dimensionally Clean Dispersion: Masks non-trading exchange holidays before computing cross-sectional
     `Regional_Dispersion_5D` in daily % (removes erroneous sqrt(252) time-series scaling).
  4. Verified Exact TreeSHAP Additivity: Retains base log-odds (`bias`) and asserts that
     sigmoid(bias + sum(SHAP_j)) matches XGBoost live probability within 1e-4.
  5. Live-Row Freshness Guard: Asserts `live_date == latest_active_market_date` so a latest-day NaN
     feature can never silently return a stale prediction date.
  6. Ensemble Calibration + Trailing Realized-Vol Diagnostic + Honest Development-Era Disclosure:
     Audits 5-bucket calibration on BOTH the live Hybrid Ensemble and Monotonic XGBoost, reports
     effective independent OOS sample size (N_eff = N / H), and discloses v1 -> v2 iteration history.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

# =============================================================================
# 1. CONSTANTS & 14 MACRO-RISK FEATURES WITH DOMAIN MONOTONICITY
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

GLOBAL_SYNC_ETFS = ["SPY", "VGK", "EWJ", "FXI", "INDA"]
EQUITY_INDICES = ["^GSPC", "^NDX", "^FTSE", "^GDAXI", "^N225", "^HSI", "000001.SS", "^NSEI"]

REQUIRED_TICKERS = list(
    dict.fromkeys(
        GLOBAL_SYNC_ETFS
        + EQUITY_INDICES
        + ["^VIX", "DX-Y.NYB", "^TNX", "BZ=F", "BTC-USD"]
    )
)

# (ColumnName, HumanLabel, MonotonicConstraint: +1=higher->more risk, -1=lower->more risk, 0=free non-linear)
# Note: VIX_Level is a mean-reverting volatility level (paired with VIX_Z252); non-stationary US10Y_Level is excluded.
STATIONARY_FEATURES: list[tuple[str, str, int]] = [
    ("VIX_Level", "US VIX Fear Level", 1),
    ("VIX_5D_Chg", "VIX 5-Day Spike (pts)", 0),
    ("VIX_Z252", "VIX 252D Z-Score", 1),
    ("Global_Vol5D", "Global 5D Realized Vol (%)", 1),
    ("Global_Vol20D", "Global 20D Realized Vol (%)", 1),
    ("Global_Vol_Breakout", "Vol Breakout (5D / 60D Ratio)", 0),
    ("Global_Ret20D", "Global Top-5 20D Return (%)", -1),
    ("Global_DD_252D", "Global Rolling 1Y Drawdown (%)", -1),
    ("Global_Dist_SMA200", "Global Dist vs 200D SMA (%)", -1),
    ("Regional_Dispersion_5D", "Regional Dispersion (5D Daily %)", 1),
    ("DXY_Ret20D", "US Dollar (DXY) 20D Return (%)", 0),
    ("US10Y_20D_Chg", "US 10Y Yield 20D Velocity (bps)", 0),
    ("Brent_Vol20D", "Brent Crude 20D Volatility (%)", 1),
    ("BTC_Ret20D", "Bitcoin 20D Liquidity Return (%)", 0),
]

FEATURE_COLS = [f[0] for f in STATIONARY_FEATURES]
FEATURE_LABELS = {f[0]: f[1] for f in STATIONARY_FEATURES}
MONOTONE_TUPLE = tuple(f[2] for f in STATIONARY_FEATURES)


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


# =============================================================================
# 2. CAUSAL FEATURE ENGINEERING & FORWARD TURMOIL TARGETS (WITH TARGET_END_DATE)
# =============================================================================
def _build_supervised_dataset(horizon_days: int = 20) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Timestamp]:
    """
    Constructs:
      - X_df              : 14 causal Day-t macro & risk features (zero non-stationary yield levels)
      - y_s               : Binary Forward H-day Global Turmoil target (NaN on latest H unmatured days)
      - meta_df           : Auxiliary dates, exact Target_End_Date, composite index, VIX & forward risk
      - latest_market_dt  : Latest active synchronous NYSE market date (for live-row staleness check)
    """
    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(REQUIRED_TICKERS))
        df = con.execute(
            f"""
            SELECT TradeDate, Ticker, Close_FFill, DailyReturn_Aligned, IsTradingDay, IsExpectedSession
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({placeholders})
            ORDER BY TradeDate
            """,
            REQUIRED_TICKERS,
        ).fetchdf()
    finally:
        con.close()

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    piv_cls = df.pivot(index="TradeDate", columns="Ticker", values="Close_FFill").sort_index()
    piv_ret = df.pivot(index="TradeDate", columns="Ticker", values="DailyReturn_Aligned").sort_index()
    piv_trd = df.pivot(index="TradeDate", columns="Ticker", values="IsTradingDay").sort_index().fillna(False).astype(bool)
    piv_exp = df.pivot(index="TradeDate", columns="Ticker", values="IsExpectedSession").sort_index().fillna(False).astype(bool)

    # SR 11-7 R-01 & R-02 Fix: Anchor on INDEPENDENT expected NYSE sessions and capture
    # latest_expected_nyse_dt BEFORE any dropna() filtering so missing ETFs cannot move the target backward!
    expected_nyse_idx = piv_exp["SPY"][piv_exp["SPY"]].index
    if len(expected_nyse_idx) == 0:
        raise ValueError("No independent expected NYSE sessions found for SPY in silver_aligned_weekday_panel.")
    latest_market_dt = pd.Timestamp(expected_nyse_idx[-1])

    piv_cls = piv_cls.loc[expected_nyse_idx]
    piv_ret = piv_ret.loc[expected_nyse_idx]
    piv_trd = piv_trd.loc[expected_nyse_idx]

    # SR 11-7 Feed Integrity Guard: verify >= 98% observed coverage against independent expected NYSE sessions
    for tk in GLOBAL_SYNC_ETFS:
        if tk not in piv_ret.columns:
            raise ValueError(f"Missing required composite ETF '{tk}' in DuckDB panel.")
        cov = float(piv_trd[tk].mean())
        if cov < 0.98:
            raise ValueError(f"Insufficient independent NYSE session coverage for {tk}: {cov:.2%} (< 98%).")

    # Enforce complete 5/5 non-null ETF return rows (zero silent reweighting or fillna(0.0)!)
    etf_ret_df = piv_ret[GLOBAL_SYNC_ETFS].dropna(how="any")
    valid_etf_idx = etf_ret_df.index

    piv_cls = piv_cls.loc[valid_etf_idx]
    piv_ret = piv_ret.loc[valid_etf_idx]
    piv_trd = piv_trd.loc[valid_etf_idx]

    # Equal-weighted Synchronous 5-ETF Global Equity Composite (4:00 PM ET clock)
    comp_ret = etf_ret_df.mean(axis=1)
    comp_idx = 100.0 * (1.0 + comp_ret).cumprod()

    # --- 14 CAUSAL MACRO-RISK FEATURES (DATA <= t ONLY) ---
    X = pd.DataFrame(index=valid_etf_idx)
    vix = piv_cls["^VIX"]
    X["VIX_Level"] = vix
    X["VIX_5D_Chg"] = vix - vix.shift(5)
    vix_mu252 = vix.rolling(252, min_periods=120).mean()
    vix_sd252 = vix.rolling(252, min_periods=120).std(ddof=1).replace(0.0, np.nan)
    X["VIX_Z252"] = (vix - vix_mu252) / vix_sd252

    vol5 = comp_ret.rolling(5, min_periods=5).std(ddof=1) * np.sqrt(252.0) * 100.0
    vol20 = comp_ret.rolling(20, min_periods=15).std(ddof=1) * np.sqrt(252.0) * 100.0
    vol60 = comp_ret.rolling(60, min_periods=40).std(ddof=1) * np.sqrt(252.0) * 100.0
    X["Global_Vol5D"] = vol5
    X["Global_Vol20D"] = vol20
    X["Global_Vol_Breakout"] = vol5 / vol60.replace(0.0, np.nan)

    X["Global_Ret20D"] = ((comp_idx / comp_idx.shift(20)) - 1.0) * 100.0
    X["Global_DD_252D"] = ((comp_idx / comp_idx.rolling(252, min_periods=60).max()) - 1.0) * 100.0
    sma200 = comp_idx.rolling(200, min_periods=150).mean()
    X["Global_Dist_SMA200"] = ((comp_idx / sma200) - 1.0) * 100.0

    # SR 11-7 Fix: Mask holiday zeros before cross-sectional std & express cleanly in daily % (no bogus sqrt(252))
    active_eq_ret = piv_ret[EQUITY_INDICES].where(piv_trd[EQUITY_INDICES])
    X["Regional_Dispersion_5D"] = active_eq_ret.std(axis=1, ddof=1).rolling(5, min_periods=3).mean() * 100.0

    X["DXY_Ret20D"] = ((piv_cls["DX-Y.NYB"] / piv_cls["DX-Y.NYB"].shift(20)) - 1.0) * 100.0
    X["US10Y_20D_Chg"] = (piv_cls["^TNX"] - piv_cls["^TNX"].shift(20)) * 100.0  # bps velocity
    X["Brent_Vol20D"] = piv_ret["BZ=F"].rolling(20, min_periods=15).std(ddof=1) * np.sqrt(252.0) * 100.0
    X["BTC_Ret20D"] = ((piv_cls["BTC-USD"] / piv_cls["BTC-USD"].shift(20)) - 1.0) * 100.0

    X = X[FEATURE_COLS]

    # --- DETERMINISTIC FORWARD H-DAY TURMOIL TARGET (STRICTLY t+1 .. t+H) ---
    r_arr = comp_ret.to_numpy(dtype=np.float64)
    n = len(r_arr)
    fwd_vol = np.full(n, np.nan)
    fwd_dd = np.full(n, np.nan)
    fwd_ret = np.full(n, np.nan)
    target_end_dates = pd.Series(pd.NaT, index=valid_etf_idx, dtype="datetime64[ns]")

    dd_cut = -3.0 if horizon_days <= 5 else -5.0
    vol_cut = 18.0

    for i in range(n - horizon_days):
        w = r_arr[i + 1 : i + 1 + horizon_days]
        fwd_vol[i] = float(np.std(w, ddof=1) * np.sqrt(252.0) * 100.0)
        path = np.cumprod(1.0 + w)
        fwd_dd[i] = float((np.min(path) - 1.0) * 100.0)
        fwd_ret[i] = float((path[-1] - 1.0) * 100.0)
        target_end_dates.iloc[i] = valid_etf_idx[i + horizon_days]

    y_vals = np.where(
        np.isfinite(fwd_vol),
        ((fwd_vol >= vol_cut) | (fwd_dd <= dd_cut)).astype(float),
        np.nan,
    )
    y_series = pd.Series(y_vals, index=valid_etf_idx, name=f"Turmoil_{horizon_days}D")

    meta = pd.DataFrame(
        {
            "TradeDate": valid_etf_idx,
            "Target_End_Date": target_end_dates.values,
            "Global_Index_100": np.round(comp_idx.to_numpy(dtype=np.float64), 2),
            "VIX_Level": np.round(vix.to_numpy(dtype=np.float64), 2),
            "Fwd_AnnVol_Pct": np.round(fwd_vol, 2),
            "Fwd_WorstDD_Pct": np.round(fwd_dd, 2),
            "Fwd_Ret_Pct": np.round(fwd_ret, 2),
        },
        index=valid_etf_idx,
    )

    valid_x = X.dropna().index
    return X.loc[valid_x], y_series.loc[valid_x], meta.loc[valid_x], latest_market_dt


# =============================================================================
# 3. MONOTONIC REGULARIZED XGBOOST & EXACT NATIVE C++ TREESHAP
# =============================================================================
def _fit_monotonic_xgb(X_train: np.ndarray, y_train: np.ndarray) -> xgb.XGBClassifier:
    """
    Fits a shallow, heavily regularized, domain-monotonic XGBoost classifier.
    Directly optimizes proper binary log-loss.
    """
    base_rate = float(np.clip(np.mean(y_train), 0.02, 0.98))
    model = xgb.XGBClassifier(
        n_estimators=90,
        max_depth=2,
        learning_rate=0.04,
        subsample=0.75,
        colsample_bytree=0.80,
        min_child_weight=35,
        reg_alpha=2.0,
        reg_lambda=12.0,
        gamma=0.3,
        monotone_constraints=MONOTONE_TUPLE,
        objective="binary:logistic",
        eval_metric="logloss",
        base_score=base_rate,
        random_state=42,
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    return model


def _compute_exact_treeshap(model: xgb.XGBClassifier, X_mat: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact Lundberg TreeSHAP via XGBoost native C++ pred_contribs=True (returns feature contribs + base log-odds)."""
    dmat = xgb.DMatrix(X_mat)
    contribs = model.get_booster().predict(dmat, pred_contribs=True)
    if contribs.ndim == 1:
        return contribs[:-1].reshape(1, -1), float(contribs[-1])
    return contribs[:, :-1], float(contribs[0, -1])


def _build_calibration_table(probs: np.ndarray, y_true: np.ndarray) -> tuple[pd.DataFrame, bool]:
    """Builds 5-bucket probability reliability table and checks empirical monotonicity."""
    bins = [0.0, 0.20, 0.40, 0.60, 0.80, 1.01]
    bin_labels = ["0%-20% (Calm)", "20%-40% (Low)", "40%-60% (Elevated)", "60%-80% (High)", "80%-100% (Extreme)"]
    cal_raw = pd.DataFrame({"p": probs, "y": y_true})
    cal_raw["Prob_Bucket"] = pd.cut(cal_raw["p"], bins=bins, labels=bin_labels, include_lowest=True)

    cal_rows: list[dict[str, Any]] = []
    realized_rates: list[float] = []
    for lbl in bin_labels:
        sub = cal_raw[cal_raw["Prob_Bucket"] == lbl]
        if sub.empty:
            continue
        real_rate = float(sub["y"].mean() * 100.0)
        realized_rates.append(real_rate)
        cal_rows.append(
            {
                "Predicted_Prob_Bucket": lbl,
                "OOS_Days": int(len(sub)),
                "Mean_Predicted_Prob_Pct": round(float(sub["p"].mean() * 100.0), 1),
                "Realized_Turmoil_Rate_Pct": round(real_rate, 1),
                "Calibration_Gap_Pct": round(float((sub["p"].mean() - sub["y"].mean()) * 100.0), 1),
            }
        )
    is_monotonic = all(realized_rates[k] <= realized_rates[k + 1] for k in range(len(realized_rates) - 1)) if len(realized_rates) >= 2 else True
    return pd.DataFrame(cal_rows), is_monotonic


# =============================================================================
# 4. MASTER PURGED WALK-FORWARD 4-MODEL BENCHMARK & TREESHAP ENGINE
# =============================================================================
def _assert_live_freshness(
    latest_feature_dt: pd.Timestamp,
    latest_expected_nyse_dt: pd.Timestamp,
) -> None:
    """
    SR 11-7 R-02 Independent Freshness Guard:
    Fails loudly if the latest complete feature row lags behind the independent expected NYSE session.
    """
    if pd.Timestamp(latest_feature_dt) != pd.Timestamp(latest_expected_nyse_dt):
        raise ValueError(
            f"Model 6 live feature staleness detected: latest complete feature row is "
            f"{pd.Timestamp(latest_feature_dt).date()}, but independent latest expected NYSE session is "
            f"{pd.Timestamp(latest_expected_nyse_dt).date()} (missing latest-session ETF or macro feature)."
        )

def run_xgboost_turmoil_classifier(
    horizon_days: int = 20,
    oos_start_year: int = 2020,
    retrain_step_days: int = 126,
) -> dict[str, Any]:
    """
    Executes Purged Expanding Walk-Forward Global Turmoil Forecasting (H in {5, 20}):
      1. Benchmarks 4 models on identical timestamp-purged semi-annual folds (2020-Latest):
         - VIX-Only Logistic Baseline (1 Feature)
         - Regularized L2 Logistic (14 Macro-Risk Features)
         - Monotonic Regularized XGBoost (14 Macro-Risk Features)
         - Hybrid Quant Ensemble (50% L2 Logistic + 50% Monotonic XGBoost)
         (Plus diagnostic Trailing 20D Realized-Vol Logistic baseline in live_snapshot)
      2. Audits 5-Bucket Probability Calibration Reliability on BOTH Hybrid Ensemble & Monotonic XGB
      3. Fits production models strictly on all matured labels (<= T - H), enforces live-row freshness,
         and verifies exact TreeSHAP additivity: sigmoid(bias + sum(SHAP_j)) == live_xgb_p.
    """
    X_df, y_s, meta_df, latest_market_dt = _build_supervised_dataset(horizon_days=horizon_days)
    vix_col_idx = FEATURE_COLS.index("VIX_Level")
    vol20_col_idx = FEATURE_COLS.index("Global_Vol20D")

    # SR 11-7 Freshness Guard: latest complete feature row must match latest active NYSE market close
    # SR 11-7 R-02 Freshness Guard: compare latest complete feature row vs INDEPENDENT expected NYSE session
    _assert_live_freshness(pd.Timestamp(X_df.index[-1]), latest_market_dt)

    matured_mask = y_s.notna()
    X_mat_df = X_df.loc[matured_mask]
    y_mat_s = y_s.loc[matured_mask].astype(int)
    meta_mat = meta_df.loc[matured_mask]

    X_arr = X_mat_df.to_numpy(dtype=np.float64)
    y_arr = y_mat_s.to_numpy(dtype=int)
    dates_mat = pd.DatetimeIndex(X_mat_df.index)
    target_end_arr = pd.to_datetime(meta_mat["Target_End_Date"]).to_numpy()
    n_mat = len(y_arr)

    oos_candidates = np.where(dates_mat >= pd.Timestamp(f"{oos_start_year}-01-01"))[0]
    first_oos_idx = int(oos_candidates[0]) if len(oos_candidates) else int(n_mat * 0.50)

    oos_indices: list[int] = []
    probs_vix: list[float] = []
    probs_rvol: list[float] = []
    probs_lr: list[float] = []
    probs_xgb: list[float] = []
    probs_ens: list[float] = []
    fold_rows: list[dict[str, Any]] = []

    fold_num = 0
    for test_start in range(first_oos_idx, n_mat, retrain_step_days):
        test_end = min(test_start + retrain_step_days, n_mat)
        test_start_dt = dates_mat[test_start]

        # SR 11-7 STRICT TIMESTAMP PURGE: every training label MUST mature strictly BEFORE test_start_dt!
        train_indices = np.where(target_end_arr < np.datetime64(test_start_dt))[0]
        if len(train_indices) < 300:
            continue

        last_tr_idx = int(train_indices[-1])
        last_tr_target_end = pd.Timestamp(target_end_arr[last_tr_idx])
        assert last_tr_idx < test_start, f"Fold {fold_num + 1}: train index {last_tr_idx} >= test_start {test_start}"
        assert last_tr_target_end < pd.Timestamp(test_start_dt), (
            f"LABEL OVERLAP DETECTED in fold {fold_num + 1}: "
            f"last train target ends {last_tr_target_end.date()} >= test_start {test_start_dt.date()}"
        )

        X_tr, y_tr = X_arr[train_indices], y_arr[train_indices]
        X_te, y_te = X_arr[test_start:test_end], y_arr[test_start:test_end]
        if len(np.unique(y_tr)) < 2:
            continue

        fold_num += 1

        # 1. Baseline A: VIX-Only Logistic Regression
        sc_vix = StandardScaler()
        lr_vix = LogisticRegression(C=1.0, solver="lbfgs")
        lr_vix.fit(sc_vix.fit_transform(X_tr[:, [vix_col_idx]]), y_tr)
        p_vix = lr_vix.predict_proba(sc_vix.transform(X_te[:, [vix_col_idx]]))[:, 1]

        # 1b. Diagnostic Baseline: Trailing 20D Realized-Vol Logistic Regression
        sc_rvol = StandardScaler()
        lr_rvol = LogisticRegression(C=1.0, solver="lbfgs")
        lr_rvol.fit(sc_rvol.fit_transform(X_tr[:, [vol20_col_idx]]), y_tr)
        p_rvol = lr_rvol.predict_proba(sc_rvol.transform(X_te[:, [vol20_col_idx]]))[:, 1]

        # 2. Baseline B: Strongly Regularized L2 Logistic (14 Macro-Risk Features)
        sc_all = StandardScaler()
        lr_all = LogisticRegression(C=0.05, max_iter=500, solver="lbfgs")
        lr_all.fit(sc_all.fit_transform(X_tr), y_tr)
        p_lr = lr_all.predict_proba(sc_all.transform(X_te))[:, 1]

        # 3. Challenger: Monotonic Regularized XGBoost (14 Macro-Risk Features)
        xgb_m = _fit_monotonic_xgb(X_tr, y_tr)
        p_xgb = np.clip(xgb_m.predict_proba(X_te)[:, 1], 1e-4, 1.0 - 1e-4)

        # 4. Hybrid Quant Ensemble (50% Linear L2 + 50% Non-Linear Monotonic XGBoost)
        p_ens = 0.50 * p_lr + 0.50 * p_xgb

        oos_indices.extend(range(test_start, test_end))
        probs_vix.extend(p_vix.tolist())
        probs_rvol.extend(p_rvol.tolist())
        probs_lr.extend(p_lr.tolist())
        probs_xgb.extend(p_xgb.tolist())
        probs_ens.extend(p_ens.tolist())

        fold_auc = round(float(roc_auc_score(y_te, p_xgb)), 3) if len(np.unique(y_te)) == 2 else np.nan
        fold_ens_auc = round(float(roc_auc_score(y_te, p_ens)), 3) if len(np.unique(y_te)) == 2 else np.nan
        fold_rows.append(
            {
                "Fold": fold_num,
                "Test_Start": test_start_dt.strftime("%Y-%m-%d"),
                "Test_End": dates_mat[test_end - 1].strftime("%Y-%m-%d"),
                "Train_Rows": int(len(train_indices)),
                "Last_Train_TargetEnd": last_tr_target_end.strftime("%Y-%m-%d"),
                "Purge_Gap": horizon_days,
                "Test_Rows": int(len(y_te)),
                "Actual_Turmoil_Pct": round(float(np.mean(y_te) * 100.0), 1),
                "XGB_OOS_AUC": fold_auc,
                "Ensemble_OOS_AUC": fold_ens_auc,
            }
        )

    y_oos = y_arr[oos_indices]
    p_vix_arr = np.asarray(probs_vix, dtype=np.float64)
    p_rvol_arr = np.asarray(probs_rvol, dtype=np.float64)
    p_lr_arr = np.asarray(probs_lr, dtype=np.float64)
    p_xgb_arr = np.asarray(probs_xgb, dtype=np.float64)
    p_ens_arr = np.asarray(probs_ens, dtype=np.float64)
    oos_dates = dates_mat[oos_indices]
    base_rate_oos = float(np.mean(y_oos))
    eff_oos_samples = round(len(y_oos) / float(horizon_days), 1)

    def _eval_model(name: str, probs: np.ndarray, thresh: float = 0.45) -> dict[str, Any]:
        preds = (probs >= thresh).astype(int)
        return {
            "Model": name,
            "OOS_ROC_AUC": round(float(roc_auc_score(y_oos, probs)), 4),
            "OOS_PR_AUC": round(float(average_precision_score(y_oos, probs)), 4),
            "OOS_Brier_Score": round(float(brier_score_loss(y_oos, probs)), 4),
            "OOS_LogLoss": round(float(log_loss(y_oos, np.clip(probs, 1e-5, 1.0 - 1e-5))), 4),
            "Precision_At45": round(float(precision_score(y_oos, preds, zero_division=0)), 3),
            "Recall_At45": round(float(recall_score(y_oos, preds, zero_division=0)), 3),
            "F1_At45": round(float(f1_score(y_oos, preds, zero_division=0)), 3),
        }

    benchmark_df = pd.DataFrame(
        [
            _eval_model("Hybrid Ensemble (50% L2 + 50% Monotonic XGB)", p_ens_arr),
            _eval_model("Monotonic XGBoost (14 Macro-Risk Features)", p_xgb_arr),
            _eval_model("Regularized L2 Logistic (14 Macro-Risk Features)", p_lr_arr),
            _eval_model("VIX-Only Logistic Baseline (1 Feature)", p_vix_arr),
        ]
    ).sort_values("OOS_ROC_AUC", ascending=False).reset_index(drop=True)

    rvol_roc_auc = round(float(roc_auc_score(y_oos, p_rvol_arr)), 4)
    rvol_brier = round(float(brier_score_loss(y_oos, p_rvol_arr)), 4)

    # 5-Bucket Probability Calibration Audit on BOTH Monotonic XGBoost & Live Hybrid Ensemble
    calibration_df, xgb_cal_mono = _build_calibration_table(p_xgb_arr, y_oos)
    ensemble_calibration_df, ens_cal_mono = _build_calibration_table(p_ens_arr, y_oos)

    # --- PRODUCTION MODELS (ALL MATURED LABELS <= T - H) + LIVE FORECAST & VERIFIED TREESHAP ---
    prod_xgb = _fit_monotonic_xgb(X_arr, y_arr)
    prod_sc = StandardScaler()
    prod_lr = LogisticRegression(C=0.05, max_iter=500, solver="lbfgs")
    prod_lr.fit(prod_sc.fit_transform(X_arr), y_arr)

    live_X_arr = X_df.iloc[[-1]].to_numpy(dtype=np.float64)
    live_xgb_p = float(prod_xgb.predict_proba(live_X_arr)[0, 1])
    live_lr_p = float(prod_lr.predict_proba(prod_sc.transform(live_X_arr))[0, 1])
    live_ens_p = 0.50 * live_lr_p + 0.50 * live_xgb_p

    live_xgb_pct = round(live_xgb_p * 100.0, 1)
    live_ens_pct = round(live_ens_p * 100.0, 1)
    live_date_str = X_df.index[-1].strftime("%Y-%m-%d")

    # Exact TreeSHAP (Global in-sample production fit + Live Local Waterfall with verified bias additivity)
    shap_mat_all, _ = _compute_exact_treeshap(prod_xgb, X_arr)
    shap_live_vec, shap_live_bias = _compute_exact_treeshap(prod_xgb, live_X_arr)
    shap_live_1d = shap_live_vec[0]
    shap_live_sum = float(np.sum(shap_live_1d))

    # SR 11-7 Exact TreeSHAP Additivity Proof: sigmoid(bias + sum(SHAP_j)) MUST match live_xgb_p
    reconstructed_prob = float(1.0 / (1.0 + np.exp(-(shap_live_bias + shap_live_sum))))
    treeshap_additivity_err = abs(reconstructed_prob - live_xgb_p)
    assert treeshap_additivity_err < 1e-4, (
        f"TreeSHAP additivity failure: sigmoid({shap_live_bias:.4f} + {shap_live_sum:.4f}) = "
        f"{reconstructed_prob:.6f} vs XGB prob {live_xgb_p:.6f}"
    )

    mean_abs_shap = np.mean(np.abs(shap_mat_all), axis=0)
    total_abs_shap = max(float(np.sum(mean_abs_shap)), 1e-8)

    global_shap_rows: list[dict[str, Any]] = []
    local_shap_rows: list[dict[str, Any]] = []
    today_vals = X_df.iloc[-1]

    for j, col in enumerate(FEATURE_COLS):
        corr_dir = float(np.corrcoef(X_arr[:, j], shap_mat_all[:, j])[0, 1]) if np.std(shap_mat_all[:, j]) > 1e-9 else 0.0
        direction = "Higher Value -> Higher Turmoil" if corr_dir >= 0 else "Lower Value -> Higher Turmoil"
        mono_tag = {1: "+1 (Monotonic Up)", -1: "-1 (Monotonic Down)", 0: "0 (Free Non-Linear)"}[MONOTONE_TUPLE[j]]

        global_shap_rows.append(
            {
                "Feature": col,
                "Label": FEATURE_LABELS[col],
                "Constraint": mono_tag,
                "Mean_Abs_SHAP": round(float(mean_abs_shap[j]), 4),
                "Importance_Share_Pct": round(float((mean_abs_shap[j] / total_abs_shap) * 100.0), 1),
                "Risk_Direction": direction,
            }
        )

        sv = float(shap_live_1d[j])
        local_shap_rows.append(
            {
                "Feature": col,
                "Label": FEATURE_LABELS[col],
                "Today_Value": round(float(today_vals[col]), 2),
                "Local_SHAP_LogOdds": round(sv, 4),
                "Risk_Push": "Pushes Risk UP (+)" if sv > 0.005 else ("Pushes Risk DOWN (-)" if sv < -0.005 else "Neutral"),
            }
        )

    global_shap_df = pd.DataFrame(global_shap_rows).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
    local_shap_df = (
        pd.DataFrame(local_shap_rows)
        .assign(_abs=lambda d: d["Local_SHAP_LogOdds"].abs())
        .sort_values("_abs", ascending=False)
        .drop(columns=["_abs"])
        .reset_index(drop=True)
    )

    oos_timeline_df = pd.DataFrame(
        {
            "TradeDate": oos_dates.strftime("%Y-%m-%d"),
            "Global_Index_100": meta_mat.loc[oos_dates, "Global_Index_100"].values,
            "VIX_Level": meta_mat.loc[oos_dates, "VIX_Level"].values,
            "Actual_Turmoil": y_oos,
            "Ensemble_Turmoil_Prob_Pct": np.round(p_ens_arr * 100.0, 1),
            "XGB_Turmoil_Prob_Pct": np.round(p_xgb_arr * 100.0, 1),
            "Logistic_Turmoil_Prob_Pct": np.round(p_lr_arr * 100.0, 1),
            "VIX_Baseline_Prob_Pct": np.round(p_vix_arr * 100.0, 1),
        }
    )

    if live_ens_pct >= 55.0:
        live_alert = "RED: High Forward Turmoil Risk"
    elif live_ens_pct >= 35.0:
        live_alert = "AMBER: Elevated Forward Turmoil Caution"
    else:
        live_alert = "GREEN: Low Forward Turmoil Risk"

    xgb_row = benchmark_df[benchmark_df["Model"].str.startswith("Monotonic XGBoost")].iloc[0]
    ens_row = benchmark_df[benchmark_df["Model"].str.startswith("Hybrid Ensemble")].iloc[0]
    vix_row = benchmark_df[benchmark_df["Model"].str.startswith("VIX-Only")].iloc[0]
    winner_name = str(benchmark_df.iloc[0]["Model"])
    ens_edge_vs_vix = round(float(ens_row["OOS_ROC_AUC"] - vix_row["OOS_ROC_AUC"]), 4)

    top_pos_push = local_shap_df[local_shap_df["Local_SHAP_LogOdds"] > 0].head(2)
    top_neg_pull = local_shap_df[local_shap_df["Local_SHAP_LogOdds"] < 0].head(2)
    up_txt = ", ".join(f"{r['Label']} ({r['Today_Value']}, {r['Local_SHAP_LogOdds']:+.3f})" for _, r in top_pos_push.iterrows()) or "None"
    dn_txt = ", ".join(f"{r['Label']} ({r['Today_Value']}, {r['Local_SHAP_LogOdds']:+.3f})" for _, r in top_neg_pull.iterrows()) or "None"

    cal_phrase = "monotonic across reliability buckets" if ens_cal_mono else "partially non-monotonic across tail buckets"

    live_snapshot = {
        "horizon_days": horizon_days,
        "as_of_date": live_date_str,
        "live_xgb_prob_pct": live_xgb_pct,
        "live_ensemble_prob_pct": live_ens_pct,
        "live_turmoil_prob_pct": live_ens_pct,
        "live_alert": live_alert,
        "oos_period": f"{oos_dates[0].strftime('%Y-%m-%d')} -> {oos_dates[-1].strftime('%Y-%m-%d')}",
        "oos_days": int(len(y_oos)),
        "effective_oos_samples": eff_oos_samples,
        "oos_base_rate_pct": round(base_rate_oos * 100.0, 1),
        "ens_oos_roc_auc": float(ens_row["OOS_ROC_AUC"]),
        "ens_oos_brier": float(ens_row["OOS_Brier_Score"]),
        "xgb_oos_roc_auc": float(xgb_row["OOS_ROC_AUC"]),
        "xgb_oos_pr_auc": float(xgb_row["OOS_PR_AUC"]),
        "xgb_oos_brier": float(xgb_row["OOS_Brier_Score"]),
        "vix_oos_roc_auc": float(vix_row["OOS_ROC_AUC"]),
        "trailing_vol_oos_roc_auc": rvol_roc_auc,
        "trailing_vol_oos_brier": rvol_brier,
        "ens_edge_vs_vix": ens_edge_vs_vix,
        "oos_winner": winner_name,
        "top_global_shap_feature": f"{global_shap_df.iloc[0]['Label']} ({global_shap_df.iloc[0]['Importance_Share_Pct']}%)",
        "live_shap_base_logodds": round(shap_live_bias, 4),
        "live_shap_sum_logodds": round(shap_live_sum, 4),
        "treeshap_additivity_err": round(treeshap_additivity_err, 6),
        "ens_calibration_monotonic": ens_cal_mono,
        "xgb_calibration_monotonic": xgb_cal_mono,
        "purge_date_assertion_passed": True,
    }

    notes = {
        "finance_context": (
            f"Explainable Cross-Asset Risk Attribution Overlay ({horizon_days}-day horizon): Options-implied VIX already prices "
            f"most near-term equity stress, so this model benchmarks whether cross-asset rate velocities and dispersion add "
            f"incremental lift and transparent TreeSHAP attribution (end-of-day data cannot foresee unpriced overnight exogenous shocks)."
        ),
        "ds_methodology": (
            f"Timestamp-Purged Expanding Walk-Forward Validation ({fold_num} folds, {len(y_oos):,} daily rows / "
            f"~{eff_oos_samples:.0f} effective non-overlapping {horizon_days}D windows from {oos_start_year}-Latest; "
            f"every fold asserts max train Target_End_Date < Test_Start_Date). Uses 14 causal cross-asset features "
            f"(dropping US10Y_Level; VIX_Level kept as mean-reverting fear gauge alongside VIX_Z252), domain-monotonic "
            f"XGBoost (max_depth=2, lambda=12), and exact TreeSHAP (verified bias + sum = log-odds; err={treeshap_additivity_err:.2e}). "
            f"Disclosure: v2 architecture reflects development-era refinement after v1 OOS diagnostics; global SHAP is descriptive in-sample."
        ),
        "key_insight": (
            f"Live {horizon_days}D Global Turmoil Forecast ({live_date_str}): Hybrid Ensemble = {live_ens_pct}% "
            f"(Monotonic XGB = {live_xgb_pct}%, Base Log-Odds = {shap_live_bias:+.3f}) -> [{live_alert}] "
            f"(OOS Base Rate = {live_snapshot['oos_base_rate_pct']}%). Purged Benchmark: Hybrid Ensemble ROC-AUC = "
            f"{ens_row['OOS_ROC_AUC']:.4f} (Brier {ens_row['OOS_Brier_Score']:.4f}), Monotonic XGB = "
            f"{xgb_row['OOS_ROC_AUC']:.4f} (Brier {xgb_row['OOS_Brier_Score']:.4f}) vs. VIX-Only {vix_row['OOS_ROC_AUC']:.4f} "
            f"and Trailing 20D Realized-Vol {rvol_roc_auc:.4f} (Brier {rvol_brier:.4f}). Live TreeSHAP Pushers UP: "
            f"{up_txt} | Cooling Pullers DOWN: {dn_txt}."
        ),
        "graph_summary": (
            f"Purged {horizon_days}D Risk Attribution ({live_snapshot['oos_period']}, ~{eff_oos_samples:.0f} "
            f"effective non-overlapping windows) is empirically {cal_phrase}; #1 TreeSHAP driver is "
            f"{live_snapshot['top_global_shap_feature']}. Note: End-of-day risk models measure priced regime stress and cannot foresee sudden unpriced overnight shocks."
        ),
        "table_summary": (
            f"4-Model Timestamp-Purged Benchmark ({len(y_oos):,} daily rows, {horizon_days}D embargo, ~{eff_oos_samples:.0f} "
            f"effective windows; development-era validation) comparing Hybrid Ensemble, Monotonic XGB, L2 Logistic & VIX-Only."
        ),
    }

    return {
        "live_snapshot": live_snapshot,
        "benchmark_df": benchmark_df,
        "calibration_df": calibration_df,
        "ensemble_calibration_df": ensemble_calibration_df,
        "folds_df": pd.DataFrame(fold_rows),
        "global_shap_df": global_shap_df,
        "local_shap_df": local_shap_df,
        "oos_timeline_df": oos_timeline_df,
        "notes": notes,
    }


# =============================================================================
# 5. STANDALONE TERMINAL VERIFICATION BLOCK (5D & 20D HORIZONS)
# =============================================================================
if __name__ == "__main__":
    print("=" * 120)
    print("PHASE B — MODEL 6 OF 9 [SR 11-7 REMEDIATED] — STANDALONE TERMINAL AUDIT (5D & 20D)")
    print("=" * 120)

    for hz in (5, 20):
        res = run_xgboost_turmoil_classifier(horizon_days=hz, oos_start_year=2020, retrain_step_days=126)
        ls = res["live_snapshot"]

        print(f"\n{'#' * 120}")
        print(
            f"HORIZON = {hz} TRADING DAYS | LIVE FORECAST ({ls['as_of_date']}): "
            f"Ensemble={ls['live_ensemble_prob_pct']}% | Monotonic XGB={ls['live_xgb_prob_pct']}% "
            f"-> [{ls['live_alert']}] (OOS Base Rate: {ls['oos_base_rate_pct']}%)"
        )
        print(
            f"SR 11-7 PROOFS: Date-Purge Assertion={ls['purge_date_assertion_passed']} | "
            f"Eff. Non-Overlapping N~={ls['effective_oos_samples']} | "
            f"TreeSHAP Additivity Err={ls['treeshap_additivity_err']:.2e} (Base={ls['live_shap_base_logodds']:+.4f}) | "
            f"Trailing-Vol Baseline AUC={ls['trailing_vol_oos_roc_auc']:.4f} (Brier {ls['trailing_vol_oos_brier']:.4f})"
        )
        print(f"{'#' * 120}")

        print(f"\n1. TIMESTAMP-PURGED 4-MODEL BENCHMARK ({ls['oos_period']} | N={ls['oos_days']:,} | Purge={hz}d):")
        print(res["benchmark_df"].to_string(index=False))

        print(f"\n2. PROBABILITY CALIBRATION AUDIT — LIVE HYBRID ENSEMBLE ({hz}D, Monotonic={ls['ens_calibration_monotonic']}):")
        print(res["ensemble_calibration_df"].to_string(index=False))

        print(f"\n3. TOP 6 GLOBAL TREESHAP DRIVERS (DESCRIPTIVE IN-SAMPLE PRODUCTION FIT, {hz}D):")
        print(res["global_shap_df"].head(6).to_string(index=False))

        print(f"\n4. LIVE LOCAL TREESHAP WATERFALL ({ls['as_of_date']} | Base Log-Odds = {ls['live_shap_base_logodds']:+.4f}):")
        print(res["local_shap_df"].head(6).to_string(index=False))

    print("\n" + "=" * 120)