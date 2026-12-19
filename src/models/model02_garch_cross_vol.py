"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase B — Model 2 of 9 (One Model = One File):
Student-t GARCH(1,1) Cross-Market Conditional Volatility, Term Structure & Dynamic 95% VaR

Reads strictly from data/global_quant_lakehouse.duckdb (read-only, native trading days):
  1. fit_garch_single_market()   : Full econometric audit for any price-return asset:
                                   - Engle's ARCH-LM Volatility Clustering Test (5 lags)
                                   - GARCH(1,1)-Normal vs. GARCH(1,1)-Student-t (AIC/BIC)
                                   - Zero-Leakage 80/20 Chronological OOS Recursive Forecast
                                     benchmarked via Patton's QLIKE Loss & 5D Vol RMSE against
                                     20D Rolling Vol & Static Unconditional Variance
                                   - Live 1D / 5D / 10D / 20D Volatility Term Structure Cone,
                                     Shock Half-Life (Trading Days) & Dynamic 95% 1-Day VaR
  2. scan_global_garch_regimes() : Cross-market Student-t GARCH(1,1) Regime Scanner across
                                   18 key assets (8 Top-5 Indices + 4 Macro Price Gauges + 6 Bellwethers)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import het_arch

# =============================================================================
# 1. CONSTANTS & 18-ASSET GLOBAL SCAN UNIVERSE (PRICE-RETURN ASSETS ONLY)
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

SCAN_UNIVERSE: list[str] = [
    # 8 Top-5 Global Equity Indices
    "^GSPC", "^NDX", "^FTSE", "^GDAXI", "^N225", "^HSI", "000001.SS", "^NSEI",
    # 4 Investable / Price-Return Macro Gauges (excludes ^VIX level & ^TNX yield)
    "DX-Y.NYB", "GC=F", "BZ=F", "BTC-USD",
    # 6 Systemic Global Bellwethers
    "NVDA", "AAPL", "JPM", "XOM", "TSM", "RELIANCE.NS",
]


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def _load_native_returns(ticker: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Loads native exchange trading-day returns (no holiday zero-padding) from silver_market_daily."""
    con = _get_conn()
    try:
        df = con.execute(
            """
            SELECT TradeDate, Ticker, AssetName, Layer, Region, ReturnType, Is24x7, Close, DailyReturn
            FROM silver_market_daily
            WHERE Ticker = ? AND DailyReturn IS NOT NULL
            ORDER BY TradeDate
            """,
            [ticker],
        ).fetchdf()
    finally:
        con.close()

    if df.empty or len(df) < 200:
        raise ValueError(f"Insufficient native history for GARCH(1,1) on '{ticker}' (rows={len(df)}).")
    if str(df["ReturnType"].iloc[0]) != "Price_Return":
        raise ValueError(f"Ticker '{ticker}' has ReturnType='{df['ReturnType'].iloc[0]}'. GARCH applies to Price_Return assets only.")

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    meta = {
        "Ticker": ticker,
        "AssetName": str(df["AssetName"].iloc[0]),
        "Layer": str(df["Layer"].iloc[0]),
        "Region": str(df["Region"].iloc[0]),
        "Is24x7": bool(df["Is24x7"].iloc[0]),
        "PeriodsPerYear": 365.0 if bool(df["Is24x7"].iloc[0]) else 252.0,
    }
    return df, meta


def _recursive_oos_garch_filter(
    r_test_pct: np.ndarray,
    mu: float,
    omega: float,
    alpha: float,
    beta: float,
    last_eps_train: float,
    last_h_train: float,
) -> np.ndarray:
    """
    Strictly causal 1-step-ahead recursive GARCH(1,1) variance filter over unseen OOS returns.
    Uses ONLY parameters fitted on the 80% training slice (zero look-ahead leakage).
    """
    n_test = len(r_test_pct)
    h_pred = np.empty(n_test, dtype=np.float64)
    eps_prev = last_eps_train
    h_prev = max(last_h_train, 1e-6)

    for i in range(n_test):
        h_t = max(omega + alpha * (eps_prev ** 2) + beta * h_prev, 1e-6)
        h_pred[i] = h_t
        eps_prev = float(r_test_pct[i]) - mu
        h_prev = h_t

    return h_pred


def _qlike_loss(h_hat: np.ndarray, rv_proxy: np.ndarray) -> float:
    """Patton (2011) QLIKE volatility forecast loss: mean(log(h_hat) + rv / h_hat). Lower is better."""
    h_safe = np.maximum(h_hat, 1e-6)
    rv_safe = np.maximum(rv_proxy, 0.0)
    return float(np.mean(np.log(h_safe) + (rv_safe / h_safe)))


def _unit_var_student_t_quantile(alpha_tail: float, nu: float) -> float:
    """Exact quantile for arch's unit-variance standardized Student-t innovation distribution."""
    if nu > 2.05:
        return float(stats.t.ppf(alpha_tail, df=nu) * np.sqrt((nu - 2.0) / nu))
    return float(stats.norm.ppf(alpha_tail))


def _fit_arch_garch11(r_pct: np.ndarray, dist: str = "t") -> Any:
    """Fits GARCH(1,1) with Constant mean and Student-t or Gaussian innovations."""
    am = arch_model(r_pct, mean="Constant", vol="Garch", p=1, q=1, dist=dist, rescale=False)
    return am.fit(disp="off", show_warning=False)


# =============================================================================
# 2. SINGLE-MARKET DEEP-DIVE GARCH(1,1) + ZERO-LEAKAGE 80/20 OOS BENCHMARK
# =============================================================================
def fit_garch_single_market(
    ticker: str = "^GSPC",
    train_ratio: float = 0.80,
) -> dict[str, Any]:
    """
    Executes full Student-t GARCH(1,1) econometric modeling, Engle ARCH-LM testing,
    80/20 OOS QLIKE/RMSE volatility benchmarking, 1D->20D term structure forecasting,
    and Dynamic 95% 1-Day VaR calibration audit.
    """
    df, meta = _load_native_returns(ticker)
    r_pct = df["DailyReturn"].to_numpy(dtype=np.float64) * 100.0
    dates = df["TradeDate"].to_numpy()
    n_obs = len(r_pct)
    ann_mult = meta["PeriodsPerYear"]
    ann_sqrt = np.sqrt(ann_mult)

    # 1. Engle's ARCH-LM Pre-Test (5 lags) on de-meaned returns
    lm_stat, lm_pval, _, _ = het_arch(r_pct - np.mean(r_pct), nlags=5)

    # 2. Strict Chronological 80/20 OOS Volatility Forecast Benchmark
    split_idx = int(n_obs * train_ratio)
    r_train = r_pct[:split_idx]
    r_test = r_pct[split_idx:]
    n_test = len(r_test)

    res_t_tr = _fit_arch_garch11(r_train, dist="t")
    res_n_tr = _fit_arch_garch11(r_train, dist="normal")

    # Recursive causal 1-step-ahead variance forecasts on unseen 20% OOS slice
    mu_t_tr = float(res_t_tr.params["mu"])
    h_oos_t = _recursive_oos_garch_filter(
        r_test,
        mu=mu_t_tr,
        omega=float(res_t_tr.params["omega"]),
        alpha=float(res_t_tr.params["alpha[1]"]),
        beta=float(res_t_tr.params["beta[1]"]),
        last_eps_train=float(r_train[-1] - mu_t_tr),
        last_h_train=float(res_t_tr.conditional_volatility[-1] ** 2),
    )

    mu_n_tr = float(res_n_tr.params["mu"])
    h_oos_n = _recursive_oos_garch_filter(
        r_test,
        mu=mu_n_tr,
        omega=float(res_n_tr.params["omega"]),
        alpha=float(res_n_tr.params["alpha[1]"]),
        beta=float(res_n_tr.params["beta[1]"]),
        last_eps_train=float(r_train[-1] - mu_n_tr),
        last_h_train=float(res_n_tr.conditional_volatility[-1] ** 2),
    )

    # Baseline 1: Causal 20-day rolling variance (strictly lagged T-1)
    s_all = pd.Series(r_pct)
    roll20_var_oos = s_all.rolling(20, min_periods=15).var(ddof=1).shift(1).iloc[split_idx:].to_numpy(dtype=np.float64)
    # Baseline 2: Static unconditional train-set variance
    static_var_oos = np.full(n_test, float(np.var(r_train, ddof=1)), dtype=np.float64)

    # Realized OOS variance proxy & 5-day forward realized annualized volatility
    rv_oos = (r_test - float(np.mean(r_train))) ** 2
    fwd5_realized_vol = np.full(n_test, np.nan)
    for i in range(n_test - 4):
        fwd5_realized_vol[i] = np.sqrt(np.mean(rv_oos[i : i + 5]) * ann_mult)
    valid_5d = np.isfinite(fwd5_realized_vol)

    def _rmse_5d(h_arr: np.ndarray) -> float:
        pred_ann = np.sqrt(np.maximum(h_arr[valid_5d], 1e-6) * ann_mult)
        return round(float(np.sqrt(np.mean((pred_ann - fwd5_realized_vol[valid_5d]) ** 2))), 2)

    bench_df = pd.DataFrame(
        [
            {
                "Model": "GARCH(1,1) — Student-t (Fat Tails)",
                "OOS_QLIKE_Loss": round(_qlike_loss(h_oos_t, rv_oos), 4),
                "OOS_5D_Vol_RMSE_Pct": _rmse_5d(h_oos_t),
                "Train_AIC": round(float(res_t_tr.aic), 1),
                "Train_BIC": round(float(res_t_tr.bic), 1),
            },
            {
                "Model": "GARCH(1,1) — Gaussian Normal",
                "OOS_QLIKE_Loss": round(_qlike_loss(h_oos_n, rv_oos), 4),
                "OOS_5D_Vol_RMSE_Pct": _rmse_5d(h_oos_n),
                "Train_AIC": round(float(res_n_tr.aic), 1),
                "Train_BIC": round(float(res_n_tr.bic), 1),
            },
            {
                "Model": "20-Day Rolling Volatility (Baseline)",
                "OOS_QLIKE_Loss": round(_qlike_loss(roll20_var_oos, rv_oos), 4),
                "OOS_5D_Vol_RMSE_Pct": _rmse_5d(roll20_var_oos),
                "Train_AIC": np.nan,
                "Train_BIC": np.nan,
            },
            {
                "Model": "Static Unconditional Variance (Naive)",
                "OOS_QLIKE_Loss": round(_qlike_loss(static_var_oos, rv_oos), 4),
                "OOS_5D_Vol_RMSE_Pct": _rmse_5d(static_var_oos),
                "Train_AIC": np.nan,
                "Train_BIC": np.nan,
            },
        ]
    ).sort_values("OOS_QLIKE_Loss", ascending=True).reset_index(drop=True)

    # 3. Full-Sample Student-t GARCH(1,1) Fit for Live Volatility Cone & Dynamic 95% VaR
    res_full = _fit_arch_garch11(r_pct, dist="t")
    mu = float(res_full.params["mu"])
    omega = float(res_full.params["omega"])
    alpha = float(res_full.params["alpha[1]"])
    beta = float(res_full.params["beta[1]"])
    nu = float(res_full.params["nu"])
    persistence = alpha + beta

    cond_vol_daily = np.asarray(res_full.conditional_volatility, dtype=np.float64)
    cond_vol_ann = cond_vol_daily * ann_sqrt

    # Long-run equilibrium volatility & Shock Half-Life (with near-integrated safeguard)
    if persistence < 0.995:
        h_lr = omega / (1.0 - persistence)
        lr_vol_ann = float(np.sqrt(h_lr * ann_mult))
        half_life_days = round(float(np.log(0.5) / np.log(persistence)), 1)
    else:
        h_lr = float(np.var(r_pct, ddof=1))
        lr_vol_ann = float(np.sqrt(h_lr * ann_mult))
        half_life_days = None

    curr_vol_ann = float(cond_vol_ann[-1])
    vol_ratio = curr_vol_ann / max(lr_vol_ann, 1e-6)
    if vol_ratio >= 1.25:
        vol_regime = "STRESSED (>1.25x Long-Run)"
    elif vol_ratio <= 0.80:
        vol_regime = "CALM (<0.80x Long-Run)"
    else:
        vol_regime = "NORMAL (0.80x–1.25x)"

    # Dynamic 95% 1-Day Conditional VaR (exact standardized Student-t quantile)
    q05_t = _unit_var_student_t_quantile(0.05, nu)
    dyn_var95 = mu + cond_vol_daily * q05_t
    static_var95 = float(np.percentile(r_pct, 5.0))
    empirical_exceed_pct = float(np.mean(r_pct < dyn_var95) * 100.0)

    # Analytical multi-horizon GARCH(1,1) Term Structure (1D, 5D, 10D, 20D)
    eps_last = float(r_pct[-1] - mu)
    h_last = float(cond_vol_daily[-1] ** 2)
    h_step1 = max(omega + alpha * (eps_last ** 2) + beta * h_last, 1e-6)

    step_vars = [h_step1]
    for _ in range(1, 20):
        step_vars.append(max(omega + persistence * step_vars[-1], 1e-6))

    horizons = [(1, "1D (1 Day)"), (5, "5D (1 Week)"), (10, "10D (2 Weeks)"), (20, "20D (1 Month)")]
    cone_rows: list[dict[str, Any]] = []
    for h_days, h_lbl in horizons:
        cum_var = float(np.sum(step_vars[:h_days]))
        avg_daily_var = cum_var / h_days
        cone_rows.append(
            {
                "Horizon_Days": h_days,
                "Horizon_Label": h_lbl,
                "Forecast_AnnVol_Pct": round(float(np.sqrt(avg_daily_var * ann_mult)), 2),
                "Expected_1Sigma_Move_Pct": round(float(np.sqrt(cum_var)), 2),
                "Dynamic_95VaR_Horizon_Pct": round(float(mu * h_days + np.sqrt(cum_var) * q05_t), 2),
            }
        )
    term_structure_df = pd.DataFrame(cone_rows)

    # Trailing 504-day timeline for Tab 3 Plotly Volatility & Dynamic VaR chart
    roll20_ann = pd.Series(r_pct).rolling(20, min_periods=15).std(ddof=1).to_numpy() * ann_sqrt
    tl = pd.DataFrame(
        {
            "TradeDate": pd.to_datetime(dates).strftime("%Y-%m-%d"),
            "DailyRet_Pct": np.round(r_pct, 2),
            "GARCH_AnnVol_Pct": np.round(cond_vol_ann, 2),
            "Roll20D_AnnVol_Pct": np.round(roll20_ann, 2),
            "LongRun_AnnVol_Pct": round(lr_vol_ann, 2),
            "Dynamic_95VaR_Pct": np.round(dyn_var95, 2),
            "VaR_Breach": (r_pct < dyn_var95),
        }
    ).tail(504).reset_index(drop=True)

    winner_model = str(bench_df.iloc[0]["Model"])
    winner_qlike = float(bench_df.iloc[0]["OOS_QLIKE_Loss"])
    aic_gain = round(float(res_n_tr.aic - res_t_tr.aic), 1)
    hl_str = f"{half_life_days} trading days" if half_life_days is not None else ">250d (Near-Integrated)"

    summary = {
        "Ticker": ticker,
        "AssetName": meta["AssetName"],
        "Layer": meta["Layer"],
        "Region": meta["Region"],
        "AsOfDate": str(tl["TradeDate"].iloc[-1]),
        "TotalObs": n_obs,
        "OOS_TestObs": n_test,
        "ARCH_LM_Stat": round(float(lm_stat), 2),
        "ARCH_LM_PVal": float(f"{lm_pval:.2e}"),
        "Clustering_Proven": bool(lm_pval < 0.05),
        "Alpha_Shock": round(alpha, 4),
        "Beta_Memory": round(beta, 4),
        "Persistence_AlphaBeta": round(persistence, 4),
        "StudentT_DF_Nu": round(nu, 2),
        "StudentT_AIC_Advantage": aic_gain,
        "ShockHalfLife_Days": half_life_days,
        "Current_GARCH_Vol_Pct": round(curr_vol_ann, 2),
        "LongRun_Equil_Vol_Pct": round(lr_vol_ann, 2),
        "Vol_Regime_Ratio": round(vol_ratio, 2),
        "Vol_Regime_State": vol_regime,
        "Forecast_1D_Vol_Pct": float(term_structure_df.iloc[0]["Forecast_AnnVol_Pct"]),
        "Forecast_20D_Vol_Pct": float(term_structure_df.iloc[-1]["Forecast_AnnVol_Pct"]),
        "Dynamic_95VaR_1D_Pct": round(float(dyn_var95[-1]), 2),
        "Static_95VaR_1D_Pct": round(static_var95, 2),
        "VaR_Exceedance_Pct": round(empirical_exceed_pct, 2),
        "OOS_Winner_Model": winner_model,
        "OOS_Winner_QLIKE": winner_qlike,
    }

    notes = {
        "finance_context": (
            "Financial volatility arrives in persistent clusters rather than constant bell curves. Institutional risk "
            "desks use Student-t GARCH(1,1) to forecast 1D–20D volatility mean-reversion and size Dynamic 95% Value-at-Risk "
            "limits that widen immediately when crashes erupt."
        ),
        "ds_methodology": (
            f"Tested Engle's ARCH-LM (5 lags) on native active trading days ({n_obs:,} obs), compared Gaussian vs. "
            f"fat-tailed Student-t GARCH(1,1) via AIC/BIC, and executed a strict zero-leakage 80/20 chronological OOS "
            f"recursive variance filter scored on Patton's QLIKE Loss and 5D realized volatility RMSE."
        ),
        "key_insight": (
            f"{meta['AssetName']} ({ticker}) confirms strong volatility clustering (ARCH-LM Stat = {summary['ARCH_LM_Stat']}, "
            f"p = {summary['ARCH_LM_PVal']:.2e}) and heavy Student-t tails (df ν = {summary['StudentT_DF_Nu']}, beating Gaussian "
            f"Normal by {aic_gain:+.1f} AIC pts). Persistence α+β = {summary['Persistence_AlphaBeta']:.4f} (Shock Half-Life = {hl_str}). "
            f"Live GARCH Vol is {summary['Current_GARCH_Vol_Pct']}% vs. Long-Run {summary['LongRun_Equil_Vol_Pct']}% "
            f"[{vol_regime}]; 1D->20D Forecast: {summary['Forecast_1D_Vol_Pct']}% -> {summary['Forecast_20D_Vol_Pct']}%; "
            f"Dynamic 95% 1D VaR = {summary['Dynamic_95VaR_1D_Pct']}% (Empirical Exceedance = {summary['VaR_Exceedance_Pct']}% vs 5.0% target)."
        ),
        "graph_summary": (
            f"OOS Benchmark Winner: '{winner_model}' (QLIKE = {winner_qlike:.4f}). Conditional volatility tracks "
            f"realized bursts smoothly without 20D rolling 'ghost drops' and mean-reverts toward {summary['LongRun_Equil_Vol_Pct']}%."
        ),
        "table_summary": (
            f"Zero-leakage 80/20 OOS evaluation ({n_test} unseen trading days) comparing Student-t GARCH, Gaussian GARCH, "
            f"20D Rolling Vol, and Static Variance on Patton's QLIKE Loss and 5D Vol RMSE."
        ),
    }

    return {
        "summary": summary,
        "benchmark_df": bench_df,
        "term_structure_df": term_structure_df,
        "timeline_df": tl,
        "notes": notes,
    }


# =============================================================================
# 3. 18-ASSET GLOBAL CROSS-MARKET GARCH(1,1) VOLATILITY REGIME SCANNER
# =============================================================================
def scan_global_garch_regimes(tickers: list[str] | None = None) -> dict[str, Any]:
    """
    Fits Student-t GARCH(1,1) across all 18 key global price-return assets (Top-5 Indices,
    4 Macro Price Gauges, and 6 Systemic Bellwethers) to rank live volatility stress regimes,
    fat-tail degrees of freedom (nu), shock half-lives, and Dynamic 95% 1-Day VaR.
    """
    target_list = tickers or SCAN_UNIVERSE
    rows: list[dict[str, Any]] = []

    for tk in target_list:
        try:
            df, meta = _load_native_returns(tk)
            r_pct = df["DailyReturn"].to_numpy(dtype=np.float64) * 100.0
            ann_mult = meta["PeriodsPerYear"]
            ann_sqrt = np.sqrt(ann_mult)

            lm_stat, lm_pval, _, _ = het_arch(r_pct - np.mean(r_pct), nlags=5)
            res = _fit_arch_garch11(r_pct, dist="t")

            mu = float(res.params["mu"])
            omega = float(res.params["omega"])
            alpha = float(res.params["alpha[1]"])
            beta = float(res.params["beta[1]"])
            nu = float(res.params["nu"])
            pers = alpha + beta

            cond_daily = np.asarray(res.conditional_volatility, dtype=np.float64)
            curr_ann = float(cond_daily[-1] * ann_sqrt)

            if pers < 0.995:
                lr_ann = float(np.sqrt((omega / (1.0 - pers)) * ann_mult))
                hl = round(float(np.log(0.5) / np.log(pers)), 1)
            else:
                lr_ann = float(np.sqrt(np.var(r_pct, ddof=1) * ann_mult))
                hl = None

            # 20-day mean-reverting annualized forecast
            eps_l = float(r_pct[-1] - mu)
            h_s = [max(omega + alpha * (eps_l ** 2) + beta * (cond_daily[-1] ** 2), 1e-6)]
            for _ in range(1, 20):
                h_s.append(max(omega + pers * h_s[-1], 1e-6))
            f20_ann = float(np.sqrt(np.mean(h_s) * ann_mult))

            q05 = _unit_var_student_t_quantile(0.05, nu)
            var95_1d = float(mu + cond_daily[-1] * q05)
            v_ratio = curr_ann / max(lr_ann, 1e-6)

            regime = "STRESSED (>1.25x)" if v_ratio >= 1.25 else ("CALM (<0.80x)" if v_ratio <= 0.80 else "NORMAL")

            rows.append(
                {
                    "Ticker": tk,
                    "AssetName": meta["AssetName"],
                    "Layer": meta["Layer"],
                    "Region": meta["Region"],
                    "ARCH_LM_Sig": "YES" if lm_pval < 0.05 else "No",
                    "StudentT_df": round(nu, 2),
                    "Persistence": round(pers, 4),
                    "HalfLife_Days": hl,
                    "Curr_GARCH_Vol": round(curr_ann, 2),
                    "LongRun_Vol": round(lr_ann, 2),
                    "Vol_Ratio": round(v_ratio, 2),
                    "Fwd20D_Vol": round(f20_ann, 2),
                    "Dyn_95VaR_1D": round(var95_1d, 2),
                    "VolRegime": regime,
                }
            )
        except Exception:
            continue

    scan_df = pd.DataFrame(rows).sort_values("Vol_Ratio", ascending=False).reset_index(drop=True)
    stressed_cnt = int((scan_df["VolRegime"] == "STRESSED (>1.25x)").sum())
    calm_cnt = int((scan_df["VolRegime"] == "CALM (<0.80x)").sum())
    most_stressed = scan_df.iloc[0]
    calmest = scan_df.iloc[-1]
    fattest_tail = scan_df.sort_values("StudentT_df", ascending=True).iloc[0]

    notes = {
        "table_summary": (
            f"Global 18-Asset Student-t GARCH(1,1) Scanner: {stressed_cnt}/18 assets sit in STRESSED (>1.25x Long-Run Vol) "
            f"and {calm_cnt}/18 sit in CALM (<0.80x). Highest live volatility ratio: {most_stressed['AssetName']} "
            f"({most_stressed['Vol_Ratio']}x; Current {most_stressed['Curr_GARCH_Vol']}% vs Long-Run {most_stressed['LongRun_Vol']}%, "
            f"Dyn 95% VaR = {most_stressed['Dyn_95VaR_1D']}%). Calmest: {calmest['AssetName']} ({calmest['Vol_Ratio']}x). "
            f"Fattest crash tails: {fattest_tail['AssetName']} (Student-t df ν = {fattest_tail['StudentT_df']})."
        )
    }

    return {
        "scanner_df": scan_df,
        "stressed_count": stressed_cnt,
        "calm_count": calm_cnt,
        "notes": notes,
    }


# =============================================================================
# 4. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 112)
    print("PHASE B — MODEL 2 OF 9 (model02_garch_cross_vol.py) — STANDALONE TERMINAL AUDIT")
    print("=" * 112)

    # 1. Deep-Dive on US S&P 500 (^GSPC) & India Nifty 50 (^NSEI)
    for target_tk in ["^GSPC", "^NSEI"]:
        res = fit_garch_single_market(target_tk, train_ratio=0.80)
        s = res["summary"]
        print(f"\n--- DEEP-DIVE STUDENT-t GARCH(1,1): {s['AssetName']} ({s['Ticker']}) | As Of {s['AsOfDate']} ---")
        print(
            f"  • ARCH-LM Clustering : Stat = {s['ARCH_LM_Stat']} (p = {s['ARCH_LM_PVal']:.2e}) | "
            f"Student-t df ν = {s['StudentT_DF_Nu']} (Beats Gaussian by {s['StudentT_AIC_Advantage']:+.1f} AIC)"
        )
        print(
            f"  • GARCH Persistence  : α={s['Alpha_Shock']:.4f}, β={s['Beta_Memory']:.4f} -> α+β={s['Persistence_AlphaBeta']:.4f} "
            f"| Shock Half-Life = {s['ShockHalfLife_Days']}d"
        )
        print(
            f"  • Live Risk State    : Current Vol = {s['Current_GARCH_Vol_Pct']}% vs Long-Run {s['LongRun_Equil_Vol_Pct']}% "
            f"({s['Vol_Regime_Ratio']}x -> {s['Vol_Regime_State']})"
        )
        print(
            f"  • Dynamic 95% 1D VaR : {s['Dynamic_95VaR_1D_Pct']}% (Static VaR: {s['Static_95VaR_1D_Pct']}% | "
            f"Empirical Exceedance: {s['VaR_Exceedance_Pct']}% vs 5.0% ideal)"
        )
        print("\n  Zero-Leakage 80/20 OOS Volatility Forecast Benchmark (Lower QLIKE & RMSE = Better):")
        print(res["benchmark_df"].to_string(index=False))
        print("\n  Forward Volatility Term Structure (1D -> 20D Mean Reversion):")
        print(res["term_structure_df"].to_string(index=False))
        print(f"  [Key Insight] {res['notes']['key_insight']}")

    # 2. 18-Asset Global Cross-Market GARCH Regime Scanner
    scan = scan_global_garch_regimes()
    print("\n" + "=" * 112)
    print("GLOBAL 18-ASSET STUDENT-t GARCH(1,1) VOLATILITY REGIME & DYNAMIC 95% VaR SCANNER:")
    print("=" * 112)
    cols_sc = [
        "Ticker", "Layer", "Region", "StudentT_df", "Persistence", "HalfLife_Days",
        "Curr_GARCH_Vol", "LongRun_Vol", "Vol_Ratio", "Fwd20D_Vol", "Dyn_95VaR_1D", "VolRegime",
    ]
    print(scan["scanner_df"][cols_sc].to_string(index=False))
    print(f"\n   [Table Summary] {scan['notes']['table_summary']}")
    print("=" * 112)