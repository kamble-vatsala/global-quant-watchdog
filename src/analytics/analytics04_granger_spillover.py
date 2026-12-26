"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase A — Analytics Module 4 of 7 (One Analytics = One File):
T-1 Clock-Aligned Granger Causality, Lead-Lag Spillover & Net Transmitter/Receiver Engine

Reads strictly from data/global_quant_lakehouse.duckdb (read-only):
  1. audit_stationarity_adf()            : Augmented Dickey-Fuller pre-test proving daily returns are I(0) stationary
  2. compute_clock_aligned_transmission(): Zero-leakage immediate next-session causal regression (HC3 robust SEs)
                                           respecting exact CloseUTC_Hour (East(T)->West(T), West(T-1)->East(T))
  3. compute_granger_spillover_matrix()  : Exact Restricted-vs-Unrestricted Multi-Lag Granger F-Tests (Lags 1..3)
                                           across all 56 directed Top-5 market pairs + Net Transmitter/Receiver Index
  4. compute_india_overnight_drivers()   : Ranks strict T-1 global equity, macro & sector shock drivers of Nifty 50 (^NSEI)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.stattools import adfuller

# =============================================================================
# 1. CONSTANTS & DB HELPER
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

CORE_INDICES = ["^GSPC", "^NDX", "^FTSE", "^GDAXI", "^N225", "^HSI", "000001.SS", "^NSEI"]

SHORT_NAMES: dict[str, str] = {
    "^GSPC": "US S&P 500",
    "^NDX": "US Nasdaq",
    "^FTSE": "UK FTSE",
    "^GDAXI": "EU DAX",
    "^N225": "Japan Nikkei",
    "^HSI": "HK Hang Seng",
    "000001.SS": "China Shanghai",
    "^NSEI": "India Nifty 50",
}


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def _load_core_equity_panel() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Loads aligned weekday returns, IsTradingDay flags, and exact CloseUTC_Hour for the 8 core indices."""
    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(CORE_INDICES))
        df = con.execute(
            f"""
            SELECT TradeDate, Ticker, DailyReturn_Aligned, IsTradingDay
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({placeholders})
            ORDER BY TradeDate
            """,
            CORE_INDICES,
        ).fetchdf()

        meta = con.execute(
            f"""
            SELECT Ticker, CloseUTC_Hour
            FROM dim_assets
            WHERE Ticker IN ({placeholders})
            """,
            CORE_INDICES,
        ).fetchdf()
    finally:
        con.close()

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    piv_ret = df.pivot(index="TradeDate", columns="Ticker", values="DailyReturn_Aligned").sort_index()[CORE_INDICES]
    piv_trd = df.pivot(index="TradeDate", columns="Ticker", values="IsTradingDay").sort_index()[CORE_INDICES].astype(bool)
    close_hours = dict(zip(meta["Ticker"], meta["CloseUTC_Hour"].astype(float)))
    return piv_ret, piv_trd, close_hours


# =============================================================================
# 2. AUGMENTED DICKEY-FULLER (ADF) STATIONARITY PRE-AUDIT
# =============================================================================
def audit_stationarity_adf() -> pd.DataFrame:
    """Verifies all 8 global equity return series are stationary I(0) before Granger causality tests."""
    piv_ret, piv_trd, close_hours = _load_core_equity_panel()
    rows: list[dict[str, Any]] = []
    for tk in CORE_INDICES:
        s = piv_ret.loc[piv_trd[tk], tk].dropna().to_numpy(dtype=np.float64)
        adf_stat, p_val, used_lag, n_obs, crit_vals, _ = adfuller(s, autolag="AIC")
        rows.append(
            {
                "Ticker": tk,
                "Market": SHORT_NAMES[tk],
                "CloseUTC_Hour": close_hours[tk],
                "TradingDays": int(n_obs),
                "ADF_Statistic": round(float(adf_stat), 2),
                "ADF_PValue": float(f"{p_val:.2e}"),
                "Crit_1Pct": round(float(crit_vals["1%"]), 2),
                "Stationary_I0": "PASS (Stationary)" if p_val < 0.01 else "FAIL",
            }
        )
    return pd.DataFrame(rows)


# =============================================================================
# 3. CLOCK-ALIGNED IMMEDIATE CAUSAL TRANSMISSION (HC3 ROBUST OLS)
# =============================================================================
def compute_clock_aligned_transmission() -> dict[str, Any]:
    """
    Respects exact global exchange closing clocks (CloseUTC_Hour) across all 56 directed pairs:
      - If CloseUTC(Source) < CloseUTC(Target) (East -> West): Causal lag = 0 (Source(T) -> Target(T))
      - If CloseUTC(Source) >= CloseUTC(Target) (West -> East / Same-Zone): Causal lag = 1 (Source(T-1) -> Target(T))

    Fits Target_t = c + alpha * Target_{t-1} + beta * Source_causal + e_t with HC3 robust standard errors
    strictly on Target's active trading days (IsTradingDay = TRUE).
    """
    piv_ret, piv_trd, close_hours = _load_core_equity_panel()

    edges: list[dict[str, Any]] = []
    beta_mat = pd.DataFrame(0.0, index=CORE_INDICES, columns=CORE_INDICES)
    dr2_mat = pd.DataFrame(0.0, index=CORE_INDICES, columns=CORE_INDICES)
    pval_mat = pd.DataFrame(1.0, index=CORE_INDICES, columns=CORE_INDICES)

    bonferroni_alpha = 0.05 / (len(CORE_INDICES) * (len(CORE_INDICES) - 1))  # 56 tests -> ~0.00089

    for src in CORE_INDICES:
        for tgt in CORE_INDICES:
            if src == tgt:
                continue

            # Strictly causal lag assignment based on physical UTC closing clock
            if close_hours[src] < close_hours[tgt]:
                causal_lag = 0
                clock_rule = "East(T) -> West(T) [Same-Day Causal]"
            else:
                causal_lag = 1
                clock_rule = "West/Same(T-1) -> Target(T) [Overnight Lag]"

            y = piv_ret[tgt]
            y_lag1 = piv_ret[tgt].shift(1)
            x_causal = piv_ret[src].shift(causal_lag)
            mask = piv_trd[tgt] & y.notna() & y_lag1.notna() & x_causal.notna()

            yv = y[mask].to_numpy(dtype=np.float64)
            yl1 = y_lag1[mask].to_numpy(dtype=np.float64)
            xc = x_causal[mask].to_numpy(dtype=np.float64)

            # Restricted model (Target AR(1) only)
            X_r = sm.add_constant(yl1)
            res_r = sm.OLS(yv, X_r).fit()

            # Unrestricted model (Target AR(1) + Causal Source Shock, HC3 robust SEs)
            X_u = sm.add_constant(np.column_stack([yl1, xc]))
            res_u = sm.OLS(yv, X_u).fit(cov_type="HC3")

            beta = float(res_u.params[2])
            t_stat = float(res_u.tvalues[2])
            p_val = float(res_u.pvalues[2])
            delta_r2_pct = max(0.0, float(res_u.rsquared - res_r.rsquared)) * 100.0

            beta_mat.loc[src, tgt] = round(beta, 3)
            dr2_mat.loc[src, tgt] = round(delta_r2_pct, 2)
            pval_mat.loc[src, tgt] = p_val

            edges.append(
                {
                    "Source": src,
                    "SourceMarket": SHORT_NAMES[src],
                    "Target": tgt,
                    "TargetMarket": SHORT_NAMES[tgt],
                    "ClockRule": clock_rule,
                    "CausalLag": causal_lag,
                    "Obs": int(len(yv)),
                    "Shock_Beta": round(beta, 3),
                    "HC3_TStat": round(t_stat, 2),
                    "PValue": p_val,
                    "Delta_R2_Pct": round(delta_r2_pct, 2),
                    "Sig_Bonferroni": bool(p_val < bonferroni_alpha),
                    "Sig_5Pct": bool(p_val < 0.05),
                }
            )

    edges_df = pd.DataFrame(edges).sort_values("Delta_R2_Pct", ascending=False).reset_index(drop=True)

    # Net Shock Transmitter vs. Receiver Leaderboard (Clock-Aligned Delta-R2 Spillover Index)
    net_rows: list[dict[str, Any]] = []
    for tk in CORE_INDICES:
        out_edges = edges_df[edges_df["Source"] == tk]
        in_edges = edges_df[edges_df["Target"] == tk]

        outbound_dr2 = float(out_edges.loc[out_edges["Sig_5Pct"], "Delta_R2_Pct"].sum())
        inbound_dr2 = float(in_edges.loc[in_edges["Sig_5Pct"], "Delta_R2_Pct"].sum())
        net_score = outbound_dr2 - inbound_dr2
        sig_out_cnt = int(out_edges["Sig_Bonferroni"].sum())
        sig_in_cnt = int(in_edges["Sig_Bonferroni"].sum())

        role = (
            "Primary Global Shock Exporter"
            if net_score >= 15.0
            else ("Net Shock Transmitter" if net_score > 0 else "Net Shock Receiver / Absorber")
        )
        net_rows.append(
            {
                "Ticker": tk,
                "Market": SHORT_NAMES[tk],
                "CloseUTC_Hour": close_hours[tk],
                "Outbound_DeltaR2_Sum": round(outbound_dr2, 2),
                "Inbound_DeltaR2_Sum": round(inbound_dr2, 2),
                "Net_Spillover_Score": round(net_score, 2),
                "Strong_Edges_Out": sig_out_cnt,
                "Strong_Edges_In": sig_in_cnt,
                "Global_Role": role,
            }
        )

    leaderboard_df = pd.DataFrame(net_rows).sort_values("Net_Spillover_Score", ascending=False).reset_index(drop=True)
    top_edge = edges_df.iloc[0]
    top_gross_tx = leaderboard_df.sort_values("Outbound_DeltaR2_Sum", ascending=False).iloc[0]
    top_tx = leaderboard_df.iloc[0]
    top_rx = leaderboard_df.iloc[-1]
    sig_bonf_total = int(edges_df["Sig_Bonferroni"].sum())

    notes = {
        "finance_context": (
            "Financial shocks travel sequentially around the globe following the sun: New York's 4:00 PM ET close "
            "reprices Tokyo, Hong Kong, Mumbai, and Europe at their next open, while Asian intraday shocks feed back "
            "into Europe and Wall Street hours before New York opens."
        ),
        "ds_methodology": (
            f"Evaluates all 56 directed pairs using exact UTC exchange closing hours (East(T)->West(T) vs. West(T-1)->East(T)) "
            f"with HC3 heteroskedasticity-robust OLS standard errors controlling for each target's own AR(1) lag, "
            f"filtered strictly to active Target trading days (IsTradingDay = TRUE) with Bonferroni multiple-testing control (p < {bonferroni_alpha:.5f})."
        ),
        "key_insight": (
            f"Strongest Directed Global Shock Channel: {top_edge['SourceMarket']} -> {top_edge['TargetMarket']} "
            f"(β = {top_edge['Shock_Beta']:.3f}, Incremental ΔR² = {top_edge['Delta_R2_Pct']:.2f}%, t = {top_edge['HC3_TStat']:.2f}, "
            f"{top_edge['ClockRule']}). {sig_bonf_total}/56 pathways pass Bonferroni significance. "
            f"#1 Gross Shock Exporter: {top_gross_tx['Market']} (Outbound ΔR² = {top_gross_tx['Outbound_DeltaR2_Sum']:.1f}); "
            f"#1 Net Exporter (Most Insulated): {top_tx['Market']} (Net = {top_tx['Net_Spillover_Score']:+.1f}); "
            f"#1 Net Receiver: {top_rx['Market']} (Net = {top_rx['Net_Spillover_Score']:+.1f})."
        ),
        "graph_summary": (
            f"Heatmap rows = Shock Source (Exporter), columns = Shock Target (Receiver). Values show Incremental ΔR² (%): "
            f"{top_gross_tx['Market']} sends out the largest gross shock volume ({top_gross_tx['Outbound_DeltaR2_Sum']:.1f}), "
            f"{top_tx['Market']} ranks #1 Net ({top_tx['Net_Spillover_Score']:+.1f}) due to lower inbound sensitivity, and "
            f"{top_rx['Market']} absorbs the heaviest net inbound spillover."
        ),
        "table_summary": (
            "Outbound ΔR² = total gross shocks sent to peers; Inbound ΔR² = shocks absorbed from peers; "
            "Net_Spillover_Score = Outbound minus Inbound (markets with tighter domestic insulation can rank higher on Net even when Wall Street exports more Gross shocks)."
        ),
    }

    return {
        "edges_df": edges_df,
        "leaderboard_df": leaderboard_df,
        "beta_matrix_df": beta_mat,
        "delta_r2_matrix_df": dr2_mat,
        "pvalue_matrix_df": pval_mat,
        "notes": notes,
    }


# =============================================================================
# 4. MULTI-LAG CALENDAR GRANGER CAUSALITY MATRIX (LAGS 1..3, STRICT T-1+)
# =============================================================================
def compute_granger_spillover_matrix(max_lag: int = 3) -> dict[str, Any]:
    """
    Runs exact Restricted-vs-Unrestricted multi-lag Granger F-tests (Lags 1..max_lag, strict T-1..T-p)
    across all 56 directed pairs of Top-5 Global Equity Indices:
      H0: Past lags 1..p of Source X add zero predictive power to Target Y beyond Y's own lags 1..p.
    """
    piv_ret, piv_trd, _ = _load_core_equity_panel()

    f_mat = pd.DataFrame(0.0, index=CORE_INDICES, columns=CORE_INDICES)
    p_mat = pd.DataFrame(1.0, index=CORE_INDICES, columns=CORE_INDICES)
    rows: list[dict[str, Any]] = []

    for src in CORE_INDICES:
        for tgt in CORE_INDICES:
            if src == tgt:
                continue

            # Build strictly lagged design matrices (lags 1..max_lag)
            df_reg = pd.DataFrame({"y": piv_ret[tgt], "trd": piv_trd[tgt]})
            for k in range(1, max_lag + 1):
                df_reg[f"y_l{k}"] = piv_ret[tgt].shift(k)
                df_reg[f"x_l{k}"] = piv_ret[src].shift(k)

            df_reg = df_reg[df_reg["trd"]].dropna()
            yv = df_reg["y"].to_numpy(dtype=np.float64)
            n = len(yv)
            y_lags = df_reg[[f"y_l{k}" for k in range(1, max_lag + 1)]].to_numpy(dtype=np.float64)
            x_lags = df_reg[[f"x_l{k}" for k in range(1, max_lag + 1)]].to_numpy(dtype=np.float64)

            X_r = np.column_stack([np.ones(n), y_lags])
            X_u = np.column_stack([np.ones(n), y_lags, x_lags])

            b_r, _, _, _ = np.linalg.lstsq(X_r, yv, rcond=None)
            b_u, _, _, _ = np.linalg.lstsq(X_u, yv, rcond=None)
            rss_r = float(np.sum((yv - X_r @ b_r) ** 2))
            rss_u = float(np.sum((yv - X_u @ b_u) ** 2))
            tss = float(np.sum((yv - np.mean(yv)) ** 2))

            df1 = max_lag
            df2 = n - X_u.shape[1]
            f_stat = max(0.0, ((rss_r - rss_u) / df1) / max(rss_u / df2, 1e-12))
            p_val = float(stats.f.sf(f_stat, df1, df2))
            delta_r2_pct = max(0.0, ((rss_r - rss_u) / max(tss, 1e-12))) * 100.0

            f_mat.loc[src, tgt] = round(f_stat, 2)
            p_mat.loc[src, tgt] = p_val

            rows.append(
                {
                    "Source": src,
                    "SourceMarket": SHORT_NAMES[src],
                    "Target": tgt,
                    "TargetMarket": SHORT_NAMES[tgt],
                    "Granger_FStat": round(f_stat, 2),
                    "Granger_PValue": p_val,
                    "Delta_R2_Pct": round(delta_r2_pct, 2),
                    "Granger_Sig_1Pct": bool(p_val < 0.01),
                    "Granger_Sig_5Pct": bool(p_val < 0.05),
                }
            )

    granger_df = pd.DataFrame(rows).sort_values("Granger_FStat", ascending=False).reset_index(drop=True)
    sig_1pct = int(granger_df["Granger_Sig_1Pct"].sum())
    top_g = granger_df.iloc[0]

    notes = {
        "graph_summary": (
            f"Multi-Lag (Lags 1–{max_lag}) Strict T-1 Granger Causality Audit: {sig_1pct}/56 directed global pairs "
            f"are statistically significant at p < 0.01. Highest multi-day Granger F-statistic: "
            f"{top_g['SourceMarket']} -> {top_g['TargetMarket']} (F = {top_g['Granger_FStat']}, ΔR² = {top_g['Delta_R2_Pct']}%)."
        )
    }

    # Build Strict T-1..T-p Granger Leaderboard directly from granger_df so Heatmap & Table agree 100%
    # (avoids confounding directional transmission with same-day shared-news co-movement).
    g_rows: list[dict[str, Any]] = []
    for tk in CORE_INDICES:
        mkt_name = str(granger_df.loc[granger_df["Source"] == tk, "SourceMarket"].iloc[0])
        out_sig = granger_df[(granger_df["Source"] == tk) & (granger_df["Granger_PValue"] < 0.01)]
        in_sig = granger_df[(granger_df["Target"] == tk) & (granger_df["Granger_PValue"] < 0.01)]
        out_dr2 = round(float(out_sig["Delta_R2_Pct"].sum()), 2)
        in_dr2 = round(float(in_sig["Delta_R2_Pct"].sum()), 2)
        net_dr2 = round(out_dr2 - in_dr2, 2)
        mean_f = round(float(granger_df.loc[granger_df["Source"] == tk, "Granger_FStat"].mean()), 2)
        if net_dr2 >= 15.0:
            role_lbl = "Major Shock Exporter"
        elif net_dr2 > 0.0:
            role_lbl = "Mild Net Exporter"
        elif net_dr2 > -15.0:
            role_lbl = "Balanced / Regional"
        else:
            role_lbl = "Net Shock Receiver"
        g_rows.append(
            {
                "Ticker": tk,
                "Market": mkt_name,
                "Outbound_DeltaR2_Sum": out_dr2,
                "Inbound_DeltaR2_Sum": in_dr2,
                "Net_Spillover_Score": net_dr2,
                "Mean_Outbound_FStat": mean_f,
                "Sig_Out_Edges": int(len(out_sig)),
                "Global_Role": role_lbl,
            }
        )
    granger_leaderboard_df = (
        pd.DataFrame(g_rows)
        .sort_values(["Outbound_DeltaR2_Sum", "Net_Spillover_Score"], ascending=False)
        .reset_index(drop=True)
    )
    top_g_exp = granger_leaderboard_df.iloc[0]
    bot_g_exp = granger_leaderboard_df.iloc[-1]
    notes["finance_context"] = (
        "Strict multi-lag (T-1 to T-3) Granger tests isolate true cross-session shock transmission from "
        "same-day co-movement where European and US exchanges react simultaneously to shared macro headlines."
    )
    notes["ds_methodology"] = (
        f"Restricted vs. Unrestricted OLS F-tests (lags 1..{max_lag}, strict T-1+) across all 56 directed pairs. "
        "Leaderboard aggregates statistically significant (p < 0.01) Outbound vs. Inbound incremental ΔR² from the exact same matrix."
    )
    notes["key_insight"] = (
        f"Strict T-1..T-{max_lag} Granger Causality: {top_g_exp['Market']} exports the largest lagged shock volume "
        f"(Outbound ΔR² = {top_g_exp['Outbound_DeltaR2_Sum']:.1f}%, Net = {top_g_exp['Net_Spillover_Score']:+.1f}%, "
        f"Mean F = {top_g_exp['Mean_Outbound_FStat']:.1f}), whereas {bot_g_exp['Market']} exports the least "
        f"(Outbound ΔR² = {bot_g_exp['Outbound_DeltaR2_Sum']:.1f}%)."
    )
    notes["table_summary"] = (
        "Ranked by Strict T-1..T-3 Outbound Granger ΔR² (p < 0.01) directly matching the heatmap on the left — "
        "eliminating same-day shared-news confounding."
    )

    return {
        "max_lag": max_lag,
        "granger_df": granger_df,
        "granger_leaderboard_df": granger_leaderboard_df,
        "fstat_matrix_df": f_mat,
        "pvalue_matrix_df": p_mat,
        "notes": notes,
    }


# =============================================================================
# 5. INDIA (^NSEI) CAUSAL OVERNIGHT SHOCK DRIVERS (FROM GOLD_CAUSAL_EAST_FEATURES)
# =============================================================================
def compute_india_overnight_drivers() -> dict[str, Any]:
    """
    Audits every strict T-1 lagged Western/Macro/Sector driver (plus Sunday-night BTC Weekend Return)
    against India's Nifty 50 (^NSEI) next-session return directly from gold_causal_east_features.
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
    finally:
        con.close()

    candidate_drivers = [
        ("GSPC_Ret_Tm1", "US S&P 500 (T-1)", "Global Equity"),
        ("NDX_Ret_Tm1", "US Nasdaq 100 (T-1)", "Global Equity"),
        ("FTSE_Ret_Tm1", "UK FTSE 100 (T-1)", "Global Equity"),
        ("GDAXI_Ret_Tm1", "EU DAX 40 (T-1)", "Global Equity"),
        ("VIX_Change_Tm1", "US VIX 1D Change (T-1)", "Macro Stress"),
        ("DXY_Ret_Tm1", "US Dollar DXY (T-1)", "Macro Stress"),
        ("TNX_Change_Tm1", "US 10Y Yield Change (T-1)", "Macro Stress"),
        ("GOLD_Ret_Tm1", "Gold Futures (T-1)", "Macro Stress"),
        ("BRENT_Ret_Tm1", "Brent Crude Oil (T-1)", "Macro Stress"),
        ("BTC_Ret_Tm1", "Bitcoin 1D Return (T-1)", "Macro Stress"),
        ("BTC_Weekend_Ret_T", "Bitcoin Weekend Shock (Sun->Mon)", "24/7 Crypto Radar"),
        ("SMH_Ret_Tm1", "Global Semis ETF — SMH (T-1)", "Sector Category"),
        ("XLF_Ret_Tm1", "US Financials ETF — XLF (T-1)", "Sector Category"),
        ("XLE_Ret_Tm1", "US Energy ETF — XLE (T-1)", "Sector Category"),
        ("XLP_Ret_Tm1", "Defensive Staples ETF — XLP (T-1)", "Sector Category"),
        ("IWM_Ret_Tm1", "US Small-Cap Breadth — IWM (T-1)", "Sector Category"),
        ("N225_Ret_Tm1", "Japan Nikkei (T-1)", "APAC Peer"),
        ("HSI_Ret_Tm1", "HK Hang Seng (T-1)", "APAC Peer"),
    ]

    rows: list[dict[str, Any]] = []
    for col, label, group in candidate_drivers:
        sub = east[["NSEI_Ret_T", "NSEI_Ret_Tm1", col]].dropna()
        if col == "BTC_Weekend_Ret_T":
            # Evaluate Monday weekend shocks strictly on active Mondays where weekend move != 0
            sub = sub[sub[col] != 0.0]

        yv = sub["NSEI_Ret_T"].to_numpy(dtype=np.float64)
        yl1 = sub["NSEI_Ret_Tm1"].to_numpy(dtype=np.float64)
        xv = sub[col].to_numpy(dtype=np.float64)

        # Standardize X so 1-SD Shock Impact (in bps) is directly comparable across equities, VIX pts & yields!
        x_sd = float(np.std(xv, ddof=1))
        xv_std = (xv - np.mean(xv)) / max(x_sd, 1e-10)

        res_r = sm.OLS(yv, sm.add_constant(yl1)).fit()
        res_u = sm.OLS(yv, sm.add_constant(np.column_stack([yl1, xv_std]))).fit(cov_type="HC3")

        impact_1sd_bps = float(res_u.params[2]) * 10000.0
        t_stat = float(res_u.tvalues[2])
        p_val = float(res_u.pvalues[2])
        delta_r2_pct = max(0.0, float(res_u.rsquared - res_r.rsquared)) * 100.0

        rows.append(
            {
                "FeatureCol": col,
                "OvernightDriver": label,
                "DriverGroup": group,
                "Obs": int(len(yv)),
                "Impact_Per_1SD_bps": round(impact_1sd_bps, 1),
                "HC3_TStat": round(t_stat, 2),
                "PValue": p_val,
                "Delta_R2_Pct": round(delta_r2_pct, 2),
                "StatSig": "YES (p<0.01)" if p_val < 0.01 else ("Marginal (p<0.05)" if p_val < 0.05 else "No"),
            }
        )

    india_drivers_df = pd.DataFrame(rows).sort_values("Delta_R2_Pct", ascending=False).reset_index(drop=True)
    top1 = india_drivers_df.iloc[0]
    top2 = india_drivers_df.iloc[1]
    sig_cnt = int((india_drivers_df["PValue"] < 0.01).sum())

    notes = {
        "table_summary": (
            f"Strict T-1 Causal Audit of India's Nifty 50 (^NSEI): {sig_cnt}/{len(india_drivers_df)} global overnight "
            f"features carry p < 0.01 predictive power controlling for Nifty's own prior-day return. Top drivers: "
            f"{top1['OvernightDriver']} ({top1['Impact_Per_1SD_bps']:+.1f} bps per +1σ move, ΔR² = {top1['Delta_R2_Pct']}%) "
            f"and {top2['OvernightDriver']} ({top2['Impact_Per_1SD_bps']:+.1f} bps per +1σ move, ΔR² = {top2['Delta_R2_Pct']}%)."
        )
    }
    return {"india_drivers_df": india_drivers_df, "notes": notes}


# =============================================================================
# 6. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 106)
    print("ANALYTICS MODULE 4 OF 7 (analytics04_granger_spillover.py) — STANDALONE TERMINAL AUDIT")
    print("=" * 106)

    # 1. ADF Stationarity Pre-Test
    adf_df = audit_stationarity_adf()
    print("\n1. AUGMENTED DICKEY-FULLER (ADF) STATIONARITY PRE-AUDIT (ALL 8 GLOBAL EQUITY RETURN SERIES):")
    print(adf_df.to_string(index=False))

    # 2. Clock-Aligned Immediate Causal Transmission & Net Transmitter/Receiver Leaderboard
    clk = compute_clock_aligned_transmission()
    print("\n2. TOP 10 STRONGEST CLOCK-ALIGNED CAUSAL SHOCK CHANNELS (HC3 ROBUST OLS, ZERO LEAKAGE):")
    e_cols = ["SourceMarket", "TargetMarket", "ClockRule", "Shock_Beta", "HC3_TStat", "Delta_R2_Pct", "Sig_Bonferroni"]
    print(clk["edges_df"][e_cols].head(10).to_string(index=False))

    print("\n3. GLOBAL NET SHOCK TRANSMITTER VS. NET RECEIVER LEADERBOARD (CLOCK-ALIGNED ΔR² SPILLOVER):")
    l_cols = [
        "Market", "CloseUTC_Hour", "Outbound_DeltaR2_Sum", "Inbound_DeltaR2_Sum",
        "Net_Spillover_Score", "Strong_Edges_Out", "Strong_Edges_In", "Global_Role",
    ]
    print(clk["leaderboard_df"][l_cols].to_string(index=False))
    print(f"\n   [Key Insight] {clk['notes']['key_insight']}")

    # 3. Multi-Lag Calendar Granger Causality (Lags 1..3, Strict T-1+)
    gr = compute_granger_spillover_matrix(max_lag=3)
    print("\n4. TOP 8 MULTI-LAG CALENDAR GRANGER CAUSALITY PATHWAYS (LAGS 1–3, STRICT T-1+):")
    print(gr["granger_df"][["SourceMarket", "TargetMarket", "Granger_FStat", "Delta_R2_Pct", "Granger_Sig_1Pct"]].head(8).to_string(index=False))
    print(f"   [Graph Summary] {gr['notes']['graph_summary']}")

    # 4. India (^NSEI) Strict T-1 Overnight Shock Drivers
    ind = compute_india_overnight_drivers()
    print("\n5. INDIA (^NSEI) OVERNIGHT CAUSAL SHOCK DRIVERS (STRICT T-1 FROM GOLD_CAUSAL_EAST_FEATURES):")
    print(ind["india_drivers_df"][["OvernightDriver", "DriverGroup", "Obs", "Impact_Per_1SD_bps", "HC3_TStat", "Delta_R2_Pct", "StatSig"]].head(12).to_string(index=False))
    print(f"   [Table Summary] {ind['notes']['table_summary']}")
    print("=" * 106)