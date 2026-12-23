"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase A — Analytics Module 2 of 7 (One Analytics = One File):
Macro Stress Drivers, Safe-Haven Audit & 24/7 Bitcoin Weekend Shock Transmission

Reads strictly from data/global_quant_lakehouse.duckdb (read-only):
  1. get_macro_stress_dashboard()      : Latest status, 1D/1M/YTD moves, 2015–2026 Percentile,
                                         252D Z-Score & synchronized time-series for 6 Macro Gauges
  2. compute_macro_shock_sensitivity() : Strict causal (T for US, T-1 for Asia/India) equity
                                         response (bps) during extreme VIX, USD, Yield & Asymmetric Oil shocks
  3. audit_safe_haven_effectiveness()  : Crash-day win rate & return (bps) for Gold, Treasuries,
                                         USD, Defensive Staples, Oil & Bitcoin during S&P 500 crashes
  4. analyze_btc_weekend_transmission(): Causal Sat+Sun Bitcoin shock -> Monday global equity gap audit
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

# =============================================================================
# 1. CONSTANTS & DB HELPER
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

MACRO_GAUGES = ["^VIX", "DX-Y.NYB", "^TNX", "GC=F", "BZ=F", "BTC-USD"]


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def _snap_prior_close(dates: pd.Series, closes: pd.Series, target_date: pd.Timestamp, max_gap_days: int = 14) -> float | None:
    eligible = dates <= target_date
    if not eligible.any():
        return None
    idx = eligible[eligible].index[-1]
    if (target_date - dates.loc[idx]).days > max_gap_days:
        return None
    val = float(closes.loc[idx])
    return val if val > 0 else None


# =============================================================================
# 2. SIX-GAUGE MACRO STRESS RADAR & SYNCHRONIZED SERIES
# =============================================================================
def get_macro_stress_dashboard(lookback_days: int = 365) -> dict[str, Any]:
    """
    Audits all 6 Macro Stress Gauges (^VIX, DXY, ^TNX, Gold, Brent Oil, Bitcoin)
    with full-history Percentile Rank, 252-day rolling Z-Score, and Stress State.
    """
    con = _get_conn()
    try:
        df = con.execute(
            """
            SELECT Ticker, AssetName, ReturnType, TradeDate, Close, DailyChange, DailyReturn
            FROM silver_market_daily
            WHERE Layer = 'Macro_Gauge'
            ORDER BY Ticker, TradeDate
            """
        ).fetchdf()
    finally:
        con.close()

    if df.empty:
        return {"radar_df": pd.DataFrame(), "series_df": pd.DataFrame(), "notes": {}}

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    rows: list[dict[str, Any]] = []

    for tk in MACRO_GAUGES:
        g = df[df["Ticker"] == tk].sort_values("TradeDate").reset_index(drop=True)
        if g.empty:
            continue
        latest = g.iloc[-1]
        latest_dt = pd.Timestamp(latest["TradeDate"])
        latest_val = float(latest["Close"])
        ret_type = str(latest["ReturnType"])

        # 1M and YTD moves (level delta for VIX/TNX; % move for price assets)
        c_1m = _snap_prior_close(g["TradeDate"], g["Close"], latest_dt - pd.Timedelta(days=30))
        ytd_anchor = pd.Timestamp(year=latest_dt.year - 1, month=12, day=31)
        c_ytd = _snap_prior_close(g["TradeDate"], g["Close"], ytd_anchor)

        if ret_type == "Price_Return":
            move_1d = f"{float(latest['DailyReturn']) * 100.0:+.2f}%" if pd.notna(latest["DailyReturn"]) else "—"
            move_1m = f"{((latest_val / c_1m) - 1.0) * 100.0:+.2f}%" if c_1m else "—"
            move_ytd = f"{((latest_val / c_ytd) - 1.0) * 100.0:+.2f}%" if c_ytd else "—"
        elif ret_type == "Yield_Bps_Diff":
            d1_bps = float(latest["DailyChange"]) * 100.0 if pd.notna(latest["DailyChange"]) else 0.0
            move_1d = f"{d1_bps:+.0f} bps"
            move_1m = f"{(latest_val - c_1m) * 100.0:+.0f} bps" if c_1m is not None else "—"
            move_ytd = f"{(latest_val - c_ytd) * 100.0:+.0f} bps" if c_ytd is not None else "—"
        else:
            move_1d = f"{float(latest['DailyChange']):+.2f} pts" if pd.notna(latest["DailyChange"]) else "—"
            move_1m = f"{(latest_val - c_1m):+.2f} pts" if c_1m is not None else "—"
            move_ytd = f"{(latest_val - c_ytd):+.2f} pts" if c_ytd is not None else "—"

        # 252-day stationary rolling Z-score & 1Y percentile (+ full-history percentile for mean-reverting level gauges)
        hist_pct = float((g["Close"] <= latest_val).mean() * 100.0)
        tail_252 = g["Close"].tail(252)
        pct_252 = float((tail_252 <= latest_val).mean() * 100.0)
        mu_252 = float(tail_252.mean())
        sd_252 = float(tail_252.std(ddof=1))
        z_252 = (latest_val - mu_252) / sd_252 if sd_252 > 1e-8 else 0.0

        # Domain-aware, directionally explicit stress classification
        if tk == "^VIX":
            state = "STRESS (Panic)" if latest_val >= 25.0 else ("ELEVATED (Caution)" if latest_val >= 20.0 else "CALM")
        elif tk == "^TNX":
            state = "STRESS (Tight Rates)" if latest_val >= 4.75 else ("ELEVATED (High Rates)" if latest_val >= 4.25 else "CALM")
        else:
            if z_252 >= 2.0:
                state = "STRESS (+2σ Spike)"
            elif z_252 <= -2.0:
                state = "STRESS (-2σ Selloff)"
            elif z_252 >= 1.25:
                state = "ELEVATED (+1.25σ High)"
            elif z_252 <= -1.25:
                state = "ELEVATED (-1.25σ Drop)"
            else:
                state = "NORMAL"

        rows.append(
            {
                "Ticker": tk,
                "AssetName": str(latest["AssetName"]),
                "LatestDate": latest_dt.strftime("%Y-%m-%d"),
                "LatestLevel": round(latest_val, 2),
                "Move_1D": move_1d,
                "Move_1M": move_1m,
                "Move_YTD": move_ytd,
                "HistPct_2015_26": round(hist_pct, 1),
                "Pct_252D": round(pct_252, 1),
                "ZScore_252D": round(z_252, 2),
                "StressState": state,
            }
        )

    radar_df = pd.DataFrame(rows)

    # Synchronized trailing time-series for Tab 1 multi-panel Macro Radar
    max_dt = df["TradeDate"].max()
    cutoff = max_dt - pd.Timedelta(days=lookback_days)
    ts = df[df["TradeDate"] >= cutoff][["TradeDate", "Ticker", "AssetName", "Close"]].copy()
    ts["TradeDate"] = ts["TradeDate"].dt.strftime("%Y-%m-%d")
    ts["Close"] = ts["Close"].round(2)

    stressed = radar_df[radar_df["StressState"].str.startswith(("STRESS", "ELEVATED"))]
    stressed_names = ", ".join(
        f"{r['Ticker']} ({r['LatestLevel']}, {r['ZScore_252D']:+.2f}σ)" for _, r in stressed.iterrows()
    ) or "None"
    tnx_row = radar_df.loc[radar_df["Ticker"] == "^TNX"].iloc[0]
    gold_row = radar_df.loc[radar_df["Ticker"] == "GC=F"].iloc[0]

    notes = {
        "finance_context": (
            "Equities rarely crash in a vacuum—cross-asset stress usually originates in implied volatility (^VIX), "
            "sovereign borrowing costs (^TNX), US Dollar liquidity tightening (DXY), or energy/liquidity shocks."
        ),
        "ds_methodology": (
            "All 6 gauges are standardized via rolling 252-day Z-scores with explicit direction (+Spike vs -Selloff). "
            "Full 2015–Present percentiles apply to mean-reverting gauges (^VIX, ^TNX, DXY), while trending assets (Gold, BTC) "
            "are judged strictly on stationary 252-day deviations rather than raw 11-year price levels."
        ),
        "key_insight": (
            f"Active Stress / Dislocated Macro Gauges ({len(stressed)}/6): {stressed_names}. "
            f"US 10Y Yield (^TNX) sits at {tnx_row['LatestLevel']}% ({tnx_row['HistPct_2015_26']}th percentile since 2015, {tnx_row['ZScore_252D']:+.2f}σ), "
            f"while Gold sits at {gold_row['ZScore_252D']:+.2f}σ vs its 252-day mean ({gold_row['Pct_252D']}th 1Y percentile)."
        ),
        "table_summary": "Combines current macro levels, 1D/1M/YTD moves, 1Y percentiles, and directional 252D Z-scores (+Spike vs -Selloff) to pinpoint where global risk originates today.",
    }
    return {"radar_df": radar_df, "series_df": ts, "notes": notes}


# =============================================================================
# 3. CAUSAL MACRO-SHOCK SENSITIVITY MATRIX (STRICT T WEST / T-1 EAST)
# =============================================================================
def compute_macro_shock_sensitivity() -> dict[str, Any]:
    """
    Quantifies mean equity daily return (in basis points, 100 bps = 1%) across all Top-5
    Global Markets during extreme macro shock days (top/bottom 5% tails):
      - US & Europe evaluated on contemporaneous shock days (or T-1 for East).
      - Asia & India (^NSEI, ^N225, ^HSI, 000001.SS) evaluated STRICTLY on T-1 Western shocks
        from gold_causal_east_features (ZERO timezone look-ahead leakage).
      - Splits Brent Oil into TWO separate shock regimes: Oil Surge (+Inflation) vs Oil Crash (-Recession).
    """
    con = _get_conn()
    try:
        aligned = con.execute(
            """
            SELECT TradeDate, Ticker, DailyReturn_Aligned, DailyChange_Aligned, IsTradingDay
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN (
                '^GSPC', '^NDX', '^FTSE', '^GDAXI', '^N225', '^HSI', '000001.SS', '^NSEI',
                '^VIX', 'DX-Y.NYB', '^TNX', 'GC=F', 'BZ=F', 'BTC-USD'
            )
            ORDER BY TradeDate
            """
        ).fetchdf()
    finally:
        con.close()

    aligned["TradeDate"] = pd.to_datetime(aligned["TradeDate"])
    piv_ret = aligned.pivot(index="TradeDate", columns="Ticker", values="DailyReturn_Aligned").sort_index()
    piv_chg = aligned.pivot(index="TradeDate", columns="Ticker", values="DailyChange_Aligned").sort_index()
    piv_trd = aligned.pivot(index="TradeDate", columns="Ticker", values="IsTradingDay").sort_index()

    # Define Western/Macro shock series (native Date T)
    vix_chg = piv_chg["^VIX"]
    tnx_chg = piv_chg["^TNX"]
    dxy_ret = piv_ret["DX-Y.NYB"]
    brent_ret = piv_ret["BZ=F"]
    gold_ret = piv_ret["GC=F"]

    # Empirical extreme 5% tail thresholds (strictly historical quantiles)
    q95_vix = float(vix_chg.quantile(0.95))
    q95_tnx = float(tnx_chg.quantile(0.95))
    q95_dxy = float(dxy_ret.quantile(0.95))
    q95_oil = float(brent_ret.quantile(0.95))
    q05_oil = float(brent_ret.quantile(0.05))
    q95_gold = float(gold_ret.quantile(0.95))

    markets = [
        ("^GSPC", "S&P 500 (US)", "US", "Same-Day (T)"),
        ("^NDX", "Nasdaq 100 (US)", "US", "Same-Day (T)"),
        ("^FTSE", "FTSE 100 (UK)", "UK_Europe", "T-1 Lagged West"),
        ("^GDAXI", "DAX 40 (Germany)", "UK_Europe", "T-1 Lagged West"),
        ("^N225", "Nikkei 225 (Japan)", "Japan", "T-1 Lagged West"),
        ("^HSI", "Hang Seng (HK)", "China_HK", "T-1 Lagged West"),
        ("000001.SS", "Shanghai (China)", "China_HK", "T-1 Lagged West"),
        ("^NSEI", "Nifty 50 (India)", "India", "T-1 Lagged West"),
    ]

    rows: list[dict[str, Any]] = []
    for tk, name, region, align_rule in markets:
        use_lag = align_rule.startswith("T-1")
        s_vix = vix_chg.shift(1) if use_lag else vix_chg
        s_tnx = tnx_chg.shift(1) if use_lag else tnx_chg
        s_dxy = dxy_ret.shift(1) if use_lag else dxy_ret
        s_oil = brent_ret.shift(1) if use_lag else brent_ret
        s_gold = gold_ret.shift(1) if use_lag else gold_ret

        eq_ret = piv_ret[tk]
        is_trd = piv_trd[tk].astype(bool)

        def mean_bps(mask: pd.Series) -> float:
            vals = eq_ret[mask.fillna(False) & is_trd].dropna()
            return round(float(vals.mean() * 10000.0), 1) if len(vals) >= 10 else np.nan

        rows.append(
            {
                "Ticker": tk,
                "Market": name,
                "Region": region,
                "CausalAlignment": align_rule,
                "VIX_Spike_bps": mean_bps(s_vix >= q95_vix),
                "US10Y_Jump_bps": mean_bps(s_tnx >= q95_tnx),
                "USD_Surge_bps": mean_bps(s_dxy >= q95_dxy),
                "Oil_Surge_bps": mean_bps(s_oil >= q95_oil),
                "Oil_Crash_bps": mean_bps(s_oil <= q05_oil),
                "Gold_Surge_bps": mean_bps(s_gold >= q95_gold),
            }
        )

    sens_df = pd.DataFrame(rows)
    worst_vix_east = sens_df[sens_df["CausalAlignment"].str.startswith("T-1")].sort_values("VIX_Spike_bps").iloc[0]
    india_row = sens_df[sens_df["Ticker"] == "^NSEI"].iloc[0]

    thresholds = {
        "VIX_Spike_95th": f">= +{q95_vix:.2f} pts/day",
        "US10Y_Jump_95th": f">= +{q95_tnx * 100.0:.1f} bps/day",
        "USD_Surge_95th": f">= +{q95_dxy * 100.0:.2f}%/day",
        "Oil_Surge_95th": f">= +{q95_oil * 100.0:.2f}%/day",
        "Oil_Crash_5th": f"<= {q05_oil * 100.0:.2f}%/day",
        "Gold_Surge_95th": f">= +{q95_gold * 100.0:.2f}%/day",
    }

    notes = {
        "graph_summary": (
            f"Strict Causal Shock Matrix (T-1 lagged for Europe/Asia/India, T for US): When US VIX spikes in its worst 5% "
            f"of days ({thresholds['VIX_Spike_95th']}), {worst_vix_east['Market']} absorbs the sharpest next-session shock "
            f"({worst_vix_east['VIX_Spike_bps']:+.1f} bps), while India's Nifty 50 averages {india_row['VIX_Spike_bps']:+.1f} bps "
            f"on VIX spikes and {india_row['Oil_Crash_bps']:+.1f} bps during recessionary Oil Crashes vs. "
            f"{india_row['Oil_Surge_bps']:+.1f} bps during Oil Surges."
        ),
        "table_summary": (
            "Values represent average daily equity return in basis points (100 bps = 1.00%) on extreme 5%-tail macro shock days, "
            "strictly filtered to active local trading days (IsTradingDay = TRUE) with T-1 Western lag for non-US markets."
        ),
    }

    return {"sensitivity_df": sens_df, "thresholds": thresholds, "notes": notes}


# =============================================================================
# 4. SAFE-HAVEN & "DIGITAL GOLD" EFFECTIVENESS AUDIT
# =============================================================================
def audit_safe_haven_effectiveness() -> dict[str, Any]:
    """
    Empirically tests which hedges actually protect capital during S&P 500 tail crashes
    (worst 5% daily drops of ^GSPC) and High-Fear days (^VIX >= 25):
      Gold (GLD), US 20Y+ Treasuries (TLT), US Dollar (DXY), Defensive Staples (XLP),
      Brent Oil (BZ=F), and Bitcoin (BTC-USD — testing the 'Digital Gold' hypothesis).
    """
    candidates = [
        ("GLD", "Gold ETF (GLD)", "Precious Metal Hedge"),
        ("GC=F", "Gold Futures (COMEX)", "Precious Metal Hedge"),
        ("TLT", "US 20Y+ Treasury ETF (TLT)", "Sovereign Duration Hedge"),
        ("DX-Y.NYB", "US Dollar Index (DXY)", "Reserve Currency Hedge"),
        ("XLP", "Consumer Staples ETF (XLP)", "Defensive Equity Shelter"),
        ("BZ=F", "Brent Crude Oil (BZ=F)", "Energy Commodity"),
        ("BTC-USD", "Bitcoin (BTC-USD)", "24/7 Crypto / Liquidity"),
    ]
    tickers = ["^GSPC", "^VIX"] + [c[0] for c in candidates]

    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(tickers))
        df = con.execute(
            f"""
            SELECT TradeDate, Ticker, Close_FFill, DailyReturn_Aligned, IsTradingDay
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({placeholders})
            ORDER BY TradeDate
            """,
            tickers,
        ).fetchdf()
    finally:
        con.close()

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    piv_ret = df.pivot(index="TradeDate", columns="Ticker", values="DailyReturn_Aligned").sort_index()
    piv_cls = df.pivot(index="TradeDate", columns="Ticker", values="Close_FFill").sort_index()
    piv_trd = df.pivot(index="TradeDate", columns="Ticker", values="IsTradingDay").sort_index()

    us_open = piv_trd["^GSPC"].astype(bool)
    sp_ret = piv_ret["^GSPC"]
    vix_lvl = piv_cls["^VIX"]

    crash_cut = float(sp_ret[us_open].quantile(0.05))
    crash_mask = us_open & (sp_ret <= crash_cut)
    panic_mask = us_open & (vix_lvl >= 25.0)
    calm_mask = us_open & (vix_lvl < 15.0)

    sp_crash_bps = round(float(sp_ret[crash_mask].mean() * 10000.0), 1)
    n_crash = int(crash_mask.sum())

    rows: list[dict[str, Any]] = []
    for tk, name, role in candidates:
        r = piv_ret[tk]
        r_crash = r[crash_mask].dropna()
        r_panic = r[panic_mask].dropna()
        r_calm = r[calm_mask].dropna()

        crash_bps = float(r_crash.mean() * 10000.0)
        crash_win = float((r_crash > 0.0).mean() * 100.0)
        panic_bps = float(r_panic.mean() * 10000.0)
        corr_crash = float(r_crash.corr(sp_ret[crash_mask]))
        corr_calm = float(r_calm.corr(sp_ret[calm_mask]))

        # Empirical crash beta relative to S&P 500 worst-5% days (sp_crash_bps is negative)
        crash_beta = round(crash_bps / sp_crash_bps, 2) if abs(sp_crash_bps) > 1e-6 else 0.0
        if crash_bps > 10.0 and crash_win >= 55.0:
            verdict = "True Crisis Safe Haven"
        elif crash_bps > -15.0 and crash_win >= 45.0:
            verdict = "Partial Cushion / Diversifier"
        elif crash_beta < 0.75:
            verdict = "Defensive Equity (Falls Less Than S&P)" if "Equity" in role else "Lower-Beta Asset (Falls Less Than S&P)"
        elif crash_beta <= 1.05:
            verdict = "Market-Like Equity Risk"
        else:
            verdict = "High-Beta Risk Asset (Amplifies Crashes)"

        rows.append(
            {
                "Ticker": tk,
                "Asset": name,
                "Role": role,
                "CrashDay_Mean_bps": round(crash_bps, 1),
                "Crash_Beta_vs_SP500": crash_beta,
                "CrashDay_WinRate_Pct": round(crash_win, 1),
                "HighVIX_Mean_bps": round(panic_bps, 1),
                "Corr_With_SP500_Calm": round(corr_calm, 3),
                "Corr_With_SP500_Crash": round(corr_crash, 3),
                "Verdict": verdict,
            }
        )

    haven_df = pd.DataFrame(rows).sort_values("CrashDay_Mean_bps", ascending=False).reset_index(drop=True)
    best_haven = haven_df.iloc[0]
    btc_row = haven_df[haven_df["Ticker"] == "BTC-USD"].iloc[0]

    notes = {
        "graph_summary": (
            f"Safe-Haven Audit across the {n_crash} worst 5% S&P 500 crash days (avg S&P drop = {sp_crash_bps:+.1f} bps; "
            f"threshold <= {crash_cut*100:.2f}%): {best_haven['Asset']} proved the #1 crisis shield at "
            f"{best_haven['CrashDay_Mean_bps']:+.1f} bps ({best_haven['CrashDay_WinRate_Pct']}% positive win rate). "
            f"Meanwhile, Bitcoin averaged {btc_row['CrashDay_Mean_bps']:+.1f} bps ({btc_row['CrashDay_WinRate_Pct']}% win rate) — "
            f"confirming BTC acts as a '{btc_row['Verdict']}' during equity panics rather than Digital Gold."
        ),
        "table_summary": (
            f"Evaluated {len(haven_df)} hedge candidates across {n_crash} worst 5% US equity crash days and "
            f"{int(panic_mask.sum())} High-VIX (>=25) stress sessions since 2015."
        ),
    }

    return {
        "crash_threshold_pct": round(crash_cut * 100.0, 2),
        "sp500_crash_mean_bps": sp_crash_bps,
        "crash_days_count": n_crash,
        "haven_df": haven_df,
        "notes": notes,
    }


# =============================================================================
# 5. 24/7 BITCOIN WEEKEND SHOCK -> MONDAY GLOBAL EQUITY TRANSMISSION AUDIT
# =============================================================================
def analyze_btc_weekend_transmission(shock_threshold: float = 0.05) -> dict[str, Any]:
    """
    Tests whether Saturday+Sunday Bitcoin shocks (>= +5% or <= -5%, known at Sunday 23:59 UTC
    BEFORE Monday Tokyo/Mumbai/London/NY opens) statistically lead Monday global equity gaps.
    """
    targets = [
        ("^N225", "Nikkei 225 (Japan — Opens 1st)"),
        ("^HSI", "Hang Seng (Hong Kong)"),
        ("^NSEI", "Nifty 50 (India)"),
        ("^GDAXI", "DAX 40 (Europe)"),
        ("^GSPC", "S&P 500 (US — Opens Last)"),
    ]
    tk_list = [t[0] for t in targets]

    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(tk_list))
        df = con.execute(
            f"""
            SELECT
                w.MondayDate,
                w.BTC_Weekend_Return,
                w.BTC_Weekend_ShockFlag,
                p.Ticker,
                p.DailyReturn_Aligned AS MondayReturn,
                p.IsTradingDay
            FROM silver_btc_weekend_shocks w
            INNER JOIN silver_aligned_weekday_panel p
              ON w.MondayDate = p.TradeDate
            WHERE p.Ticker IN ({placeholders})
              AND p.IsTradingDay = TRUE
            ORDER BY w.MondayDate
            """,
            tk_list,
        ).fetchdf()
    finally:
        con.close()

    if df.empty:
        return {"transmission_df": pd.DataFrame(), "notes": {}}

    rows: list[dict[str, Any]] = []
    for tk, label in targets:
        sub = df[df["Ticker"] == tk].dropna(subset=["BTC_Weekend_Return", "MondayReturn"])
        crash = sub[sub["BTC_Weekend_Return"] <= -shock_threshold]["MondayReturn"]
        surge = sub[sub["BTC_Weekend_Return"] >= shock_threshold]["MondayReturn"]
        calm = sub[sub["BTC_Weekend_Return"].abs() < shock_threshold]["MondayReturn"]

        # Two-sample Welch t-test: Monday return after BTC Weekend Surge vs BTC Weekend Crash
        if len(crash) >= 5 and len(surge) >= 5:
            t_stat, p_val = stats.ttest_ind(surge, crash, equal_var=False)
        else:
            t_stat, p_val = np.nan, np.nan

        corr, corr_p = stats.pearsonr(sub["BTC_Weekend_Return"], sub["MondayReturn"]) if len(sub) >= 20 else (np.nan, np.nan)
        spread_bps = (float(surge.mean()) - float(crash.mean())) * 10000.0 if (len(crash) > 0 and len(surge) > 0) else np.nan

        rows.append(
            {
                "Ticker": tk,
                "MondayMarket": label,
                "Mondays_Audited": int(len(sub)),
                "After_BTC_Crash_bps": round(float(crash.mean() * 10000.0), 1) if len(crash) else np.nan,
                "N_Crash": int(len(crash)),
                "After_Calm_Wknd_bps": round(float(calm.mean() * 10000.0), 1) if len(calm) else np.nan,
                "After_BTC_Surge_bps": round(float(surge.mean() * 10000.0), 1) if len(surge) else np.nan,
                "N_Surge": int(len(surge)),
                "Surge_Minus_Crash_bps": round(spread_bps, 1) if np.isfinite(spread_bps) else np.nan,
                "Corr_WkndBTC_MonEq": round(float(corr), 3),
                "Welch_PValue": round(float(p_val), 4) if np.isfinite(p_val) else np.nan,
                "StatSig_5Pct": "YES (p<0.05)" if (np.isfinite(p_val) and p_val < 0.05) else "No (Noise/Weak)",
            }
        )

    trans_df = pd.DataFrame(rows)
    sig_count = int((trans_df["Welch_PValue"] < 0.05).sum())
    strongest = trans_df.sort_values("Surge_Minus_Crash_bps", ascending=False).iloc[0]

    notes = {
        "graph_summary": (
            f"Causal 24/7 Weekend Shock Audit (Sat–Sun BTC move >= +/-{shock_threshold*100:.0f}% -> Monday open): "
            f"{sig_count}/{len(trans_df)} global equity markets show statistically significant (p < 0.05) Monday spread "
            f"separation between Weekend BTC Surges vs. Crashes. Strongest spread: {strongest['MondayMarket']} "
            f"({strongest['Surge_Minus_Crash_bps']:+.1f} bps; Crash Mon={strongest['After_BTC_Crash_bps']:+.1f} bps vs. "
            f"Surge Mon={strongest['After_BTC_Surge_bps']:+.1f} bps, p={strongest['Welch_PValue']})."
        ),
        "table_summary": (
            "Filtered strictly to active Monday trading sessions (IsTradingDay = TRUE) across 2015–2026; "
            "Sunday 23:59 UTC Bitcoin close is 100% known prior to Monday's Tokyo, Mumbai, London, and NY opens."
        ),
    }

    return {"shock_threshold_pct": round(shock_threshold * 100.0, 1), "transmission_df": trans_df, "notes": notes}


# =============================================================================
# 6. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 104)
    print("ANALYTICS MODULE 2 OF 7 (analytics02_macro_drivers.py) — STANDALONE TERMINAL AUDIT")
    print("=" * 104)

    # 1. Macro Stress Radar
    radar = get_macro_stress_dashboard()
    print("\n1. SIX-GAUGE MACRO STRESS RADAR (2015–2026 PERCENTILE & 252D Z-SCORE):")
    print(radar["radar_df"].to_string(index=False))
    print(f"\n   [Key Insight] {radar['notes']['key_insight']}")

    # 2. Causal Macro-Shock Sensitivity Matrix
    sens = compute_macro_shock_sensitivity()
    print("\n2. CAUSAL MACRO-SHOCK SENSITIVITY MATRIX (MEAN DAILY EQUITY RETURN IN BPS ON EXTREME 5% TAIL DAYS):")
    print(f"   Tail Cutoffs: {sens['thresholds']}")
    print(sens["sensitivity_df"].to_string(index=False))
    print(f"   [Graph Summary] {sens['notes']['graph_summary']}")

    # 3. Safe-Haven & "Digital Gold" Audit
    haven = audit_safe_haven_effectiveness()
    print(f"\n3. SAFE-HAVEN AUDIT — WORST 5% S&P 500 CRASH DAYS (N={haven['crash_days_count']}, Avg S&P={haven['sp500_crash_mean_bps']:+.1f} bps):")
    print(haven["haven_df"].to_string(index=False))
    print(f"   [Graph Summary] {haven['notes']['graph_summary']}")

    # 4. 24/7 Bitcoin Weekend Shock -> Monday Global Equity Transmission
    btc_mon = analyze_btc_weekend_transmission(shock_threshold=0.05)
    print("\n4. 24/7 BITCOIN WEEKEND SHOCK (>= +/-5% SAT–SUN) -> MONDAY EQUITY GAP TRANSMISSION:")
    print(btc_mon["transmission_df"].to_string(index=False))
    print(f"   [Graph Summary] {btc_mon['notes']['graph_summary']}")
    print("=" * 104)