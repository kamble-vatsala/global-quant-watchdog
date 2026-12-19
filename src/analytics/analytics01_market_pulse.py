"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase A — Analytics Module 1 of 7 (One Analytics = One File):
Global Market Pulse, Multi-Horizon Scorecard, Underwater Drawdowns & Risk-Return Animation

Reads strictly from data/global_quant_lakehouse.duckdb (read-only):
  1. get_global_scorecard()        : Multi-horizon returns (1D–10Y, Since 2015), AnnVol,
                                     Sharpe, Sortino, Calmar, MaxDD, CurrentDD & SMA200 Trend
  2. get_normalized_race_series()  : Base=100 normalized performance race & underwater drawdowns
                                     across selectable macro windows (COVID, 2022, 2024 Yen, 2025-26)
  3. get_risk_return_animation()   : Annual (2015–2026) Risk vs Return bubble frames sized by MaxDD
  4. get_us_23x5_microstructure()  : Pre- vs Post-Dec 6, 2026 Overnight vs Core Intraday vol split
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

# =============================================================================
# 1. CONSTANTS & PRESET WINDOWS
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

# Transparent global risk-free rate benchmark (4.25% annualized USD T-bill proxy)
RISK_FREE_RATE_ANNUAL = 0.0425

CORE_RACE_TICKERS = ["^GSPC", "^NDX", "^FTSE", "^GDAXI", "^N225", "^HSI", "^NSEI", "GC=F"]

MACRO_WINDOWS: dict[str, tuple[str | None, str | None, str]] = {
    "ALL": (None, None, "Full Horizon (2015–Present)"),
    "1Y": ("REL_365", None, "Trailing 1 Year"),
    "3Y": ("REL_1095", None, "Trailing 3 Years"),
    "5Y": ("REL_1826", None, "Trailing 5 Years"),
    "COVID_2020": ("2020-01-01", "2020-12-31", "2020 COVID-19 Shock & Stimulus Rally"),
    "RATES_2022": ("2022-01-01", "2022-12-31", "2022 Global Inflation & Fed Rate-Hike Shock"),
    "YEN_2024": ("2024-06-01", "2024-10-31", "Aug 2024 Yen Carry-Trade Unwind"),
    "MACRO_2025_26": ("2025-01-01", None, "2025–2026 Macro, Rates & Tariff Regime"),
}


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def _snap_prior_close(dates: pd.Series, closes: pd.Series, target_date: pd.Timestamp, max_gap_days: int = 14) -> float | None:
    """Strictly causal prior-date lookup (handles national holidays without future peeking)."""
    eligible = dates <= target_date
    if not eligible.any():
        return None
    idx = eligible[eligible].index[-1]
    found_date = dates.loc[idx]
    if (target_date - found_date).days > max_gap_days:
        return None
    val = float(closes.loc[idx])
    return val if val > 0 else None


def _calc_horizon_ret(
    dates: pd.Series,
    closes: pd.Series,
    latest_date: pd.Timestamp,
    latest_close: float,
    days_back: int,
    annualize: bool = False,
) -> float | None:
    """Absolute % return for <1Y; annualized CAGR % for >=1Y."""
    target = latest_date - pd.Timedelta(days=days_back)
    past_close = _snap_prior_close(dates, closes, target)
    if past_close is None or past_close <= 0:
        return None
    ratio = latest_close / past_close
    if annualize:
        years = days_back / 365.25
        return round(((ratio ** (1.0 / years)) - 1.0) * 100.0, 2)
    return round((ratio - 1.0) * 100.0, 2)


# =============================================================================
# 2. MULTI-HORIZON GLOBAL SCORECARD (ALL 35 ASSETS, FILTERABLE BY LAYER)
# =============================================================================
def get_global_scorecard(
    layer: str = "Equity_Index",
    rf_rate: float = RISK_FREE_RATE_ANNUAL,
) -> dict[str, Any]:
    """
    Computes multi-horizon returns (1D–10Y, Since 2015), Annualized Volatility,
    Sharpe, Sortino, Calmar, Max Drawdown, Current Drawdown, and SMA-200 Trend State
    using native trading-day history (zero holiday distortion).
    """
    con = _get_conn()
    try:
        where_clause = "" if layer == "All" else "WHERE d.Layer = ?"
        params = [] if layer == "All" else [layer]
        df = con.execute(
            f"""
            SELECT
                s.Ticker, s.AssetName, s.Layer, s.Region, s.TimezoneGroup,
                s.ReturnType, s.Is24x7, s.TradeDate, s.Close,
                s.DailyChange, s.DailyReturn, s.SMA200, s.DrawdownPct
            FROM silver_market_daily s
            JOIN dim_assets d ON s.Ticker = d.Ticker
            {where_clause}
            ORDER BY s.Ticker, s.TradeDate
            """,
            params,
        ).fetchdf()
    finally:
        con.close()

    if df.empty:
        return {"scorecard_df": pd.DataFrame(), "notes": {}}

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    rows: list[dict[str, Any]] = []

    for ticker, grp in df.groupby("Ticker", sort=False):
        g = grp.sort_values("TradeDate").reset_index(drop=True)
        dates = g["TradeDate"]
        closes = g["Close"]
        rets = g["DailyReturn"].dropna().to_numpy(dtype=np.float64)

        latest_row = g.iloc[-1]
        latest_date = pd.Timestamp(latest_row["TradeDate"])
        latest_close = float(latest_row["Close"])
        first_date = pd.Timestamp(g["TradeDate"].iloc[0])
        first_close = float(g["Close"].iloc[0])
        ret_type = str(latest_row["ReturnType"])
        is_price_asset = ret_type == "Price_Return"
        periods_per_yr = 365.0 if bool(latest_row["Is24x7"]) else 252.0

        # YTD anchor: last trading day of prior calendar year
        ytd_anchor = pd.Timestamp(year=latest_date.year - 1, month=12, day=31)
        ytd_close = _snap_prior_close(dates, closes, ytd_anchor, max_gap_days=14)
        ytd_pct = round(((latest_close / ytd_close) - 1.0) * 100.0, 2) if (is_price_asset and ytd_close) else None

        # Multi-horizon returns (strictly Price_Return assets)
        if is_price_asset:
            r_1d = round(float(latest_row["DailyReturn"]) * 100.0, 2) if pd.notna(latest_row["DailyReturn"]) else None
            r_1m = _calc_horizon_ret(dates, closes, latest_date, latest_close, 30, annualize=False)
            r_3m = _calc_horizon_ret(dates, closes, latest_date, latest_close, 91, annualize=False)
            r_6m = _calc_horizon_ret(dates, closes, latest_date, latest_close, 182, annualize=False)
            r_1y = _calc_horizon_ret(dates, closes, latest_date, latest_close, 365, annualize=True)
            r_3y = _calc_horizon_ret(dates, closes, latest_date, latest_close, 1095, annualize=True)
            r_5y = _calc_horizon_ret(dates, closes, latest_date, latest_close, 1826, annualize=True)
            r_10y = _calc_horizon_ret(dates, closes, latest_date, latest_close, 3652, annualize=True)

            total_years = max((latest_date - first_date).days / 365.25, 0.25)
            cagr_full = round((((latest_close / first_close) ** (1.0 / total_years)) - 1.0) * 100.0, 2)

            ann_vol = float(np.std(rets, ddof=1) * np.sqrt(periods_per_yr))
            ann_vol_pct = round(ann_vol * 100.0, 2)

            # Sharpe & Sortino (full-horizon geometric CAGR vs risk-free rate)
            cagr_dec = (latest_close / first_close) ** (1.0 / total_years) - 1.0
            sharpe = round((cagr_dec - rf_rate) / ann_vol, 2) if ann_vol > 1e-6 else None

            downside = rets[rets < 0.0]
            downside_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(periods_per_yr)) if len(downside) > 5 else np.nan
            sortino = round((cagr_dec - rf_rate) / downside_dev, 2) if (np.isfinite(downside_dev) and downside_dev > 1e-6) else None

            max_dd_pct = round(float(g["DrawdownPct"].min()) * 100.0, 2)
            curr_dd_pct = round(float(latest_row["DrawdownPct"]) * 100.0, 2)
            calmar = round(cagr_full / abs(max_dd_pct), 2) if max_dd_pct < -0.5 else None
        else:
            # ^VIX and ^TNX are risk/rate levels, not buy-and-hold equity returns
            r_1d = round(float(latest_row["DailyChange"]), 2) if pd.notna(latest_row["DailyChange"]) else None
            r_1m = r_3m = r_6m = r_1y = r_3y = r_5y = r_10y = cagr_full = None
            ann_vol_pct = sharpe = sortino = max_dd_pct = curr_dd_pct = calmar = None

        sma200 = float(latest_row["SMA200"]) if pd.notna(latest_row["SMA200"]) else None
        if sma200 is not None and sma200 > 0:
            dist_sma200_pct = round(((latest_close / sma200) - 1.0) * 100.0, 2)
            trend_state = "Above SMA200 (Uptrend)" if latest_close >= sma200 else "Below SMA200 (Downtrend)"
        else:
            dist_sma200_pct = None
            trend_state = "Insufficient History"

        rows.append(
            {
                "Ticker": ticker,
                "AssetName": str(latest_row["AssetName"]),
                "Layer": str(latest_row["Layer"]),
                "Region": str(latest_row["Region"]),
                "ReturnType": ret_type,
                "LatestDate": latest_date.strftime("%Y-%m-%d"),
                "LatestClose": round(latest_close, 2),
                "Ret_1D_Pct": r_1d,
                "Ret_1M_Pct": r_1m,
                "Ret_3M_Pct": r_3m,
                "Ret_6M_Pct": r_6m,
                "Ret_YTD_Pct": ytd_pct,
                "CAGR_1Y_Pct": r_1y,
                "CAGR_3Y_Pct": r_3y,
                "CAGR_5Y_Pct": r_5y,
                "CAGR_10Y_Pct": r_10y,
                "CAGR_Full_Pct": cagr_full,
                "AnnVol_Pct": ann_vol_pct,
                "Sharpe": sharpe,
                "Sortino": sortino,
                "MaxDD_Pct": max_dd_pct,
                "CurrentDD_Pct": curr_dd_pct,
                "Calmar": calmar,
                "Dist_SMA200_Pct": dist_sma200_pct,
                "TrendState": trend_state,
            }
        )

    sc_df = pd.DataFrame(rows)
    if "CAGR_Full_Pct" in sc_df.columns:
        sc_df = sc_df.sort_values(by=["CAGR_Full_Pct", "Ticker"], ascending=[False, True], na_position="last").reset_index(drop=True)

    # Dynamic Plain-English Insights
    priced = sc_df.dropna(subset=["CAGR_Full_Pct"])
    if not priced.empty:
        top_cagr = priced.iloc[0]
        top_sharpe = priced.dropna(subset=["Sharpe"]).sort_values("Sharpe", ascending=False).iloc[0]
        deepest_dd = priced.dropna(subset=["MaxDD_Pct"]).sort_values("MaxDD_Pct", ascending=True).iloc[0]
        above_200 = int((priced["Dist_SMA200_Pct"] >= 0).sum())
        key_insight = (
            f"Across {len(priced)} price-return assets in '{layer}', {top_cagr['AssetName']} ({top_cagr['Ticker']}) "
            f"leads long-run compounding at {top_cagr['CAGR_Full_Pct']}% CAGR (2015–2026), while "
            f"{top_sharpe['AssetName']} leads risk-adjusted efficiency (Sharpe {top_sharpe['Sharpe']}, "
            f"Sortino {top_sharpe['Sortino']}). Deepest historical drawdown hit {deepest_dd['AssetName']} "
            f"at {deepest_dd['MaxDD_Pct']}%. Currently, {above_200}/{len(priced)} assets trade above their 200-day SMA."
        )
        table_summary = (
            f"Short-term horizons (1M–6M, YTD) show strict Absolute % returns, while 1Y–10Y show annualized CAGR %. "
            f"Sharpe & Sortino ratios are benchmarked against a {rf_rate*100:.2f}% annualized risk-free hurdle."
        )
    else:
        key_insight = f"Loaded {len(sc_df)} assets in layer '{layer}'."
        table_summary = "No investable price-return assets in the selected filter."

    notes = {
        "finance_context": (
            "Global asset allocators never evaluate returns in isolation—compounding speed (CAGR) must be weighed "
            "against crash pain (Max Drawdown), downside volatility (Sortino), and structural trend health (200-day SMA)."
        ),
        "ds_methodology": (
            "Metrics are computed on native trading-day calendars (preventing holiday zero-padding from artificially "
            "depressing volatility), with causal <=14-day holiday lookback snapping and strict separation of level/yield "
            "gauges (^VIX, ^TNX) from investable Price-Return assets."
        ),
        "key_insight": key_insight,
        "table_summary": table_summary,
    }

    return {"layer": layer, "rf_rate_pct": round(rf_rate * 100.0, 2), "scorecard_df": sc_df, "notes": notes}


# =============================================================================
# 3. NORMALIZED PERFORMANCE RACE (BASE = 100) & UNDERWATER DRAWDOWNS
# =============================================================================
def get_normalized_race_series(
    tickers: list[str] | None = None,
    window: str = "ALL",
) -> dict[str, Any]:
    """
    Rebases selected global markets/gauges to 100 at the start of the chosen macro window
    and computes synchronized underwater drawdown curves on the Master Weekday Panel.
    """
    selected = tickers if tickers else CORE_RACE_TICKERS
    win_key = window if window in MACRO_WINDOWS else "ALL"
    start_spec, end_spec, win_label = MACRO_WINDOWS[win_key]

    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(selected))
        df = con.execute(
            f"""
            SELECT TradeDate, Ticker, AssetName, Region, Close_FFill
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({placeholders}) AND Close_FFill IS NOT NULL
            ORDER BY TradeDate, Ticker
            """,
            selected,
        ).fetchdf()
    finally:
        con.close()

    if df.empty:
        return {"window_label": win_label, "race_df": pd.DataFrame(), "summary_df": pd.DataFrame(), "notes": {}}

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    max_dt = df["TradeDate"].max()

    if start_spec and start_spec.startswith("REL_"):
        rel_days = int(start_spec.split("_")[1])
        start_dt = max_dt - pd.Timedelta(days=rel_days)
    elif start_spec:
        start_dt = pd.Timestamp(start_spec)
    else:
        start_dt = df["TradeDate"].min()

    end_dt = pd.Timestamp(end_spec) if end_spec else max_dt
    df = df[(df["TradeDate"] >= start_dt) & (df["TradeDate"] <= end_dt)].copy()

    # Pivot & rebase each series cleanly to 100 on its first valid date in the window
    piv = df.pivot(index="TradeDate", columns="Ticker", values="Close_FFill").sort_index()
    name_map = df.drop_duplicates("Ticker").set_index("Ticker")["AssetName"].to_dict()

    rebased_parts: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []

    for tk in [t for t in selected if t in piv.columns]:
        s = piv[tk].dropna()
        if len(s) < 2:
            continue
        base_val = float(s.iloc[0])
        rebased = (s / base_val) * 100.0
        peak = rebased.cummax()
        dd_pct = ((rebased / peak) - 1.0) * 100.0

        part = pd.DataFrame(
            {
                "TradeDate": s.index.strftime("%Y-%m-%d"),
                "Ticker": tk,
                "AssetName": name_map.get(tk, tk),
                "Indexed_100": np.round(rebased.to_numpy(), 2),
                "WindowDD_Pct": np.round(dd_pct.to_numpy(), 2),
            }
        )
        rebased_parts.append(part)

        summary_rows.append(
            {
                "Ticker": tk,
                "AssetName": name_map.get(tk, tk),
                "StartDate": s.index[0].strftime("%Y-%m-%d"),
                "EndDate": s.index[-1].strftime("%Y-%m-%d"),
                "WindowReturn_Pct": round(float(rebased.iloc[-1] - 100.0), 2),
                "WindowMaxDD_Pct": round(float(dd_pct.min()), 2),
                "EndIndexValue": round(float(rebased.iloc[-1]), 2),
            }
        )

    race_df = pd.concat(rebased_parts, ignore_index=True) if rebased_parts else pd.DataFrame()
    summary_df = pd.DataFrame(summary_rows).sort_values("WindowReturn_Pct", ascending=False).reset_index(drop=True)

    if not summary_df.empty:
        winner = summary_df.iloc[0]
        laggard = summary_df.iloc[-1]
        graph_summary = (
            f"Over '{win_label}', {winner['AssetName']} ({winner['Ticker']}) led the race at "
            f"{winner['WindowReturn_Pct']:+.2f}% (MaxDD {winner['WindowMaxDD_Pct']}%), whereas "
            f"{laggard['AssetName']} ({laggard['Ticker']}) lagged at {laggard['WindowReturn_Pct']:+.2f}% "
            f"(MaxDD {laggard['WindowMaxDD_Pct']}%)."
        )
    else:
        graph_summary = f"No aligned data available for window '{win_label}'."

    return {
        "window_key": win_key,
        "window_label": win_label,
        "race_df": race_df,
        "summary_df": summary_df,
        "notes": {
            "graph_summary": graph_summary,
            "table_summary": f"Window comparison spans {start_dt.strftime('%Y-%m-%d')} to {end_dt.strftime('%Y-%m-%d')} rebased to 100 on aligned weekdays.",
        },
    }


# =============================================================================
# 4. INTERACTIVE PLOTLY ANIMATION DATA: ANNUAL RISK-VS-RETURN BUBBLE RACE
# =============================================================================
def get_risk_return_animation(
    tickers: list[str] | None = None,
) -> dict[str, Any]:
    """
    Builds year-by-year (2015–2026) Risk (Annualized Volatility %) vs Return (%) bubble frames
    sized by intra-year Max Drawdown severity for Tab 1's interactive Plotly animation.
    """
    anim_tickers = tickers or [
        "^GSPC", "^NDX", "^FTSE", "^GDAXI", "^N225", "^HSI", "000001.SS", "^NSEI",
        "GC=F", "BZ=F", "SMH", "XLP",
    ]
    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(anim_tickers))
        df = con.execute(
            f"""
            SELECT Ticker, AssetName, Region, Layer, TradeDate, Close, DailyReturn
            FROM silver_market_daily
            WHERE Ticker IN ({placeholders})
            ORDER BY Ticker, TradeDate
            """,
            anim_tickers,
        ).fetchdf()
    finally:
        con.close()

    if df.empty:
        return {"frames_df": pd.DataFrame(), "notes": {}}

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    df["Year"] = df["TradeDate"].dt.year

    frame_rows: list[dict[str, Any]] = []
    for (year, ticker), grp in df.groupby(["Year", "Ticker"], sort=True):
        g = grp.sort_values("TradeDate")
        if len(g) < 15:
            continue
        first_c = float(g["Close"].iloc[0])
        last_c = float(g["Close"].iloc[-1])
        yr_ret_pct = ((last_c / first_c) - 1.0) * 100.0

        rets = g["DailyReturn"].dropna().to_numpy(dtype=np.float64)
        ann_vol_pct = float(np.std(rets, ddof=1) * np.sqrt(252.0) * 100.0) if len(rets) > 5 else 0.0

        intra_peak = g["Close"].cummax()
        intra_dd_pct = float(((g["Close"] / intra_peak) - 1.0).min() * 100.0)

        frame_rows.append(
            {
                "Year": int(year),
                "Ticker": ticker,
                "AssetName": str(g["AssetName"].iloc[0]),
                "Region": str(g["Region"].iloc[0]),
                "Layer": str(g["Layer"].iloc[0]),
                "AnnualReturn_Pct": round(yr_ret_pct, 2),
                "AnnualVol_Pct": round(ann_vol_pct, 2),
                "IntraYearMaxDD_Pct": round(intra_dd_pct, 2),
                "BubbleSize_DD": round(max(abs(intra_dd_pct), 4.0), 2),
            }
        )

    frames_df = pd.DataFrame(frame_rows).sort_values(["Year", "Ticker"]).reset_index(drop=True)
    latest_yr = int(frames_df["Year"].max())
    latest_slice = frames_df[frames_df["Year"] == latest_yr].sort_values("AnnualReturn_Pct", ascending=False)
    yr_top = latest_slice.iloc[0]
    yr_vol = latest_slice.sort_values("AnnualVol_Pct", ascending=False).iloc[0]

    notes = {
        "graph_summary": (
            f"Animated Risk-vs-Return quadrant tracks {frames_df['Ticker'].nunique()} global benchmarks across "
            f"{frames_df['Year'].nunique()} years ({frames_df['Year'].min()}–{latest_yr}). In {latest_yr}, "
            f"{yr_top['AssetName']} leads at {yr_top['AnnualReturn_Pct']:+.2f}% (Vol {yr_top['AnnualVol_Pct']}%), "
            f"while {yr_vol['AssetName']} recorded the highest turbulence ({yr_vol['AnnualVol_Pct']}% vol, "
            f"MaxDD {yr_vol['IntraYearMaxDD_Pct']}%)."
        )
    }

    return {"frames_df": frames_df, "notes": notes}


# =============================================================================
# 5. WALL STREET DEC 6, 2026 23x5 ERA MICROSTRUCTURE PULSE
# =============================================================================
def get_us_23x5_microstructure() -> dict[str, Any]:
    """
    Compares Overnight vs Core Intraday absolute return magnitudes and Overnight Volatility Share
    across US benchmarks (^GSPC, ^NDX, SPY, QQQ) before vs after Wall Street's Dec 6, 2026 23x5 launch.
    """
    con = _get_conn()
    try:
        df = con.execute(
            """
            SELECT
                Ticker,
                AssetName,
                CASE WHEN Is_US_23x5_Era THEN 'Post-Dec 6, 2026 (23x5 Era)' ELSE 'Pre-Dec 6, 2026 (Legacy)' END AS Regime,
                COUNT(*) AS Sessions,
                ROUND(AVG(ABS(OvernightReturn)) * 100.0, 3) AS AvgAbsOvernight_Pct,
                ROUND(AVG(ABS(CoreIntradayReturn)) * 100.0, 3) AS AvgAbsIntraday_Pct,
                ROUND(
                    100.0 * AVG(ABS(OvernightReturn)) /
                    NULLIF(AVG(ABS(OvernightReturn)) + AVG(ABS(CoreIntradayReturn)), 0),
                    1
                ) AS OvernightShare_Pct
            FROM silver_market_daily
            WHERE Ticker IN ('^GSPC', '^NDX', 'SPY', 'QQQ')
              AND OvernightReturn IS NOT NULL
              AND CoreIntradayReturn IS NOT NULL
            GROUP BY 1, 2, 3
            ORDER BY Ticker, Regime DESC
            """
        ).fetchdf()
    finally:
        con.close()

    notes = {
        "table_summary": (
            "Wall Street launched 23x5 weekday trading on Dec 6, 2026 (9 PM ET–8 PM ET) while keeping the Official "
            "Closing Price anchored at 4:00 PM ET. Tracking OvernightShare_Pct monitors whether global Asia/Europe "
            "news increasingly shifts US price discovery into the overnight gap versus core regular hours."
        )
    }
    return {"microstructure_df": df, "notes": notes}


# =============================================================================
# 6. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 98)
    print("ANALYTICS MODULE 1 OF 7 (analytics01_market_pulse.py) — STANDALONE TERMINAL AUDIT")
    print("=" * 98)

    # 1. Top-5 Global Equity Indices Multi-Horizon Scorecard
    eq_res = get_global_scorecard(layer="Equity_Index")
    cols_show = [
        "Ticker", "Region", "LatestClose", "Ret_1M_Pct", "Ret_YTD_Pct",
        "CAGR_1Y_Pct", "CAGR_5Y_Pct", "CAGR_Full_Pct", "AnnVol_Pct",
        "Sharpe", "Sortino", "MaxDD_Pct", "CurrentDD_Pct", "TrendState",
    ]
    print("\n1. TOP-5 GLOBAL EQUITY INDICES — MULTI-HORIZON SCORECARD (2015–2026):")
    print(eq_res["scorecard_df"][cols_show].to_string(index=False))
    print(f"\n   [Key Insight] {eq_res['notes']['key_insight']}")
    print(f"   [Table Summary] {eq_res['notes']['table_summary']}")

    # 2. Macro Stress Gauges & Sector ETFs Quick Snapshot
    sec_res = get_global_scorecard(layer="Sector_ETF")
    print("\n2. FIVE GLOBAL STOCK CATEGORIES (SECTOR / FACTOR ETFs):")
    print(sec_res["scorecard_df"][["Ticker", "AssetName", "Ret_YTD_Pct", "CAGR_3Y_Pct", "CAGR_Full_Pct", "Sharpe", "MaxDD_Pct", "TrendState"]].to_string(index=False))

    # 3. Normalized Base=100 Race Summary (Full Horizon & 2025-2026 Macro Window)
    race_full = get_normalized_race_series(window="ALL")
    race_recent = get_normalized_race_series(window="MACRO_2025_26")
    print(f"\n3. NORMALIZED RACE (BASE=100) — {race_recent['window_label']}:")
    print(race_recent["summary_df"].to_string(index=False))
    print(f"   [Graph Summary] {race_recent['notes']['graph_summary']}")

    # 4. Interactive Animation Dataset Check (Latest Year Snapshot)
    anim = get_risk_return_animation()
    latest_yr = int(anim["frames_df"]["Year"].max())
    print(f"\n4. PLOTLY RISK-RETURN ANIMATION CHECK ({anim['frames_df']['Year'].nunique()} Annual Frames | Latest Year = {latest_yr}):")
    print(
        anim["frames_df"][anim["frames_df"]["Year"] == latest_yr][
            ["Ticker", "Region", "AnnualReturn_Pct", "AnnualVol_Pct", "IntraYearMaxDD_Pct"]
        ].sort_values("AnnualReturn_Pct", ascending=False).to_string(index=False)
    )
    print(f"   [Graph Summary] {anim['notes']['graph_summary']}")

    # 5. Wall Street Dec 6, 2026 23x5 Era Microstructure Audit
    micro = get_us_23x5_microstructure()
    print("\n5. WALL STREET 23x5 ERA MICROSTRUCTURE PULSE (OVERNIGHT VS CORE INTRADAY):")
    print(micro["microstructure_df"].to_string(index=False))
    print(f"   [Table Summary] {micro['notes']['table_summary']}")
    print("=" * 98)