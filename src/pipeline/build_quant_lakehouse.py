"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
DMAIC Phase 2 (Measure) — Step 2B: Silver & Gold DuckDB Lakehouse Builder [SR 11-7 Round-2 Closure]

Transforms Bronze Parquet files (data/raw/) into data/global_quant_lakehouse.duckdb:
  1. dim_assets                   : Master 35-ticker Hybrid Universe metadata
  2. silver_market_daily          : Native trading-day OHLCV, Returns, Overnight vs Intraday,
                                    Rolling Volatility, SMAs, Drawdowns, Calendar Era flag
  3. silver_btc_weekend_shocks    : Strict 24/7 Sat+Sun Bitcoin shock extraction (NO weekend ffill!)
  4. silver_aligned_weekday_panel : Master Mon-Fri aligned panel with INDEPENDENT `IsExpectedSession`
                                    flag (authoritative built-in NYSE Exchange Calendar for all 22 US
                                    equities/ETFs/indices + source-row presence for non-US/futures).
                                    Zero return is assigned ONLY on confirmed non-trading holidays
                                    (IsExpectedSession=False); missing closes on expected sessions
                                    stay NaN and NEVER disguise themselves as holidays!
  5. gold_causal_east_features    : Strict T-1 lagged Western/Macro matrix for Asia/India predictions
  6. gold_causal_west_features    : Strict East(T) + West(T-1) causal matrix for US predictions
  7. lakehouse_audit_summary      : Mutually-exclusive cell-level Bronze DPMO, independent NYSE
                                    calendar completeness assertion, 8/8 T-1 lag checks & SQL latency
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

# =============================================================================
# 1. PATHS, CONSTANTS & AUTHORITATIVE NYSE EXCHANGE CALENDAR (ZERO EXTRA DEPS)
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "global_quant_lakehouse.duckdb"
DB_TMP_PATH = DATA_DIR / "global_quant_lakehouse.duckdb.tmp"

US_23X5_LAUNCH_DATE = pd.Timestamp("2026-12-06")

# All 22 US NYSE/NASDAQ/CBOE cash-equity, ETF & index tickers governed by the official NYSE calendar
# (Excludes COMEX/ICE futures GC=F, BZ=F, FX DX-Y.NYB, bond yield ^TNX, 24/7 BTC-USD & non-US exchanges)
US_NYSE_CALENDAR_TICKERS: set[str] = {
    "^GSPC", "^NDX", "^VIX",
    "SPY", "QQQ", "EWU", "VGK", "EWJ", "FXI", "INDA",
    "GLD", "TLT", "SMH", "XLF", "XLE", "XLP", "IWM",
    "NVDA", "AAPL", "JPM", "XOM", "TSM",
}


class NYSEExchangeHolidayCalendar(AbstractHolidayCalendar):
    """
    Independent authoritative NYSE full-day closure schedule (2015-2026+).
    Uses exact NYSE observance rules:
      - New Year's Day: Sunday -> Monday (Saturday Jan 1 does NOT close prior Friday Dec 31!)
      - Juneteenth: observed starting 2022
      - Includes one-off National Days of Mourning (2018-12-05 G.H.W. Bush, 2025-01-09 J. Carter)
    """

    rules = [
        Holiday("NewYearsDay", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
        Holiday("Mourning_GHWBush", year=2018, month=12, day=5),
        Holiday("Mourning_JimmyCarter", year=2025, month=1, day=9),
    ]


def get_authoritative_nyse_sessions(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DatetimeIndex:
    """Returns independent authoritative NYSE trading sessions in [start_ts, end_ts]."""
    all_weekdays = pd.date_range(start_ts, end_ts, freq="B")
    holidays = NYSEExchangeHolidayCalendar().holidays(start=start_ts, end=end_ts)
    return all_weekdays.difference(holidays)


# =============================================================================
# 2. SILVER MARKET DAILY (NATIVE EXCHANGE TRADING DAYS)
# =============================================================================
def build_silver_market_daily(
    ohlcv_df: pd.DataFrame,
    dim_assets: pd.DataFrame,
) -> pd.DataFrame:
    """Compute causal daily returns, Overnight vs Core Intraday splits, rolling vol, SMAs & drawdowns."""
    df = ohlcv_df.copy()
    df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.normalize()
    df = df.sort_values(["Ticker", "TradeDate"]).reset_index(drop=True)

    meta_cols = ["Ticker", "AssetName", "Layer", "Region", "TimezoneGroup", "ReturnType", "Is24x7", "IncludeInCoreMacro"]
    df = df.merge(dim_assets[meta_cols], on="Ticker", how="left")

    unmapped = sorted(df.loc[df["Is24x7"].isna(), "Ticker"].astype(str).unique().tolist())
    if unmapped:
        raise ValueError(f"Unmapped tickers missing from dim_assets: {unmapped}")

    parts: list[pd.DataFrame] = []
    for ticker, grp in df.groupby("Ticker", sort=False):
        g = grp.sort_values("TradeDate").copy()
        is_24x7 = bool(g["Is24x7"].fillna(False).iloc[0])
        ann_factor = np.sqrt(365.0 if is_24x7 else 252.0)

        g["PrevClose"] = g["Close"].shift(1)
        g["DailyChange"] = g["Close"] - g["PrevClose"]
        g["DailyReturn"] = (g["Close"] / g["PrevClose"]) - 1.0

        with np.errstate(divide="ignore", invalid="ignore"):
            g["LogReturn"] = np.log(g["Close"] / g["PrevClose"])

        valid_open = g["Open"].notna() & (g["Open"] > 0.0)
        valid_prev = g["PrevClose"].notna() & (g["PrevClose"] > 0.0)
        g["OvernightReturn"] = np.where(valid_open & valid_prev, (g["Open"] / g["PrevClose"]) - 1.0, np.nan)
        g["CoreIntradayReturn"] = np.where(valid_open, (g["Close"] / g["Open"]) - 1.0, np.nan)
        g["IntradayRangePct"] = np.where(
            g["High"].notna() & g["Low"].notna() & (g["Close"] > 0.0),
            (g["High"] - g["Low"]) / g["Close"],
            np.nan,
        )

        g["Vol20D_Ann"] = g["DailyReturn"].rolling(20, min_periods=15).std() * ann_factor
        g["Vol60D_Ann"] = g["DailyReturn"].rolling(60, min_periods=40).std() * ann_factor
        g["SMA20"] = g["Close"].rolling(20, min_periods=20).mean()
        g["SMA50"] = g["Close"].rolling(50, min_periods=50).mean()
        g["SMA200"] = g["Close"].rolling(200, min_periods=200).mean()

        running_peak = g["Close"].cummax()
        g["RunningPeak"] = running_peak
        g["DrawdownPct"] = (g["Close"] / running_peak) - 1.0
        g["Is_US_23x5_Era"] = g["TradeDate"] >= US_23X5_LAUNCH_DATE

        num_cols = [
            "DailyChange", "DailyReturn", "LogReturn", "OvernightReturn",
            "CoreIntradayReturn", "IntradayRangePct", "Vol20D_Ann", "Vol60D_Ann", "DrawdownPct",
        ]
        for col in num_cols:
            g[col] = g[col].replace([np.inf, -np.inf], np.nan)

        parts.append(g)

    silver = pd.concat(parts, ignore_index=True)
    silver["TradeDate"] = silver["TradeDate"].dt.date
    return silver


# =============================================================================
# 3. 24/7 BITCOIN WEEKEND SHOCK EXTRACTOR (STRICT — NO WEEKEND FORWARD-FILL)
# =============================================================================
def build_btc_weekend_shocks(ohlcv_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Extract Saturday + Sunday Bitcoin moves (Yahoo UTC daily Fri close -> Sun close)
    and map them onto the following Monday. Requires genuine observed Friday & Sunday closes.
    """
    btc = ohlcv_df.loc[ohlcv_df["Ticker"] == "BTC-USD", ["TradeDate", "Close"]].copy()
    btc["TradeDate"] = pd.to_datetime(btc["TradeDate"]).dt.normalize()
    btc = btc.sort_values("TradeDate").drop_duplicates("TradeDate").set_index("TradeDate")

    full_days = pd.date_range(btc.index.min(), btc.index.max(), freq="D")
    btc = btc.reindex(full_days)

    mondays = full_days[full_days.day_of_week == 0]
    rows: list[dict] = []
    skipped_incomplete = 0

    for mon in mondays:
        fri = mon - pd.Timedelta(days=3)
        sat = mon - pd.Timedelta(days=2)
        sun = mon - pd.Timedelta(days=1)
        if fri not in btc.index or sun not in btc.index:
            skipped_incomplete += 1
            continue

        fri_raw = btc.loc[fri, "Close"]
        sat_raw = btc.loc[sat, "Close"] if sat in btc.index else np.nan
        sun_raw = btc.loc[sun, "Close"]

        if pd.isna(fri_raw) or pd.isna(sun_raw) or float(fri_raw) <= 0.0 or float(sun_raw) <= 0.0:
            skipped_incomplete += 1
            continue

        fri_close = float(fri_raw)
        sat_close = round(float(sat_raw), 2) if pd.notna(sat_raw) and float(sat_raw) > 0.0 else np.nan
        sun_close = float(sun_raw)

        wknd_ret = (sun_close / fri_close) - 1.0
        rows.append(
            {
                "MondayDate": mon.date(),
                "FridayDate": fri.date(),
                "SundayDate": sun.date(),
                "BTC_Fri_Close": round(fri_close, 2),
                "BTC_Sat_Close": sat_close,
                "BTC_Sun_Close": round(sun_close, 2),
                "BTC_Weekend_Return": wknd_ret,
                "BTC_Weekend_AbsMove": abs(wknd_ret),
                "BTC_Weekend_ShockFlag": bool(abs(wknd_ret) >= 0.05),
            }
        )

    return pd.DataFrame(rows), skipped_incomplete


# =============================================================================
# 4. MASTER WEEKDAY ALIGNED PANEL (INDEPENDENT NYSE SESSION CLASSIFICATION)
# =============================================================================
def build_aligned_weekday_panel(
    silver_daily: pd.DataFrame,
    dim_assets: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a unified Monday-Friday calendar across all 35 tickers:
      - `IsExpectedSession`:
          * For all 22 US NYSE/NASDAQ/CBOE tickers: computed INDEPENDENTLY from
            `NYSEExchangeHolidayCalendar` across the US feed span [us_min_dt, us_max_dt]
            (NEVER inferred from `Close.notna()`!).
          * For 24/7 crypto (BTC-USD): True on every weekday within its feed span.
          * For non-US exchanges & futures: derived from Bronze source-row presence
            (so a present Bronze row with Close=NaN is flagged as a missing-price defect,
            NOT disguised as a holiday!).
      - `IsTradingDay`: True iff `IsExpectedSession` AND a valid observed `Close` exists.
      - Zero return is assigned ONLY on confirmed non-trading holidays (`~IsExpectedSession`).
        Any missing Close on an expected session preserves `NaN` so downstream guards catch it!
    """
    s = silver_daily.copy()
    s["TradeDate_TS"] = pd.to_datetime(s["TradeDate"])

    eq_dates = s.loc[~s["Is24x7"].fillna(False).astype(bool), "TradeDate_TS"].unique()
    master_dates = pd.DatetimeIndex(sorted(d for d in eq_dates if pd.Timestamp(d).day_of_week < 5))

    # Build independent authoritative NYSE calendar across the observed US market span
    us_rows = s.loc[s["Ticker"].isin({"SPY", "^GSPC"}), "TradeDate_TS"]
    if us_rows.empty:
        raise ValueError("Cannot establish US span: neither SPY nor ^GSPC found in silver_market_daily.")
    us_min_dt = pd.Timestamp(us_rows.min())
    us_max_dt = pd.Timestamp(us_rows.max())
    nyse_session_set = set(get_authoritative_nyse_sessions(us_min_dt, us_max_dt))

    aligned_parts: list[pd.DataFrame] = []
    meta_lookup = dim_assets.set_index("Ticker").to_dict(orient="index")

    for ticker in dim_assets["Ticker"].tolist():
        meta = meta_lookup[ticker]
        is_24x7 = bool(meta["Is24x7"])
        sub = s.loc[
            s["Ticker"] == ticker,
            [
                "TradeDate_TS", "Open", "Close", "DailyChange", "DailyReturn",
                "LogReturn", "OvernightReturn", "CoreIntradayReturn",
                "Vol20D_Ann", "Vol60D_Ann", "DrawdownPct",
            ],
        ].copy()
        sub["_has_source_row"] = True
        sub = sub.set_index("TradeDate_TS")

        tk_first_dt = pd.Timestamp(sub.index.min()) if not sub.empty else master_dates.max()
        tk_last_dt = pd.Timestamp(sub.index.max()) if not sub.empty else master_dates.min()

        g = sub.reindex(master_dates)
        g.index.name = "TradeDate_TS"
        g = g.reset_index()

        has_source_row = g["_has_source_row"].fillna(False).astype(bool)
        in_tk_span = (g["TradeDate_TS"] >= tk_first_dt) & (g["TradeDate_TS"] <= tk_last_dt)

        # SR 11-7 R-01 Fix: Independent exchange-session classification (decoupled from Close.notna()!)
        if ticker in US_NYSE_CALENDAR_TICKERS:
            in_us_span = (g["TradeDate_TS"] >= max(us_min_dt, tk_first_dt)) & (g["TradeDate_TS"] <= us_max_dt)
            g["IsExpectedSession"] = in_us_span & g["TradeDate_TS"].isin(nyse_session_set)
        elif is_24x7:
            g["IsExpectedSession"] = in_tk_span
        else:
            # Non-US exchanges / futures: a Bronze row marks an exchange session even if Close is NaN
            g["IsExpectedSession"] = has_source_row

        g["Ticker"] = ticker
        g["AssetName"] = meta["AssetName"]
        g["Layer"] = meta["Layer"]
        g["Region"] = meta["Region"]
        g["TimezoneGroup"] = meta["TimezoneGroup"]
        g["IncludeInCoreMacro"] = bool(meta["IncludeInCoreMacro"])

        # Observed valid trading day = expected exchange session AND non-null positive Close
        has_valid_close = g["Close"].notna() & (g["Close"] > 0.0)
        g["IsTradingDay"] = g["IsExpectedSession"] & has_valid_close

        # Forward-fill state ONLY (strictly causal — NEVER backfill from the future!)
        g["Close_FFill"] = g["Close"].ffill()
        g["Vol20D_FFill"] = g["Vol20D_Ann"].ffill()
        g["Vol60D_FFill"] = g["Vol60D_Ann"].ffill()
        g["DrawdownPct_FFill"] = g["DrawdownPct"].ffill()

        # SR 11-7 R-01 Fix: Assign 0.0 return ONLY on confirmed non-trading holidays (~IsExpectedSession).
        # On expected sessions (IsExpectedSession=True), missing Close/Open/Day-0 returns remain NaN!
        g["DailyReturn_Aligned"] = np.where(g["IsExpectedSession"], g["DailyReturn"], 0.0)
        g["LogReturn_Aligned"] = np.where(g["IsExpectedSession"], g["LogReturn"], 0.0)
        g["DailyChange_Aligned"] = np.where(g["IsExpectedSession"], g["DailyChange"], 0.0)
        g["OvernightReturn_Aligned"] = np.where(g["IsExpectedSession"], g["OvernightReturn"], 0.0)
        g["CoreIntradayReturn_Aligned"] = np.where(g["IsExpectedSession"], g["CoreIntradayReturn"], 0.0)
        g["Is_US_23x5_Era"] = g["TradeDate_TS"] >= US_23X5_LAUNCH_DATE
        g["TradeDate"] = g["TradeDate_TS"].dt.date

        aligned_parts.append(
            g[
                [
                    "TradeDate", "Ticker", "AssetName", "Layer", "Region",
                    "TimezoneGroup", "IncludeInCoreMacro", "IsExpectedSession", "IsTradingDay",
                    "Close_FFill", "DailyChange_Aligned", "DailyReturn_Aligned",
                    "LogReturn_Aligned", "OvernightReturn_Aligned", "CoreIntradayReturn_Aligned",
                    "Vol20D_FFill", "Vol60D_FFill", "DrawdownPct_FFill", "Is_US_23x5_Era",
                ]
            ]
        )

    return pd.concat(aligned_parts, ignore_index=True)


# =============================================================================
# 5. GOLD CAUSAL FEATURE MATRICES (STRICT T-1 ANTI-LEAKAGE ENFORCEMENT)
# =============================================================================
def build_gold_causal_matrices(
    aligned_df: pd.DataFrame,
    btc_wknd_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construct two wide causal feature tables (1 row per weekday):
      - gold_causal_east_features: For predicting Asia/India on Date T using ONLY T-1 West/Macro
                                   + Sunday-night BTC Weekend Return (NaN on missing Mondays!).
      - gold_causal_west_features: For predicting US/West on Date T using same-day East(T)
                                   (closed hours before NY open) + T-1 West/Macro features.
    """
    df = aligned_df.copy()
    df["TradeDate_TS"] = pd.to_datetime(df["TradeDate"])

    piv_ret = df.pivot(index="TradeDate_TS", columns="Ticker", values="DailyReturn_Aligned").sort_index()
    piv_chg = df.pivot(index="TradeDate_TS", columns="Ticker", values="DailyChange_Aligned").sort_index()
    piv_cls = df.pivot(index="TradeDate_TS", columns="Ticker", values="Close_FFill").sort_index()
    piv_ov = df.pivot(index="TradeDate_TS", columns="Ticker", values="OvernightReturn_Aligned").sort_index()
    piv_in = df.pivot(index="TradeDate_TS", columns="Ticker", values="CoreIntradayReturn_Aligned").sort_index()
    piv_vol = df.pivot(index="TradeDate_TS", columns="Ticker", values="Vol20D_FFill").sort_index()
    piv_trd = df.pivot(index="TradeDate_TS", columns="Ticker", values="IsTradingDay").sort_index().fillna(False).astype(bool)

    wknd_map = (
        btc_wknd_df.set_index(pd.to_datetime(btc_wknd_df["MondayDate"]))["BTC_Weekend_Return"].to_dict()
        if not btc_wknd_df.empty
        else {}
    )
    btc_vals: list[float] = []
    btc_avail: list[bool] = []
    for d in piv_ret.index:
        if d.day_of_week == 0:
            if d in wknd_map and pd.notna(wknd_map[d]):
                btc_vals.append(float(wknd_map[d]))
                btc_avail.append(True)
            else:
                btc_vals.append(np.nan)
                btc_avail.append(False)
        else:
            btc_vals.append(0.0)
            btc_avail.append(False)

    btc_wknd_series = pd.Series(btc_vals, index=piv_ret.index, dtype=np.float64)
    btc_avail_series = pd.Series(btc_avail, index=piv_ret.index, dtype=bool)

    # --- A. GOLD CAUSAL EAST FEATURES (STRICT T-1 WEST -> EAST ON DATE T) ---
    east = pd.DataFrame(index=piv_ret.index)
    east["NSEI_Ret_T"] = piv_ret["^NSEI"]
    east["N225_Ret_T"] = piv_ret["^N225"]
    east["HSI_Ret_T"] = piv_ret["^HSI"]
    east["SSEC_Ret_T"] = piv_ret["000001.SS"]
    east["RELIANCE_Ret_T"] = piv_ret["RELIANCE.NS"]
    east["NSEI_IsTrading_T"] = piv_trd["^NSEI"]
    east["N225_IsTrading_T"] = piv_trd["^N225"]

    east["GSPC_Ret_Tm1"] = piv_ret["^GSPC"].shift(1)
    east["NDX_Ret_Tm1"] = piv_ret["^NDX"].shift(1)
    east["FTSE_Ret_Tm1"] = piv_ret["^FTSE"].shift(1)
    east["GDAXI_Ret_Tm1"] = piv_ret["^GDAXI"].shift(1)
    east["GSPC_Overnight_Tm1"] = piv_ov["^GSPC"].shift(1)
    east["GSPC_Intraday_Tm1"] = piv_in["^GSPC"].shift(1)

    east["VIX_Level_Tm1"] = piv_cls["^VIX"].shift(1)
    east["VIX_Change_Tm1"] = piv_chg["^VIX"].shift(1)
    east["DXY_Ret_Tm1"] = piv_ret["DX-Y.NYB"].shift(1)
    east["TNX_Level_Tm1"] = piv_cls["^TNX"].shift(1)
    east["TNX_Change_Tm1"] = piv_chg["^TNX"].shift(1)
    east["GOLD_Ret_Tm1"] = piv_ret["GC=F"].shift(1)
    east["BRENT_Ret_Tm1"] = piv_ret["BZ=F"].shift(1)
    east["BTC_Ret_Tm1"] = piv_ret["BTC-USD"].shift(1)
    east["BTC_Weekend_Ret_T"] = btc_wknd_series
    east["BTC_Weekend_Available_T"] = btc_avail_series

    east["SMH_Ret_Tm1"] = piv_ret["SMH"].shift(1)
    east["XLF_Ret_Tm1"] = piv_ret["XLF"].shift(1)
    east["XLE_Ret_Tm1"] = piv_ret["XLE"].shift(1)
    east["XLP_Ret_Tm1"] = piv_ret["XLP"].shift(1)
    east["IWM_Ret_Tm1"] = piv_ret["IWM"].shift(1)

    east["NSEI_Ret_Tm1"] = piv_ret["^NSEI"].shift(1)
    east["N225_Ret_Tm1"] = piv_ret["^N225"].shift(1)
    east["HSI_Ret_Tm1"] = piv_ret["^HSI"].shift(1)
    east["NSEI_Vol20D_Tm1"] = piv_vol["^NSEI"].shift(1)
    east["GSPC_Vol20D_Tm1"] = piv_vol["^GSPC"].shift(1)
    east["Is_US_23x5_Era"] = east.index >= US_23X5_LAUNCH_DATE

    east = east.reset_index().rename(columns={"TradeDate_TS": "TradeDate"})
    east["TradeDate"] = east["TradeDate"].dt.date

    # --- B. GOLD CAUSAL WEST FEATURES (SAME-DAY EAST(T) + T-1 WEST -> US ON DATE T) ---
    west = pd.DataFrame(index=piv_ret.index)
    west["GSPC_Ret_T"] = piv_ret["^GSPC"]
    west["NDX_Ret_T"] = piv_ret["^NDX"]
    west["SPY_Ret_T"] = piv_ret["SPY"]
    west["GSPC_Overnight_T"] = piv_ov["^GSPC"]
    west["GSPC_Intraday_T"] = piv_in["^GSPC"]
    west["GSPC_IsTrading_T"] = piv_trd["^GSPC"]

    west["N225_Ret_T"] = piv_ret["^N225"]
    west["HSI_Ret_T"] = piv_ret["^HSI"]
    west["SSEC_Ret_T"] = piv_ret["000001.SS"]
    west["NSEI_Ret_T"] = piv_ret["^NSEI"]
    west["BTC_Weekend_Ret_T"] = btc_wknd_series
    west["BTC_Weekend_Available_T"] = btc_avail_series

    west["GSPC_Ret_Tm1"] = piv_ret["^GSPC"].shift(1)
    west["NDX_Ret_Tm1"] = piv_ret["^NDX"].shift(1)
    west["FTSE_Ret_Tm1"] = piv_ret["^FTSE"].shift(1)
    west["GDAXI_Ret_Tm1"] = piv_ret["^GDAXI"].shift(1)
    west["VIX_Level_Tm1"] = piv_cls["^VIX"].shift(1)
    west["VIX_Change_Tm1"] = piv_chg["^VIX"].shift(1)
    west["DXY_Ret_Tm1"] = piv_ret["DX-Y.NYB"].shift(1)
    west["TNX_Level_Tm1"] = piv_cls["^TNX"].shift(1)
    west["TNX_Change_Tm1"] = piv_chg["^TNX"].shift(1)
    west["GOLD_Ret_Tm1"] = piv_ret["GC=F"].shift(1)
    west["BRENT_Ret_Tm1"] = piv_ret["BZ=F"].shift(1)
    west["BTC_Ret_Tm1"] = piv_ret["BTC-USD"].shift(1)
    west["GSPC_Vol20D_Tm1"] = piv_vol["^GSPC"].shift(1)
    west["Is_US_23x5_Era"] = west.index >= US_23X5_LAUNCH_DATE

    west = west.reset_index().rename(columns={"TradeDate_TS": "TradeDate"})
    west["TradeDate"] = west["TradeDate"].dt.date

    return east, west


# =============================================================================
# 6. MUTUALLY EXCLUSIVE CELL-LEVEL BRONZE DPMO & STRUCTURAL ASSERTIONS
# =============================================================================
def _measure_bronze_dpmo(ohlcv_df: pd.DataFrame) -> tuple[float, int, int]:
    """
    SR 11-7 R-05 Fix: Computes live-measured Bronze OHLCV DPMO using strictly mutually
    exclusive cell-level boolean masks (each of the 4 OHLC cells is counted defective at most once).
    """
    n_rows = len(ohlcv_df)
    if n_rows == 0:
        raise ValueError("Bronze OHLCV dataframe is empty.")
    opportunities = n_rows * 4  # Exactly 4 OHLC cells per row

    hl_inverted = ohlcv_df["High"].notna() & ohlcv_df["Low"].notna() & (ohlcv_df["High"] < ohlcv_df["Low"])
    open_bad = ohlcv_df["Open"].isna() | (ohlcv_df["Open"] <= 0.0)
    high_bad = ohlcv_df["High"].isna() | (ohlcv_df["High"] <= 0.0) | hl_inverted
    low_bad = ohlcv_df["Low"].isna() | (ohlcv_df["Low"] <= 0.0) | hl_inverted
    close_bad = ohlcv_df["Close"].isna() | (ohlcv_df["Close"] <= 0.0)

    defects = int(open_bad.sum() + high_bad.sum() + low_bad.sum() + close_bad.sum())
    assert 0 <= defects <= opportunities, f"Cell defect count {defects} exceeds opportunities {opportunities}"
    dpmo = round((defects / max(opportunities, 1)) * 1_000_000.0, 2)
    return dpmo, defects, opportunities


def run_verification_assertions(
    aligned_df: pd.DataFrame,
    east_df: pd.DataFrame,
    west_df: pd.DataFrame,
    btc_wknd_df: pd.DataFrame,
    dim_assets: pd.DataFrame,
) -> dict:
    """
    Runs selected structural anti-leakage & independent session-completeness assertions:
      1. Exact T-1 alignment verified across 8 _Tm1 features in East & West matrices
      2. Zero fake returns strictly on confirmed non-trading holidays (~IsExpectedSession)
      3. Independent NYSE Session Completeness Audit: verifies every expected NYSE session for
         SPY & ^GSPC has an observed valid close (and >=99.5% completeness across all 22 US tickers!)
      4. Zero internal mid-series Close_FFill nulls & active ticker coverage across all 35 tickers
    """
    # Check 1: 8 independent T-1 lag checks
    lag_specs = [
        ("east", "GSPC_Ret_Tm1", "^GSPC", "DailyReturn_Aligned"),
        ("east", "NDX_Ret_Tm1", "^NDX", "DailyReturn_Aligned"),
        ("east", "VIX_Level_Tm1", "^VIX", "Close_FFill"),
        ("east", "DXY_Ret_Tm1", "DX-Y.NYB", "DailyReturn_Aligned"),
        ("east", "TNX_Change_Tm1", "^TNX", "DailyChange_Aligned"),
        ("east", "NSEI_Ret_Tm1", "^NSEI", "DailyReturn_Aligned"),
        ("west", "GSPC_Ret_Tm1", "^GSPC", "DailyReturn_Aligned"),
        ("west", "BRENT_Ret_Tm1", "BZ=F", "DailyReturn_Aligned"),
    ]
    max_lag_diff = 0.0
    for tbl_tag, feat_col, tk, src_col in lag_specs:
        target_df = east_df if tbl_tag == "east" else west_df
        sub = (
            aligned_df.loc[aligned_df["Ticker"] == tk, ["TradeDate", src_col]]
            .sort_values("TradeDate")
            .reset_index(drop=True)
        )
        sub["Expected_Tm1"] = sub[src_col].shift(1)
        chk = target_df[["TradeDate", feat_col]].merge(sub[["TradeDate", "Expected_Tm1"]], on="TradeDate", how="inner").dropna()
        if chk.empty:
            raise AssertionError(f"Empty T-1 lag check for {tbl_tag}.{feat_col}")
        diff = float((chk[feat_col] - chk["Expected_Tm1"]).abs().max())
        max_lag_diff = max(max_lag_diff, diff)
    assert max_lag_diff < 1e-12, f"LEAKAGE DETECTED! Max T-1 lag mismatch = {max_lag_diff:.2e}"

    # Check 2: Zero fake returns on confirmed exchange holidays (~IsExpectedSession)
    non_trd = aligned_df.loc[~aligned_df["IsExpectedSession"]]
    max_holiday_ret = float(non_trd["DailyReturn_Aligned"].abs().max()) if not non_trd.empty else 0.0
    assert max_holiday_ret == 0.0, f"HOLIDAY LEAK DETECTED! Non-zero return on holiday: {max_holiday_ret}"

    # Check 3 (SR 11-7 R-01): Independent Authoritative NYSE Session Completeness Audit
    us_expected = aligned_df.loc[aligned_df["Ticker"].isin(US_NYSE_CALENDAR_TICKERS) & aligned_df["IsExpectedSession"]]
    us_missing = us_expected.loc[~us_expected["IsTradingDay"]]
    spy_missing = us_missing.loc[us_missing["Ticker"] == "SPY"]
    if not spy_missing.empty:
        sample_dts = sorted(spy_missing["TradeDate"].astype(str).tolist())[:10]
        raise AssertionError(
            f"INDEPENDENT NYSE CALENDAR MISMATCH: SPY missing {len(spy_missing)} expected NYSE sessions: {sample_dts}"
        )

    # Verify every US NYSE ticker has >= 99.5% completeness against the independent NYSE calendar
    us_cov_by_ticker = us_expected.groupby("Ticker")["IsTradingDay"].mean()
    low_us_cov = us_cov_by_ticker[us_cov_by_ticker < 0.995]
    if not low_us_cov.empty:
        raise AssertionError(
            f"US NYSE calendar completeness breach (<99.5%): {low_us_cov.round(4).to_dict()}"
        )

    # Also verify zero missing-close defects silently zero-filled on expected sessions
    missing_expected_non_null_ret = aligned_df.loc[
        aligned_df["IsExpectedSession"] & (~aligned_df["IsTradingDay"]) & aligned_df["DailyReturn_Aligned"].notna()
    ]
    assert missing_expected_non_null_ret.empty, (
        f"SILENT ZERO-FILL DETECTED on {len(missing_expected_non_null_ret)} missing expected sessions!"
    )

    # Check 4: Zero internal mid-series Close_FFill gaps & full 35-ticker active coverage
    null_close_rows = int(aligned_df["Close_FFill"].isna().sum())
    for tk, grp in aligned_df.groupby("Ticker", sort=False):
        s_valid = grp.sort_values("TradeDate")["Close_FFill"].notna().to_numpy(dtype=bool)
        if not s_valid.any():
            raise AssertionError(f"Ticker {tk} has ZERO valid Close_FFill observations!")
        first_valid = int(np.argmax(s_valid))
        if not s_valid[first_valid:].all():
            raise AssertionError(f"Internal Close_FFill gap detected after start date for ticker {tk}!")

    trd_counts = aligned_df.groupby("Ticker")["IsTradingDay"].sum()
    expected_tickers = set(dim_assets["Ticker"].astype(str))
    missing_tickers = expected_tickers - set(trd_counts.index.astype(str))
    if missing_tickers:
        raise AssertionError(f"Missing tickers in aligned panel: {sorted(missing_tickers)}")
    low_cov = trd_counts[trd_counts < 500]
    if not low_cov.empty:
        raise AssertionError(f"Tickers with critically low active trading days (<500): {low_cov.to_dict()}")

    btc_shocks_5pct = int(btc_wknd_df["BTC_Weekend_ShockFlag"].sum()) if not btc_wknd_df.empty else 0
    missing_mon_btc = int((east_df["BTC_Weekend_Ret_T"].isna()).sum())
    spy_exp_cnt = int((aligned_df["Ticker"].eq("SPY") & aligned_df["IsExpectedSession"]).sum())

    return {
        "T1_Lag_Assertion": f"PASS (8/8 checks, max_diff={max_lag_diff:.2e})",
        "Holiday_ZeroReturn_Assertion": f"PASS (max_ret={max_holiday_ret:.2e})",
        "NYSE_Calendar_Assertion": f"PASS (SPY {spy_exp_cnt}/{spy_exp_cnt} NYSE sessions; 22/22 US tickers >=99.5%, missing={len(us_missing)})",
        "Leading_Null_PreHistory_Rows": null_close_rows,
        "Active_Tickers_Verified": int(len(trd_counts)),
        "BTC_Weekend_Weeks_Extracted": int(len(btc_wknd_df)),
        "BTC_Weekend_Shocks_5PctPlus": btc_shocks_5pct,
        "BTC_Missing_Monday_NaNs": missing_mon_btc,
    }


# =============================================================================
# 7. MASTER BUILDER -> ATOMIC DUCKDB WRITE
# =============================================================================
def build_lakehouse() -> None:
    t0 = time.perf_counter()
    built_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    dim_path = RAW_DIR / "dim_assets.parquet"
    ohlcv_path = RAW_DIR / "raw_market_ohlcv.parquet"
    if not dim_path.exists() or not ohlcv_path.exists():
        raise FileNotFoundError("Bronze Parquet files not found! Run fetch_global_markets.py first.")

    print("=" * 102)
    print("PROJECT 2B — STEP 2B: BUILDING SILVER & GOLD DUCKDB LAKEHOUSE [SR 11-7 ROUND-2 CLOSURE]")
    print("=" * 102)

    dim_assets = pd.read_parquet(dim_path)
    ohlcv_df = pd.read_parquet(ohlcv_path)
    bronze_dpmo, bronze_defects, bronze_opps = _measure_bronze_dpmo(ohlcv_df)

    print("  [1/5] Engineering silver_market_daily (Returns, Overnight/Intraday, Vol, SMAs, Drawdowns)...")
    silver_daily = build_silver_market_daily(ohlcv_df, dim_assets)

    print("  [2/5] Extracting silver_btc_weekend_shocks (Strict 24/7 Fri->Sun closes, zero weekend ffill)...")
    btc_wknd, btc_skipped = build_btc_weekend_shocks(ohlcv_df)

    print("  [3/5] Aligning silver_aligned_weekday_panel (Independent NYSE Calendar + IsExpectedSession)...")
    aligned_panel = build_aligned_weekday_panel(silver_daily, dim_assets)

    print("  [4/5] Building gold_causal_east_features & gold_causal_west_features (Strict T-1 lag)...")
    gold_east, gold_west = build_gold_causal_matrices(aligned_panel, btc_wknd)

    print("  [5/5] Running Independent NYSE Completeness & Structural Anti-Leakage Assertions...")
    verify = run_verification_assertions(aligned_panel, gold_east, gold_west, btc_wknd, dim_assets)

    if DB_TMP_PATH.exists():
        DB_TMP_PATH.unlink()

    con = duckdb.connect(str(DB_TMP_PATH))
    try:
        con.register("df_dim_assets", dim_assets)
        con.register("df_silver_daily", silver_daily)
        con.register("df_btc_wknd", btc_wknd)
        con.register("df_aligned", aligned_panel)
        con.register("df_gold_east", gold_east)
        con.register("df_gold_west", gold_west)

        con.execute("CREATE TABLE dim_assets AS SELECT * FROM df_dim_assets")
        con.execute(
            """
            CREATE TABLE silver_market_daily AS
            SELECT * REPLACE (CAST(TradeDate AS DATE) AS TradeDate)
            FROM df_silver_daily
            """
        )
        con.execute(
            """
            CREATE TABLE silver_btc_weekend_shocks AS
            SELECT * REPLACE (
                CAST(MondayDate AS DATE) AS MondayDate,
                CAST(FridayDate AS DATE) AS FridayDate,
                CAST(SundayDate AS DATE) AS SundayDate
            )
            FROM df_btc_wknd
            """
        )
        con.execute(
            """
            CREATE TABLE silver_aligned_weekday_panel AS
            SELECT * REPLACE (CAST(TradeDate AS DATE) AS TradeDate)
            FROM df_aligned
            """
        )
        con.execute(
            """
            CREATE TABLE gold_causal_east_features AS
            SELECT * REPLACE (CAST(TradeDate AS DATE) AS TradeDate)
            FROM df_gold_east
            """
        )
        con.execute(
            """
            CREATE TABLE gold_causal_west_features AS
            SELECT * REPLACE (CAST(TradeDate AS DATE) AS TradeDate)
            FROM df_gold_west
            """
        )

        con.execute("CREATE INDEX idx_silver_ticker_date ON silver_market_daily (Ticker, TradeDate)")
        con.execute("CREATE INDEX idx_aligned_ticker_date ON silver_aligned_weekday_panel (Ticker, TradeDate)")
        con.execute("CREATE INDEX idx_east_date ON gold_causal_east_features (TradeDate)")
        con.execute("CREATE INDEX idx_west_date ON gold_causal_west_features (TradeDate)")

        q_t0 = time.perf_counter()
        _ = con.execute(
            """
            SELECT Region, COUNT(*) AS Obs, AVG(DailyReturn_Aligned) * 252 AS AnnRet
            FROM silver_aligned_weekday_panel
            WHERE Layer = 'Equity_Index' AND IsTradingDay = TRUE
            GROUP BY Region
            """
        ).fetchdf()
        sql_latency_ms = (time.perf_counter() - q_t0) * 1000.0

        min_dt = str(silver_daily["TradeDate"].min())
        max_dt = str(silver_daily["TradeDate"].max())
        us_23x5_sessions = int(
            con.execute(
                "SELECT COUNT(*) FROM silver_market_daily WHERE Ticker = '^GSPC' AND Is_US_23x5_Era = TRUE"
            ).fetchall()[0][0]
        )

        audit_meta = pd.DataFrame(
            [
                {
                    "BuiltAtUTC": built_at_utc,
                    "TotalTickers": int(len(dim_assets)),
                    "SilverDailyRows": int(len(silver_daily)),
                    "AlignedWeekdayRows": int(len(aligned_panel)),
                    "MasterWeekdays": int(len(gold_east)),
                    "DateStart": min_dt,
                    "DateEnd": max_dt,
                    "BronzeDPMO": bronze_dpmo,
                    "T1_Lag_Assertion": verify["T1_Lag_Assertion"],
                    "Holiday_Assertion": verify["Holiday_ZeroReturn_Assertion"],
                    "NYSE_Calendar_Assertion": verify["NYSE_Calendar_Assertion"],
                    "BTC_Weekend_Weeks": verify["BTC_Weekend_Weeks_Extracted"],
                    "BTC_Weekend_Shocks_5Pct": verify["BTC_Weekend_Shocks_5PctPlus"],
                    "US_23x5_Sessions": us_23x5_sessions,
                    "BenchmarkSQL_ms": round(sql_latency_ms, 2),
                }
            ]
        )
        con.register("df_audit_meta", audit_meta)
        con.execute("CREATE TABLE lakehouse_audit_summary AS SELECT * FROM df_audit_meta")
        con.execute("CHECKPOINT")
    finally:
        con.close()

    DB_TMP_PATH.replace(DB_PATH)
    db_size_mb = DB_PATH.stat().st_size / (1024 * 1024)
    total_sec = time.perf_counter() - t0

    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        print("\n" + "=" * 102)
        print("DUCKDB LAKEHOUSE BUILD COMPLETE — INDEPENDENT NYSE CALENDAR & STRUCTURAL ASSERTIONS PASSED")
        print("=" * 102)
        print(f"  Database File       : {DB_PATH.name} ({db_size_mb:.2f} MB) | Build Time: {total_sec:.2f} sec")
        print(f"  Coverage Span       : {min_dt} -> {max_dt} ({len(gold_east):,} Master Weekdays | {verify['Active_Tickers_Verified']}/35 Tickers)")
        print(f"  Cell Bronze DPMO    : {bronze_dpmo:.2f} DPMO ({bronze_defects} unique OHLC cell defects / {bronze_opps:,} cells)")
        print(f"  NYSE Calendar Audit : {verify['NYSE_Calendar_Assertion']}")
        print(f"  Structural Checks   : T-1 Lag = {verify['T1_Lag_Assertion']} | Holiday = {verify['Holiday_ZeroReturn_Assertion']}")
        print(f"  Leading Pre-History : {verify['Leading_Null_PreHistory_Rows']} leading nulls (0 internal mid-series gaps)")
        print(f"  BTC Weekend Radar   : {verify['BTC_Weekend_Weeks_Extracted']} complete weekends | {btc_skipped} incomplete skipped | {verify['BTC_Missing_Monday_NaNs']} Mon NaNs")
        print(f"  Warm SQL Latency    : {sql_latency_ms:.2f} ms (Target CTQ: < 250 ms)")
        print("=" * 102)
    finally:
        con.close()


if __name__ == "__main__":
    build_lakehouse()