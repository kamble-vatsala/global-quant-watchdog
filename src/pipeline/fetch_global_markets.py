"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
DMAIC Phase 2 (Measure) â€” Step 2A: Bronze Data Ingestion (100% Free via yfinance)

Fetches 2015â€“Present daily OHLCV data for our locked 35-ticker Hybrid Universe:
  - Layer 1: Top-5 Global Equity Indices (8) + Liquid ETF Proxies (7)
  - Layer 2: 6 Macro Stress Gauges (VIX, USD, US10Y, Gold, Brent Oil, Bitcoin 24/7) + 3 Hedge ETFs
  - Layer 3: 5 Global Stock Category / Sector & Factor ETFs
  - Layer 4: 6 Systemic Global Bellwethers (isolated outside core macro covariance)

Outputs (written atomically to prevent partial corruption):
  - data/raw/dim_assets.parquet
  - data/raw/raw_market_ohlcv.parquet
"""

from __future__ import annotations

import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

# Isolate yfinance's internal SQLite metadata cache to a clean per-run temp folder
_YF_TEMP_CACHE = tempfile.TemporaryDirectory(prefix="p2b_yf_cache_", ignore_cleanup_errors=True)
if hasattr(yf, "set_tz_cache_location"):
    yf.set_tz_cache_location(_YF_TEMP_CACHE.name)


def disable_yf_sqlite_cache() -> None:
    """Self-healing fallback: switches yfinance metadata caches to in-memory no-op if SQLite errors."""
    try:
        import yfinance.cache as yf_cache

        for getter_name in ("get_tz_cache", "get_cookie_cache", "get_isin_cache"):
            getter = getattr(yf_cache, getter_name, None)
            if callable(getter):
                obj = getter()
                if hasattr(obj, "dummy"):
                    obj.dummy = True
                for inner_attr in ("_tz_cache", "_cookie_cache", "_isin_cache"):
                    inner = getattr(obj, inner_attr, None)
                    if inner is not None and hasattr(inner, "dummy"):
                        inner.dummy = True
    except Exception:
        pass

# =============================================================================
# 1. PATHS & LOCKED 35-TICKER HYBRID UNIVERSE REGISTRY
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2015-01-01"
MIN_SUCCESS_RATIO = 0.90  # Damage Control: abort overwrite if < 90% tickers succeed

# Schema fields per asset:
#   ticker, name, layer, region, tz_group, close_utc_hour,
#   return_type, is_24x7, include_in_core_macro, benchmark_role
ASSET_UNIVERSE: list[dict[str, Any]] = [
    # --- LAYER 1A: TOP-5 GLOBAL EQUITY INDICES (8) ---
    {"Ticker": "^GSPC", "AssetName": "S&P 500 (US)", "Layer": "Equity_Index", "Region": "US", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": True, "Role": "Global Risk-On Engine"},
    {"Ticker": "^NDX", "AssetName": "Nasdaq 100 (US Tech)", "Layer": "Equity_Index", "Region": "US", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": True, "Role": "Global Tech & Rate-Sensitive Bellwether"},
    {"Ticker": "^FTSE", "AssetName": "FTSE 100 (UK)", "Layer": "Equity_Index", "Region": "UK_Europe", "TimezoneGroup": "Europe", "CloseUTC_Hour": 16.5, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": True, "Role": "UK Energy, Financials & Global Trade"},
    {"Ticker": "^GDAXI", "AssetName": "DAX 40 (Germany/EU)", "Layer": "Equity_Index", "Region": "UK_Europe", "TimezoneGroup": "Europe", "CloseUTC_Hour": 16.5, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": True, "Role": "Eurozone Industrial & Export Engine"},
    {"Ticker": "^N225", "AssetName": "Nikkei 225 (Japan)", "Layer": "Equity_Index", "Region": "Japan", "TimezoneGroup": "APAC_East", "CloseUTC_Hour": 6.5, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": True, "Role": "Yen Carry-Trade & APAC Liquidity Barometer"},
    {"Ticker": "^HSI", "AssetName": "Hang Seng (Hong Kong)", "Layer": "Equity_Index", "Region": "China_HK", "TimezoneGroup": "APAC_East", "CloseUTC_Hour": 8.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": True, "Role": "Offshore China & Global EM Risk Proxy"},
    {"Ticker": "000001.SS", "AssetName": "Shanghai Composite (China)", "Layer": "Equity_Index", "Region": "China_HK", "TimezoneGroup": "APAC_East", "CloseUTC_Hour": 7.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": True, "Role": "Onshore China Policy & Growth Barometer"},
    {"Ticker": "^NSEI", "AssetName": "Nifty 50 (India)", "Layer": "Equity_Index", "Region": "India", "TimezoneGroup": "India_Asia", "CloseUTC_Hour": 10.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": True, "Role": "India Bridge to Global Macro Turmoil"},

    # --- LAYER 1B: LIQUID ETF PROXIES FOR TACTICAL BACKTESTING (7) ---
    {"Ticker": "SPY", "AssetName": "SPDR S&P 500 ETF", "Layer": "Equity_ETF", "Region": "US", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Tradable US Broad Market Proxy"},
    {"Ticker": "QQQ", "AssetName": "Invesco Nasdaq 100 ETF", "Layer": "Equity_ETF", "Region": "US", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Tradable US Tech Proxy"},
    {"Ticker": "EWU", "AssetName": "iShares MSCI UK ETF", "Layer": "Equity_ETF", "Region": "UK_Europe", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Tradable UK Equity Proxy (USD)"},
    {"Ticker": "VGK", "AssetName": "Vanguard FTSE Europe ETF", "Layer": "Equity_ETF", "Region": "UK_Europe", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Tradable Europe Equity Proxy (USD)"},
    {"Ticker": "EWJ", "AssetName": "iShares MSCI Japan ETF", "Layer": "Equity_ETF", "Region": "Japan", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Tradable Japan Equity Proxy (USD)"},
    {"Ticker": "FXI", "AssetName": "iShares China Large-Cap ETF", "Layer": "Equity_ETF", "Region": "China_HK", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Tradable China Equity Proxy (USD)"},
    {"Ticker": "INDA", "AssetName": "iShares MSCI India ETF", "Layer": "Equity_ETF", "Region": "India", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Tradable India Equity Proxy (USD)"},

    # --- LAYER 2A: SIX MACRO STRESS & SAFE-HAVEN GAUGES (6) ---
    {"Ticker": "^VIX", "AssetName": "CBOE VIX Fear Index", "Layer": "Macro_Gauge", "Region": "Global", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Level_Change", "Is24x7": False, "IncludeInCoreMacro": True, "Role": "Implied 30-Day US Equity Panic Gauge"},
    {"Ticker": "DX-Y.NYB", "AssetName": "US Dollar Index (DXY)", "Layer": "Macro_Gauge", "Region": "Global", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": True, "Role": "Global FX & EM Capital-Flow Pressure"},
    {"Ticker": "^TNX", "AssetName": "US 10-Year Treasury Yield", "Layer": "Macro_Gauge", "Region": "Global", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Yield_Bps_Diff", "Is24x7": False, "IncludeInCoreMacro": True, "Role": "Global Discount-Rate Gravity"},
    {"Ticker": "GC=F", "AssetName": "Gold Futures (COMEX)", "Layer": "Macro_Gauge", "Region": "Global", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": True, "Role": "Crisis Safe Haven & Inflation Shield"},
    {"Ticker": "BZ=F", "AssetName": "Brent Crude Oil Futures", "Layer": "Macro_Gauge", "Region": "Global", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": True, "Role": "Global Energy Tax & India/Japan/EU Import Risk"},
    {"Ticker": "BTC-USD", "AssetName": "Bitcoin (24/7 Liquidity)", "Layer": "Macro_Gauge", "Region": "Global", "TimezoneGroup": "Crypto_24x7", "CloseUTC_Hour": 24.0, "ReturnType": "Price_Return", "Is24x7": True, "IncludeInCoreMacro": True, "Role": "24/7 Speculative Liquidity & Weekend Shock Radar"},

    # --- LAYER 2B: LIQUID SAFE-HAVEN & COMMODITY HEDGE ETFs (3) ---
    {"Ticker": "GLD", "AssetName": "SPDR Gold Shares ETF", "Layer": "Hedge_ETF", "Region": "Global", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Tradable Gold Safe-Haven Hedge"},
    {"Ticker": "TLT", "AssetName": "iShares 20+ Yr Treasury ETF", "Layer": "Hedge_ETF", "Region": "US", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Tradable Long-Duration Bond Hedge"},
    {"Ticker": "USO", "AssetName": "United States Oil Fund ETF", "Layer": "Hedge_ETF", "Region": "Global", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Tradable Crude Oil Proxy"},

    # --- LAYER 3: FIVE GLOBAL STOCK CATEGORIES / SECTOR & FACTOR ETFs (5) ---
    {"Ticker": "SMH", "AssetName": "VanEck Semiconductor ETF", "Layer": "Sector_ETF", "Region": "Global", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Global AI & Tech Capex Cycle"},
    {"Ticker": "XLF", "AssetName": "Financial Select Sector ETF", "Layer": "Sector_ETF", "Region": "US", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Banking & Credit Stress Barometer"},
    {"Ticker": "XLE", "AssetName": "Energy Select Sector ETF", "Layer": "Sector_ETF", "Region": "US", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Energy Inflation Beneficiary"},
    {"Ticker": "XLP", "AssetName": "Consumer Staples Sector ETF", "Layer": "Sector_ETF", "Region": "US", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Defensive Risk-Off Equity Shelter"},
    {"Ticker": "IWM", "AssetName": "iShares Russell 2000 ETF", "Layer": "Sector_ETF", "Region": "US", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "US Small-Cap Breadth & Rate Fragility"},

    # --- LAYER 4: SIX SYSTEMIC GLOBAL BELLWETHERS (Isolated Outside Core Macro Covariance) ---
    {"Ticker": "NVDA", "AssetName": "NVIDIA Corp (AI/Semis)", "Layer": "Bellwether", "Region": "US", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Global AI Hardware Bellwether"},
    {"Ticker": "AAPL", "AssetName": "Apple Inc (Global Consumer)", "Layer": "Bellwether", "Region": "US", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "US-China Consumer Supply Chain Bellwether"},
    {"Ticker": "JPM", "AssetName": "JPMorgan Chase (Banking)", "Layer": "Bellwether", "Region": "US", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Global Systemic Banking & Yield-Curve Bellwether"},
    {"Ticker": "XOM", "AssetName": "Exxon Mobil (US Oil Major)", "Layer": "Bellwether", "Region": "US", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Global Crude Oil Producer Contrast"},
    {"Ticker": "TSM", "AssetName": "TSMC ADR (Asia-US Semis)", "Layer": "Bellwether", "Region": "Global", "TimezoneGroup": "US_West", "CloseUTC_Hour": 21.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "Asia Geopolitics & Semiconductor Bridge"},
    {"Ticker": "RELIANCE.NS", "AssetName": "Reliance Industries (India)", "Layer": "Bellwether", "Region": "India", "TimezoneGroup": "India_Asia", "CloseUTC_Hour": 10.0, "ReturnType": "Price_Return", "Is24x7": False, "IncludeInCoreMacro": False, "Role": "India Oil-to-Telecom Giant (Direct Brent Crude Bridge)"},
]


# =============================================================================
# 2. RESILIENT SINGLE-TICKER DOWNLOADER
# =============================================================================
def fetch_single_ticker(
    ticker: str,
    start_date: str = START_DATE,
    max_retries: int = 2,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """
    Download daily OHLCV for one ticker via yf.Ticker().history() with retry logic.
    Preserves local exchange trading date (strips tz without UTC date shifting).
    """
    audit: dict[str, Any] = {
        "Ticker": ticker,
        "Status": "FAILED",
        "RawRows": 0,
        "CleanRows": 0,
        "BadCloseDefects": 0,
        "DuplicateDateDefects": 0,
        "MissingOpenCount": 0,
        "StartDate": None,
        "EndDate": None,
        "Error": "",
    }

    for attempt in range(1, max_retries + 2):
        try:
            hist = yf.Ticker(ticker).history(
                start=start_date,
                interval="1d",
                auto_adjust=True,
                actions=False,
            )
            if hist is None or hist.empty:
                raise ValueError("Empty history returned by yfinance")

            audit["RawRows"] = int(len(hist))

            # Preserve local exchange calendar date cleanly (do NOT convert to UTC first)
            idx = pd.to_datetime(hist.index)
            if idx.tz is not None:
                idx = idx.tz_localize(None)

            df = pd.DataFrame(
                {
                    "Ticker": ticker,
                    "TradeDate": idx.date,
                    "Open": pd.to_numeric(hist["Open"], errors="coerce").astype("float64"),
                    "High": pd.to_numeric(hist["High"], errors="coerce").astype("float64"),
                    "Low": pd.to_numeric(hist["Low"], errors="coerce").astype("float64"),
                    "Close": pd.to_numeric(hist["Close"], errors="coerce").astype("float64"),
                    "Volume": pd.to_numeric(hist["Volume"], errors="coerce").fillna(0).astype("int64"),
                }
            )

            # Audit & clean defective Close rows (NaN or <= 0)
            bad_close_mask = df["Close"].isna() | (df["Close"] <= 0.0)
            audit["BadCloseDefects"] = int(bad_close_mask.sum())
            df = df.loc[~bad_close_mask].copy()

            # Audit & clean duplicate dates
            dup_mask = df.duplicated(subset=["TradeDate"], keep="last")
            audit["DuplicateDateDefects"] = int(dup_mask.sum())
            df = df.loc[~dup_mask].sort_values("TradeDate").reset_index(drop=True)

            # Audit Open quality (needed for US Overnight vs Core Intraday decomposition)
            bad_open_mask = df["Open"].isna() | (df["Open"] <= 0.0)
            audit["MissingOpenCount"] = int(bad_open_mask.sum())
            df.loc[bad_open_mask, "Open"] = np.nan

            # Keep High/Low clean if zeroed out by upstream feed
            df.loc[df["High"] <= 0.0, "High"] = np.nan
            df.loc[df["Low"] <= 0.0, "Low"] = np.nan

            if df.empty:
                raise ValueError("Zero valid rows remained after cleaning")

            audit["Status"] = "OK"
            audit["CleanRows"] = int(len(df))
            audit["StartDate"] = str(df["TradeDate"].iloc[0])
            audit["EndDate"] = str(df["TradeDate"].iloc[-1])
            return df, audit

        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)
            audit["Error"] = err_msg[:140]
            if any(k in err_msg.lower() for k in ("rollback", "sqlite", "database")):
                disable_yf_sqlite_cache()
            if attempt <= max_retries:
                time.sleep(1.2 * attempt)

    return None, audit


# =============================================================================
# 3. MASTER BRONZE PIPELINE EXECUTION
# =============================================================================
def run_bronze_ingestion() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch all 35 tickers, run Six Sigma Bronze quality audit, and save atomically."""
    t0 = time.perf_counter()
    ingested_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    print("=" * 92)
    print(f"PROJECT 2B â€” STEP 2A: AUTOMATED BRONZE MARKET INGESTION ({START_DATE} -> Present)")
    print(f"Universe: {len(ASSET_UNIVERSE)} tickers | Started: {ingested_at_utc}")
    print("=" * 92)

    frames: list[pd.DataFrame] = []
    audits: list[dict[str, Any]] = []

    for i, meta in enumerate(ASSET_UNIVERSE, start=1):
        ticker = meta["Ticker"]
        df, audit = fetch_single_ticker(ticker, start_date=START_DATE)
        audit["Layer"] = meta["Layer"]
        audit["Region"] = meta["Region"]
        audits.append(audit)

        if df is not None:
            frames.append(df)
            print(
                f"  [{i:02d}/{len(ASSET_UNIVERSE)}] OK   {ticker:<11} | "
                f"{meta['Layer']:<12} | {audit['CleanRows']:>5} rows | "
                f"{audit['StartDate']} -> {audit['EndDate']} | "
                f"BadClose={audit['BadCloseDefects']} MissingOpen={audit['MissingOpenCount']}"
            )
        else:
            print(f"  [{i:02d}/{len(ASSET_UNIVERSE)}] FAIL {ticker:<11} | Error: {audit['Error']}")

        time.sleep(0.12)  # Polite pacing to avoid Yahoo Finance rate limiting

    audit_df = pd.DataFrame(audits)
    ok_count = int((audit_df["Status"] == "OK").sum())
    success_ratio = ok_count / len(ASSET_UNIVERSE)

    # Damage Control Guard: do not overwrite clean Bronze data if feed failed broadly
    if success_ratio < MIN_SUCCESS_RATIO:
        raise RuntimeError(
            f"DAMAGE CONTROL ABORT: Only {ok_count}/{len(ASSET_UNIVERSE)} tickers succeeded "
            f"({success_ratio:.1%} < {MIN_SUCCESS_RATIO:.0%}). Existing Parquet files preserved."
        )

    dim_assets = pd.DataFrame(ASSET_UNIVERSE)
    dim_assets["IngestedAtUTC"] = ingested_at_utc

    ohlcv_df = pd.concat(frames, ignore_index=True)

    # Institutional EOD Settlement Guard: strip unsettled mid-session US bars (< 21:30 UTC)
    # and align trailing cutoff to latest settled NYSE SPY close (preserving Sat/Sun BTC closes)
    import os as _os
    from datetime import datetime as _dt, timezone as _tz

    _utc_now = _dt.now(_tz.utc)
    _td = pd.to_datetime(ohlcv_df["TradeDate"]).dt.normalize()
    _as_of_env = _os.environ.get("WATCHDOG_AS_OF")
    if _as_of_env:
        _cutoff_ts = pd.Timestamp(_as_of_env).normalize()
        _drop_n = int((_td > _cutoff_ts).sum())
        ohlcv_df = ohlcv_df.loc[_td <= _cutoff_ts].copy()
        _td = pd.to_datetime(ohlcv_df["TradeDate"]).dt.normalize()
        print(f"  [EOD GUARD] Applied explicit --as-of {_as_of_env} cutoff (trimmed {_drop_n} rows).")
    elif (_utc_now.hour, _utc_now.minute) < (21, 30):
        _today_utc = pd.Timestamp(_utc_now.date())
        _drop_live = int((_td >= _today_utc).sum())
        if _drop_live > 0:
            ohlcv_df = ohlcv_df.loc[_td < _today_utc].copy()
            _td = pd.to_datetime(ohlcv_df["TradeDate"]).dt.normalize()
            print(f"  [EOD GUARD] US market open ({_utc_now.strftime('%H:%M')} UTC < 21:30 UTC): stripped {_drop_live} unsettled {_today_utc.strftime('%Y-%m-%d')} bars.")
    _spy_dts = _td[ohlcv_df["Ticker"] == "SPY"]
    if not _spy_dts.empty:
        _spy_max = _spy_dts.max()
        _is_post_fri_wknd = (_spy_max.day_of_week == 4) & (_td > _spy_max) & ((_td - _spy_max).dt.days <= 2) & (_td.dt.day_of_week >= 5)
        _keep_mask = (_td <= _spy_max) | _is_post_fri_wknd
        _trim_post = int((~_keep_mask).sum())
        if _trim_post > 0:
            ohlcv_df = ohlcv_df.loc[_keep_mask].copy()
            print(f"  [EOD GUARD] Aligned Bronze cutoff to latest settled NYSE SPY close ({_spy_max.strftime('%Y-%m-%d')}; trimmed {_trim_post} post-NYSE rows).")

    ohlcv_df["IngestedAtUTC"] = ingested_at_utc

    # Atomic Parquet persistence (.tmp -> rename)
    dim_tmp = RAW_DIR / "dim_assets.parquet.tmp"
    dim_out = RAW_DIR / "dim_assets.parquet"
    ohlcv_tmp = RAW_DIR / "raw_market_ohlcv.parquet.tmp"
    ohlcv_out = RAW_DIR / "raw_market_ohlcv.parquet"

    dim_assets.to_parquet(dim_tmp, index=False, compression="snappy")
    ohlcv_df.to_parquet(ohlcv_tmp, index=False, compression="snappy")
    dim_tmp.replace(dim_out)
    ohlcv_tmp.replace(ohlcv_out)

    # Six Sigma Bronze Quality Summary
    total_raw_rows = int(audit_df["RawRows"].sum())
    total_row_defects = int(
        audit_df["BadCloseDefects"].sum() + audit_df["DuplicateDateDefects"].sum()
    )
    bronze_dpmo = (total_row_defects / max(total_raw_rows, 1)) * 1_000_000.0
    elapsed = time.perf_counter() - t0
    file_mb = (ohlcv_out.stat().st_size + dim_out.stat().st_size) / (1024 * 1024)

    print("\n" + "=" * 92)
    print("BRONZE INGESTION COMPLETE â€” SIX SIGMA MEASURE SUMMARY")
    print("=" * 92)
    print(f"  Tickers Succeeded : {ok_count}/{len(ASSET_UNIVERSE)} ({success_ratio:.1%})")
    print(f"  Total Clean Rows  : {len(ohlcv_df):,} daily OHLCV bars")
    print(f"  Bronze Defects    : {total_row_defects} bad-close/duplicate rows out of {total_raw_rows:,}")
    print(f"  Bronze DPMO       : {bronze_dpmo:.1f} DPMO (Target: < 500 DPMO)")
    print(f"  Parquet Footprint : {file_mb:.2f} MB ({ohlcv_out.name} + {dim_out.name})")
    print(f"  Total Runtime     : {elapsed:.1f} sec")
    print("=" * 92)

    # Also highlight December 6, 2026 23x5 era coverage
    us_23x5_rows = ohlcv_df[
        (ohlcv_df["Ticker"] == "^GSPC")
        & (pd.to_datetime(ohlcv_df["TradeDate"]) >= pd.Timestamp("2026-12-06"))
    ]
    print(f"  Wall Street 23x5 Era Check (^GSPC rows >= 2026-12-06): {len(us_23x5_rows)} session(s) captured")

    return dim_assets, ohlcv_df, audit_df


if __name__ == "__main__":
    import argparse as _argparse
    import os as _os

    _parser = _argparse.ArgumentParser(description="Fetch Bronze EOD market OHLCV data.")
    _parser.add_argument("--as-of", default=None, help="Optional YYYY-MM-DD EOD cutoff date")
    _args = _parser.parse_args()
    if _args.as_of:
        _os.environ["WATCHDOG_AS_OF"] = _args.as_of
    run_bronze_ingestion()