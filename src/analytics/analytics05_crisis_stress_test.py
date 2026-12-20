"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase A — Analytics Module 5 of 7 (One Analytics = One File) [SR 11-7 Remediated]:
Historical Global Crisis Stress-Test Replay & Native-Session Recovery (MTTR) Engine

Reads strictly from data/global_quant_lakehouse.duckdb (read-only):
  1. get_crisis_catalog()        : Structured metadata for 5 major global shock regimes (2015–Latest)
  2. replay_crisis_event()       : Window-local Peak-to-Trough drawdown, worst active 1-day drop,
                                   realized crisis volatility, TRUE native-exchange Recovery Trading Days
                                   (counting IsTradingDay=True only, excluding local holidays!) + Calendar Days,
                                   S&P 500 cushion spread, and Base=100 replay trajectories.
  3. build_cross_crisis_matrix() : Side-by-side Peak-to-Trough Drawdown (%) matrix across all 5 global shocks
                                   with Crises_Covered count and NaN-safe defensive lookups.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

# =============================================================================
# 1. CONSTANTS & 5 HISTORICAL GLOBAL SHOCK REGIMES (2015–LATEST)
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

CRISIS_CATALOG: dict[str, dict[str, str]] = {
    "CHINA_DEVAL_2015": {
        "key": "CHINA_DEVAL_2015",
        "name": "2015–2016 China Yuan Devaluation & Oil Bust",
        "start": "2015-08-01",
        "end": "2016-02-29",
        "shock_type": "EM FX / Commodity Deflation Shock",
        "trigger": "PBoC surprise Yuan devaluation, China equity circuit breakers & Brent collapse below $30.",
    },
    "COVID_2020": {
        "key": "COVID_2020",
        "name": "2020 COVID-19 Global Pandemic Crash",
        "start": "2020-02-19",
        "end": "2020-05-31",
        "shock_type": "Systemic Liquidity & Deflationary Lockdown",
        "trigger": "Global economic lockdowns, VIX spike above 80, USD liquidity scramble & emergency rate cuts.",
    },
    "RATES_2022": {
        "key": "RATES_2022",
        "name": "2022 Global Inflation & Fed Rate-Hike Bear Market",
        "start": "2022-01-03",
        "end": "2022-10-31",
        "shock_type": "Inflation & Rapid Monetary Tightening Shock",
        "trigger": "40-year high global inflation, aggressive Fed/ECB hikes & Russia-Ukraine energy spike (60/40 bond failure).",
    },
    "YEN_UNWIND_2024": {
        "key": "YEN_UNWIND_2024",
        "name": "Aug 2024 Yen Carry-Trade Unwind",
        "start": "2024-07-10",
        "end": "2024-09-15",
        "shock_type": "FX Leverage & APAC Carry-Trade Deleveraging",
        "trigger": "Bank of Japan rate hike + US jobs scare triggered a violent Nikkei -12% single-day carry unwind.",
    },
    "MACRO_SHOCK_2025_26": {
        "key": "MACRO_SHOCK_2025_26",
        "name": "2025–2026 Tariff, High-Rate & Energy Volatility Regime",
        "start": "2025-01-02",
        "end": "LATEST",  # Dynamically resolved to live lakehouse max TradeDate
        "shock_type": "Multi-Year Trade Policy, High-Rate & Energy Regime",
        "trigger": "Global tariff friction, US 10Y yields pressing ~5%, Brent Crude swings & cross-border tech rotation.",
    },
}

ASSET_GROUPS: dict[str, list[str]] = {
    "Core_Global": [
        "^GSPC", "^NDX", "^FTSE", "^GDAXI", "^N225", "^HSI", "000001.SS", "^NSEI",
        "GLD", "TLT", "DX-Y.NYB", "BZ=F", "BTC-USD",
    ],
    "Sectors": ["^GSPC", "SMH", "XLF", "XLE", "XLP", "IWM", "GLD", "TLT"],
    "Bellwethers": ["^GSPC", "^NSEI", "NVDA", "AAPL", "JPM", "XOM", "TSM", "RELIANCE.NS", "BZ=F", "GLD"],
}


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def _resolve_end_date(end_str: str, max_panel_date: pd.Timestamp) -> tuple[pd.Timestamp, str]:
    if not end_str or end_str.upper() == "LATEST":
        return max_panel_date, max_panel_date.strftime("%Y-%m-%d")
    ts = pd.Timestamp(end_str)
    return ts, ts.strftime("%Y-%m-%d")


def get_crisis_catalog() -> list[dict[str, str]]:
    """Returns structured list of all 5 replayable global crises with dynamic latest date resolved."""
    con = _get_conn()
    try:
        max_dt_raw = con.execute("SELECT MAX(TradeDate) FROM silver_aligned_weekday_panel").fetchone()[0]
    finally:
        con.close()
    max_dt_str = pd.Timestamp(max_dt_raw).strftime("%Y-%m-%d") if max_dt_raw is not None else "LATEST"

    catalog: list[dict[str, str]] = []
    for item in CRISIS_CATALOG.values():
        copy_item = dict(item)
        if copy_item["end"].upper() == "LATEST":
            copy_item["end"] = max_dt_str
        catalog.append(copy_item)
    return catalog


def _load_full_panel_for_tickers(tickers: list[str]) -> pd.DataFrame:
    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(tickers))
        df = con.execute(
            f"""
            SELECT TradeDate, Ticker, AssetName, Layer, Region, Close_FFill, DailyReturn_Aligned, IsTradingDay
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({placeholders}) AND Close_FFill IS NOT NULL
            ORDER BY Ticker, TradeDate
            """,
            tickers,
        ).fetchdf()
    finally:
        con.close()
    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    return df


def _analyze_single_asset_in_crisis(
    full_grp: pd.DataFrame,
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
) -> tuple[dict[str, Any] | None, pd.DataFrame]:
    """
    Computes window-local Peak-to-Trough drawdown inside [start_dt, end_dt] and scans ALL post-trough
    history in full_grp to count TRUE native-exchange Recovery Trading Days (IsTradingDay=True only)
    alongside Recovery Calendar Days.
    """
    g_full = full_grp.sort_values("TradeDate").reset_index(drop=True)
    win = g_full[(g_full["TradeDate"] >= start_dt) & (g_full["TradeDate"] <= end_dt)].copy().reset_index(drop=True)
    if len(win) < 5:
        return None, pd.DataFrame()

    base_close = float(win["Close_FFill"].iloc[0])
    end_close = float(win["Close_FFill"].iloc[-1])
    win_ret_pct = ((end_close / base_close) - 1.0) * 100.0

    # Window-local Peak-to-Trough underwater path inside [start_dt, end_dt]
    closes = win["Close_FFill"].to_numpy(dtype=np.float64)
    running_peaks = np.maximum.accumulate(closes)
    dd_arr = (closes / running_peaks) - 1.0

    trough_pos = int(np.argmin(dd_arr))
    max_dd_pct = float(dd_arr[trough_pos] * 100.0)
    trough_date = pd.Timestamp(win["TradeDate"].iloc[trough_pos])
    peak_price = float(running_peaks[trough_pos])

    # Exact peak date occurring on or before the trough
    peak_candidates = np.where(closes[: trough_pos + 1] >= peak_price - 1e-12)[0]
    peak_pos = int(peak_candidates[0]) if len(peak_candidates) else 0
    peak_date = pd.Timestamp(win["TradeDate"].iloc[peak_pos])

    # Count native exchange trading sessions from peak to trough (not calendar weekdays!)
    peak_to_trough_slice = win.iloc[peak_pos + 1 : trough_pos + 1]
    days_peak_to_trough = int(peak_to_trough_slice["IsTradingDay"].fillna(False).astype(bool).sum())

    # Scan full history AFTER trough_date for true recovery (Close_FFill >= peak_price on a real trading day)
    if max_dd_pct > -2.0:
        rec_days: int | None = 0
        rec_cal_days: int | None = 0
        rec_date_str = "—"
        rec_status = "Resilient (DD > -2%)"
    else:
        post_trough = g_full[g_full["TradeDate"] > trough_date].reset_index(drop=True)
        is_trd_post = post_trough["IsTradingDay"].fillna(False).astype(bool)
        recovered_rows = post_trough[is_trd_post & (post_trough["Close_FFill"] >= peak_price - 1e-12)]
        if not recovered_rows.empty:
            first_rec_idx = int(recovered_rows.index[0])
            rec_ts = pd.Timestamp(recovered_rows.iloc[0]["TradeDate"])
            # SR 11-7 Fix: Count ONLY native exchange trading sessions (excludes local holidays!)
            rec_days = int(is_trd_post.iloc[: first_rec_idx + 1].sum())
            rec_cal_days = int((rec_ts - trough_date).days)
            rec_date_str = rec_ts.strftime("%Y-%m-%d")
            rec_status = f"Recovered ({rec_days} trading d / {rec_cal_days} cal d)"
        else:
            rec_days = None
            rec_cal_days = None
            rec_date_str = "Unrecovered"
            rec_status = "Unrecovered (Still Underwater)"

    # Crisis realized volatility & worst active single day (NaN instead of silent 0.0 when insufficient obs)
    active_rets = win.loc[win["IsTradingDay"].fillna(False).astype(bool), "DailyReturn_Aligned"].dropna().to_numpy(dtype=np.float64)
    worst_1d_pct = round(float(np.min(active_rets) * 100.0), 2) if len(active_rets) >= 1 else np.nan
    crisis_vol_pct = round(float(np.std(active_rets, ddof=1) * np.sqrt(252.0) * 100.0), 2) if len(active_rets) >= 5 else np.nan

    metrics = {
        "Ticker": str(win["Ticker"].iloc[0]),
        "AssetName": str(win["AssetName"].iloc[0]),
        "Layer": str(win["Layer"].iloc[0]),
        "Region": str(win["Region"].iloc[0]),
        "WindowReturn_Pct": round(win_ret_pct, 2),
        "PeakToTrough_DD_Pct": round(max_dd_pct, 2),
        "PeakDate": peak_date.strftime("%Y-%m-%d"),
        "TroughDate": trough_date.strftime("%Y-%m-%d"),
        "Days_To_Trough": days_peak_to_trough,
        "Recovery_TradingDays": rec_days,
        "Recovery_CalendarDays": rec_cal_days,
        "RecoveryDate": rec_date_str,
        "RecoveryStatus": rec_status,
        "Worst_1D_Pct": worst_1d_pct,
        "Crisis_AnnVol_Pct": crisis_vol_pct,
    }

    curve = pd.DataFrame(
        {
            "TradeDate": win["TradeDate"].dt.strftime("%Y-%m-%d").values,
            "Ticker": metrics["Ticker"],
            "AssetName": metrics["AssetName"],
            "Indexed_100": np.round((closes / base_close) * 100.0, 2),
            "CrisisDD_Pct": np.round(dd_arr * 100.0, 2),
        }
    )
    return metrics, curve


# =============================================================================
# 2. SINGLE HISTORICAL CRISIS DEEP-DIVE REPLAY
# =============================================================================
def replay_crisis_event(
    crisis_key: str = "COVID_2020",
    group: str = "Core_Global",
) -> dict[str, Any]:
    """
    Replays one selected historical global shock across Core_Global, Sectors, or Bellwethers,
    returning Window-Local Peak-to-Trough DD, Native-Session Recovery Days, S&P 500 Cushion Spread,
    and Base=100 replay trajectories.
    """
    meta = dict(CRISIS_CATALOG.get(crisis_key, CRISIS_CATALOG["COVID_2020"]))
    tickers = ASSET_GROUPS.get(group, ASSET_GROUPS["Core_Global"])
    panel = _load_full_panel_for_tickers(tickers)
    if panel.empty:
        return {
            "crisis_meta": meta,
            "group": group,
            "sp500_peak_to_trough_pct": np.nan,
            "scorecard_df": pd.DataFrame(),
            "curves_df": pd.DataFrame(),
            "notes": {},
        }

    max_panel_dt = pd.Timestamp(panel["TradeDate"].max())
    max_panel_str = max_panel_dt.strftime("%Y-%m-%d")
    start_dt = pd.Timestamp(meta["start"])
    end_dt, resolved_end_str = _resolve_end_date(meta["end"], max_panel_dt)
    meta["end"] = resolved_end_str

    rows: list[dict[str, Any]] = []
    curves: list[pd.DataFrame] = []

    for tk in tickers:
        sub = panel[panel["Ticker"] == tk]
        if sub.empty:
            continue
        m, c = _analyze_single_asset_in_crisis(sub, start_dt, end_dt)
        if m is not None:
            rows.append(m)
            curves.append(c)

    if not rows:
        return {
            "crisis_meta": meta,
            "group": group,
            "sp500_peak_to_trough_pct": np.nan,
            "scorecard_df": pd.DataFrame(),
            "curves_df": pd.DataFrame(),
            "notes": {},
        }

    sc_df = pd.DataFrame(rows)
    curves_df = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()

    # Compute Cushion / Outperformance Spread vs. US S&P 500 (^GSPC) — NaN if ^GSPC missing (no silent 0.0!)
    sp_match = sc_df[sc_df["Ticker"] == "^GSPC"]
    sp_dd = float(sp_match["PeakToTrough_DD_Pct"].iloc[0]) if not sp_match.empty else np.nan
    sp_ret = float(sp_match["WindowReturn_Pct"].iloc[0]) if not sp_match.empty else np.nan

    sc_df["DD_Cushion_vs_SP500_Pct"] = (sc_df["PeakToTrough_DD_Pct"] - sp_dd).round(2) if np.isfinite(sp_dd) else np.nan
    sc_df["Ret_Spread_vs_SP500_Pct"] = (sc_df["WindowReturn_Pct"] - sp_ret).round(2) if np.isfinite(sp_ret) else np.nan
    sc_df = sc_df.sort_values("PeakToTrough_DD_Pct", ascending=False, na_position="last").reset_index(drop=True)

    valid_sc = sc_df.dropna(subset=["PeakToTrough_DD_Pct"])
    best_shield = valid_sc.iloc[0]
    hardest_hit = valid_sc.iloc[-1]
    unrec_cnt = int((sc_df["RecoveryDate"] == "Unrecovered").sum())

    notes = {
        "finance_context": (
            f"{meta['name']} ({meta['shock_type']}): {meta['trigger']} Stress-testing distinct crisis archetypes "
            f"reveals which safe havens protect capital when equity correlations spike toward 1.0."
        ),
        "ds_methodology": (
            f"Peak-to-Trough drawdowns are window-local inside {meta['start']} to {resolved_end_str} (first in-window "
            f"close = Base 100), while Recovery Trading Days count strictly native exchange sessions (IsTradingDay=True, "
            f"excluding local holidays) across all post-trough history through {max_panel_str}. Disclosure: Crisis "
            f"windows are historically chosen regimes of differing lengths; weekday-panel vol uses a 252-session convention."
        ),
        "key_insight": (
            f"In '{meta['name']}' ({group}), {best_shield['AssetName']} ({best_shield['Ticker']}) posted the shallowest "
            f"window-local drawdown ({best_shield['PeakToTrough_DD_Pct']}%, Window Return {best_shield['WindowReturn_Pct']:+.2f}%, "
            f"Cushion vs S&P 500: {best_shield['DD_Cushion_vs_SP500_Pct']:+.2f}%). Hardest hit: "
            f"{hardest_hit['AssetName']} ({hardest_hit['PeakToTrough_DD_Pct']}%, Worst 1D: {hardest_hit['Worst_1D_Pct']}%, "
            f"Recovery: {hardest_hit['RecoveryStatus']}). Unrecovered assets in this group: {unrec_cnt}/{len(sc_df)}."
        ),
        "graph_summary": (
            f"Base=100 Crisis Replay ({meta['start']} -> {resolved_end_str}): S&P 500 suffered a {sp_dd}% Peak-to-Trough "
            f"drawdown ({sp_ret:+.2f}% window return), contrasting starkly against {best_shield['Ticker']} "
            f"({best_shield['PeakToTrough_DD_Pct']}%) and {hardest_hit['Ticker']} ({hardest_hit['PeakToTrough_DD_Pct']}%)."
        ),
        "table_summary": (
            f"Ranked all {len(sc_df)} assets in '{group}' from shallowest window-local Peak-to-Trough drawdown to "
            f"hardest hit, paired with native-session Recovery Trading Days & Calendar Days through {max_panel_str}."
        ),
    }

    return {
        "crisis_meta": meta,
        "group": group,
        "sp500_peak_to_trough_pct": sp_dd,
        "scorecard_df": sc_df,
        "curves_df": curves_df,
        "notes": notes,
    }


# =============================================================================
# 3. FIVE-CRISIS CROSS-REGIME DRAWDOWN MATRIX (DEFLATION VS. INFLATION AUDIT)
# =============================================================================
def build_cross_crisis_matrix() -> dict[str, Any]:
    """
    Compares Window-Local Peak-to-Trough Drawdowns (%) across all 5 historical global shocks (2015–Latest)
    for the Top-5 Markets, Safe Havens (GLD, TLT, DXY, BTC), Brent Oil & Bellwether Contrasts.
    """
    matrix_tickers = [
        "^GSPC", "^NDX", "^FTSE", "^GDAXI", "^N225", "^HSI", "^NSEI",
        "GLD", "TLT", "DX-Y.NYB", "BZ=F", "BTC-USD",
        "NVDA", "XOM", "RELIANCE.NS",
    ]
    panel = _load_full_panel_for_tickers(matrix_tickers)
    if panel.empty:
        return {"matrix_df": pd.DataFrame(), "notes": {}}

    max_panel_dt = pd.Timestamp(panel["TradeDate"].max())
    meta_map = panel.drop_duplicates("Ticker").set_index("Ticker")[["AssetName", "Layer", "Region"]].to_dict(orient="index")

    crisis_cols = [
        ("CHINA_DEVAL_2015", "2015_ChinaOil_DD"),
        ("COVID_2020", "2020_COVID_DD"),
        ("RATES_2022", "2022_Rates_DD"),
        ("YEN_UNWIND_2024", "2024_Yen_DD"),
        ("MACRO_SHOCK_2025_26", "2025_26_Macro_DD"),
    ]

    rows: list[dict[str, Any]] = []
    for tk in matrix_tickers:
        sub = panel[panel["Ticker"] == tk]
        if sub.empty:
            continue
        info = meta_map[tk]
        row: dict[str, Any] = {
            "Ticker": tk,
            "AssetName": info["AssetName"],
            "Layer": info["Layer"],
        }
        dds: list[float] = []
        for c_key, col_name in crisis_cols:
            cm = CRISIS_CATALOG[c_key]
            end_dt, _ = _resolve_end_date(cm["end"], max_panel_dt)
            m, _ = _analyze_single_asset_in_crisis(sub, pd.Timestamp(cm["start"]), end_dt)
            dd_val = m["PeakToTrough_DD_Pct"] if m else np.nan
            row[col_name] = dd_val
            if pd.notna(dd_val):
                dds.append(float(dd_val))

        row["Crises_Covered"] = len(dds)
        row["Avg_5Crisis_DD_Pct"] = round(float(np.mean(dds)), 2) if dds else np.nan
        row["Worst_Crisis_DD_Pct"] = round(float(np.min(dds)), 2) if dds else np.nan
        rows.append(row)

    mat_df = pd.DataFrame(rows).sort_values("Avg_5Crisis_DD_Pct", ascending=False, na_position="last").reset_index(drop=True)
    valid_mat = mat_df.dropna(subset=["Avg_5Crisis_DD_Pct"])
    most_resilient = valid_mat.iloc[0]
    most_fragile = valid_mat.iloc[-1]

    def _safe_val(tk: str, col: str) -> str:
        match = mat_df[mat_df["Ticker"] == tk]
        if match.empty or pd.isna(match[col].iloc[0]):
            return "N/A"
        return f"{match[col].iloc[0]}%"

    notes = {
        "table_summary": (
            f"Cross-Regime Peak-to-Trough Drawdown Audit (5 Windows, 2015–{max_panel_dt.strftime('%Y-%m-%d')}): "
            f"{most_resilient['AssetName']} ({most_resilient['Ticker']}) posted the shallowest average window drawdown "
            f"({most_resilient['Avg_5Crisis_DD_Pct']}% across {most_resilient['Crises_Covered']}/5 windows), whereas "
            f"{most_fragile['AssetName']} averaged {most_fragile['Avg_5Crisis_DD_Pct']}%. Hedge Rotation Lesson: "
            f"US Treasuries (TLT) buffered 2020 COVID ({_safe_val('TLT', '2020_COVID_DD')} DD) but suffered in 2022 "
            f"Inflation ({_safe_val('TLT', '2022_Rates_DD')} DD), while Gold (GLD) averaged {_safe_val('GLD', 'Avg_5Crisis_DD_Pct')}. "
            f"Disclosure: Window lengths span 2.3 months (2024 Yen) to ~2 years (2025–2026 Macro Regime)."
        )
    }
    return {"matrix_df": mat_df, "notes": notes}


# =============================================================================
# 4. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 116)
    print("ANALYTICS MODULE 5 OF 7 (analytics05_crisis_stress_test.py) [SR 11-7 REMEDIATED] — STANDALONE TERMINAL AUDIT")
    print("=" * 116)

    mat = build_cross_crisis_matrix()
    print("\n1. FIVE-CRISIS CROSS-REGIME PEAK-TO-TROUGH DRAWDOWN MATRIX (2015–LATEST, %):")
    print(mat["matrix_df"].to_string(index=False))
    print(f"\n   [Table Summary] {mat['notes']['table_summary']}")

    c20 = replay_crisis_event("COVID_2020", group="Core_Global")
    cols_r = [
        "Ticker", "AssetName", "WindowReturn_Pct", "PeakToTrough_DD_Pct",
        "Days_To_Trough", "Recovery_TradingDays", "Recovery_CalendarDays", "Worst_1D_Pct", "DD_Cushion_vs_SP500_Pct",
    ]
    print(f"\n2. CRISIS REPLAY — {c20['crisis_meta']['name']} (Core_Global):")
    print(c20["scorecard_df"][cols_r].to_string(index=False))
    print(f"   [Key Insight] {c20['notes']['key_insight']}")

    c26_bw = replay_crisis_event("MACRO_SHOCK_2025_26", group="Bellwethers")
    print(f"\n3. BELLWETHER REPLAY — {c26_bw['crisis_meta']['name']} (Dynamic End: {c26_bw['crisis_meta']['end']}):")
    print(c26_bw["scorecard_df"][cols_r].to_string(index=False))
    print(f"   [Key Insight] {c26_bw['notes']['key_insight']}")
    print("=" * 116)