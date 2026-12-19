"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase A — Analytics Module 5 of 7 (One Analytics = One File):
Historical Global Crisis Stress-Test Replay & Recovery (MTTR) Engine

Reads strictly from data/global_quant_lakehouse.duckdb (read-only):
  1. get_crisis_catalog()        : Structured metadata for 5 major global shock regimes (2015–2026)
  2. replay_crisis_event()       : Deep-dive peak-to-trough drawdown, worst 1-day drop, crisis volatility,
                                   true forward Recovery Trading Days (MTTR), S&P 500 cushion spread,
                                   and Base=100 replay trajectories across Core_Global, Sectors, or Bellwethers
  3. build_cross_crisis_matrix() : Side-by-side Peak-to-Trough Drawdown (%) matrix across all 5 global shocks
                                   exposing Deflation vs. Inflation hedge rotation (TLT vs. GLD vs. DXY vs. Oil)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

# =============================================================================
# 1. CONSTANTS & 5 HISTORICAL GLOBAL SHOCK REGIMES (2015–2026)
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
        "trigger": "Global economic lockdowns, VIX spike above 80, massive USD liquidity scramble & emergency rate cuts.",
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
        "name": "2025–2026 Tariff, ~5% Yield & Brent Energy Shock",
        "start": "2025-01-02",
        "end": "2026-12-09",
        "shock_type": "Trade Policy, High-Rate & Energy Volatility Regime",
        "trigger": "Global tariff friction, US 10Y yields pressing ~5%, Brent Crude surge & cross-border tech rotation.",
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


def get_crisis_catalog() -> list[dict[str, str]]:
    """Returns structured list of all 5 replayable global crises for FastAPI dropdowns."""
    return list(CRISIS_CATALOG.values())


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
    Computes exact Peak-to-Trough drawdown inside [start_dt, end_dt] and scans ALL post-trough
    history in full_grp to measure true Recovery Trading Days (MTTR).
    """
    g_full = full_grp.sort_values("TradeDate").reset_index(drop=True)
    win = g_full[(g_full["TradeDate"] >= start_dt) & (g_full["TradeDate"] <= end_dt)].copy().reset_index(drop=True)
    if len(win) < 5:
        return None, pd.DataFrame()

    base_close = float(win["Close_FFill"].iloc[0])
    end_close = float(win["Close_FFill"].iloc[-1])
    win_ret_pct = ((end_close / base_close) - 1.0) * 100.0

    # Peak-to-trough underwater path inside the crisis window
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
    days_peak_to_trough = int(trough_pos - peak_pos)

    # Scan full history AFTER trough_date for true recovery (Close_FFill >= peak_price)
    if max_dd_pct > -2.0:
        rec_days: int | None = 0
        rec_date_str = "—"
        rec_status = "Resilient (DD > -2%)"
    else:
        post_trough = g_full[g_full["TradeDate"] > trough_date].reset_index(drop=True)
        recovered_rows = post_trough[post_trough["Close_FFill"] >= peak_price - 1e-12]
        if not recovered_rows.empty:
            first_rec_idx = int(recovered_rows.index[0])
            rec_days = first_rec_idx + 1  # weekdays post-trough
            rec_date_str = pd.Timestamp(recovered_rows.iloc[0]["TradeDate"]).strftime("%Y-%m-%d")
            rec_status = f"Recovered ({rec_days}d)"
        else:
            rec_days = None
            rec_date_str = "Unrecovered"
            rec_status = "Unrecovered (Still Underwater)"

    # Crisis realized volatility & worst active single day
    active_rets = win.loc[win["IsTradingDay"].astype(bool), "DailyReturn_Aligned"].dropna().to_numpy(dtype=np.float64)
    worst_1d_pct = float(np.min(active_rets) * 100.0) if len(active_rets) else 0.0
    crisis_vol_pct = float(np.std(active_rets, ddof=1) * np.sqrt(252.0) * 100.0) if len(active_rets) >= 5 else 0.0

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
        "RecoveryDate": rec_date_str,
        "RecoveryStatus": rec_status,
        "Worst_1D_Pct": round(worst_1d_pct, 2),
        "Crisis_AnnVol_Pct": round(crisis_vol_pct, 2),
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
    returning full Peak-to-Trough, Recovery (MTTR), S&P 500 Cushion Spread, and Base=100 curves.
    """
    meta = CRISIS_CATALOG.get(crisis_key, CRISIS_CATALOG["COVID_2020"])
    tickers = ASSET_GROUPS.get(group, ASSET_GROUPS["Core_Global"])
    start_dt = pd.Timestamp(meta["start"])
    end_dt = pd.Timestamp(meta["end"])

    panel = _load_full_panel_for_tickers(tickers)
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

    sc_df = pd.DataFrame(rows)
    curves_df = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()

    # Compute Cushion / Outperformance Spread vs. US S&P 500 (^GSPC)
    sp_match = sc_df[sc_df["Ticker"] == "^GSPC"]
    sp_dd = float(sp_match["PeakToTrough_DD_Pct"].iloc[0]) if not sp_match.empty else 0.0
    sp_ret = float(sp_match["WindowReturn_Pct"].iloc[0]) if not sp_match.empty else 0.0

    sc_df["DD_Cushion_vs_SP500_Pct"] = (sc_df["PeakToTrough_DD_Pct"] - sp_dd).round(2)
    sc_df["Ret_Spread_vs_SP500_Pct"] = (sc_df["WindowReturn_Pct"] - sp_ret).round(2)
    sc_df = sc_df.sort_values("PeakToTrough_DD_Pct", ascending=False).reset_index(drop=True)

    best_shield = sc_df.iloc[0]
    hardest_hit = sc_df.iloc[-1]
    unrec_cnt = int((sc_df["RecoveryDate"] == "Unrecovered").sum())

    notes = {
        "finance_context": (
            f"{meta['name']} ({meta['shock_type']}): {meta['trigger']} Stress-testing distinct crisis archetypes "
            f"proves which hedges genuinely protect capital when equity correlations collapse toward 1.0."
        ),
        "ds_methodology": (
            f"Peak-to-Trough drawdowns are computed strictly inside {meta['start']} to {meta['end']}, while true "
            f"Mean Time to Recovery (MTTR in trading days) scans forward across the full post-trough history through "
            f"2026-12-09 to eliminate window-cutoff bias."
        ),
        "key_insight": (
            f"In '{meta['name']}' ({group}), {best_shield['AssetName']} ({best_shield['Ticker']}) held up best "
            f"(Peak-to-Trough {best_shield['PeakToTrough_DD_Pct']}%, Window Return {best_shield['WindowReturn_Pct']:+.2f}%, "
            f"Cushion vs S&P 500: {best_shield['DD_Cushion_vs_SP500_Pct']:+.2f}%). Hardest hit: "
            f"{hardest_hit['AssetName']} ({hardest_hit['PeakToTrough_DD_Pct']}%, Worst 1D: {hardest_hit['Worst_1D_Pct']}%, "
            f"Recovery: {hardest_hit['RecoveryStatus']}). Unrecovered assets in this group: {unrec_cnt}/{len(sc_df)}."
        ),
        "graph_summary": (
            f"Base=100 Crisis Replay ({meta['start']} -> {meta['end']}): S&P 500 suffered a {sp_dd}% Peak-to-Trough "
            f"drawdown ({sp_ret:+.2f}% window return), contrasting starkly against {best_shield['Ticker']} "
            f"({best_shield['PeakToTrough_DD_Pct']}%) and {hardest_hit['Ticker']} ({hardest_hit['PeakToTrough_DD_Pct']}%)."
        ),
        "table_summary": (
            f"Ranked all {len(sc_df)} assets in '{group}' from most resilient (smallest Peak-to-Trough drawdown) "
            f"to hardest hit, alongside exact forward Recovery Trading Days (MTTR)."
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
    Compares Peak-to-Trough Drawdowns (%) across all 5 historical global shocks (2015–2026)
    for the Top-5 Markets, Safe Havens (GLD, TLT, DXY, BTC), Brent Oil & Bellwether Contrasts (RELIANCE.NS, XOM, NVDA).
    """
    matrix_tickers = [
        "^GSPC", "^NDX", "^FTSE", "^GDAXI", "^N225", "^HSI", "^NSEI",
        "GLD", "TLT", "DX-Y.NYB", "BZ=F", "BTC-USD",
        "NVDA", "XOM", "RELIANCE.NS",
    ]
    panel = _load_full_panel_for_tickers(matrix_tickers)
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
            m, _ = _analyze_single_asset_in_crisis(sub, pd.Timestamp(cm["start"]), pd.Timestamp(cm["end"]))
            dd_val = m["PeakToTrough_DD_Pct"] if m else np.nan
            row[col_name] = dd_val
            if pd.notna(dd_val):
                dds.append(float(dd_val))

        row["Avg_5Crisis_DD_Pct"] = round(float(np.mean(dds)), 2) if dds else np.nan
        row["Worst_Crisis_DD_Pct"] = round(float(np.min(dds)), 2) if dds else np.nan
        rows.append(row)

    mat_df = pd.DataFrame(rows).sort_values("Avg_5Crisis_DD_Pct", ascending=False).reset_index(drop=True)
    most_resilient = mat_df.iloc[0]
    most_fragile = mat_df.iloc[-1]

    # Explicit Deflation (2020) vs Inflation (2022) TLT bond lesson
    tlt_row = mat_df[mat_df["Ticker"] == "TLT"].iloc[0]
    gld_row = mat_df[mat_df["Ticker"] == "GLD"].iloc[0]
    rel_row = mat_df[mat_df["Ticker"] == "RELIANCE.NS"].iloc[0]

    notes = {
        "table_summary": (
            f"All-Weather Cross-Crisis Audit (5 Shocks, 2015–2026): {most_resilient['AssetName']} ({most_resilient['Ticker']}) "
            f"posted the shallowest average crisis drawdown ({most_resilient['Avg_5Crisis_DD_Pct']}%), whereas "
            f"{most_fragile['AssetName']} averaged {most_fragile['Avg_5Crisis_DD_Pct']}%. Key Hedge Rotation Lesson: "
            f"US Treasuries (TLT) buffered 2020 COVID ({tlt_row['2020_COVID_DD']}% DD) but broke down in 2022 Inflation "
            f"({tlt_row['2022_Rates_DD']}% DD), while Gold (GLD) averaged {gld_row['Avg_5Crisis_DD_Pct']}% across all 5 shocks. "
            f"India Bellwether RELIANCE.NS averaged {rel_row['Avg_5Crisis_DD_Pct']}% across all 5 global shocks."
        )
    }
    return {"matrix_df": mat_df, "notes": notes}


# =============================================================================
# 4. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 108)
    print("ANALYTICS MODULE 5 OF 7 (analytics05_crisis_stress_test.py) — STANDALONE TERMINAL AUDIT")
    print("=" * 108)

    # 1. Five-Crisis Cross-Regime Peak-to-Trough Matrix
    mat = build_cross_crisis_matrix()
    print("\n1. FIVE-CRISIS CROSS-REGIME PEAK-TO-TROUGH DRAWDOWN MATRIX (2015–2026, %):")
    print(mat["matrix_df"].to_string(index=False))
    print(f"\n   [Table Summary] {mat['notes']['table_summary']}")

    # 2. Deep-Dive Replay: 2020 COVID-19 Global Pandemic Crash (Core Global)
    c20 = replay_crisis_event("COVID_2020", group="Core_Global")
    cols_r = [
        "Ticker", "AssetName", "WindowReturn_Pct", "PeakToTrough_DD_Pct",
        "Days_To_Trough", "RecoveryStatus", "Worst_1D_Pct", "DD_Cushion_vs_SP500_Pct",
    ]
    print(f"\n2. CRISIS REPLAY — {c20['crisis_meta']['name']} (Core_Global):")
    print(c20["scorecard_df"][cols_r].to_string(index=False))
    print(f"   [Key Insight] {c20['notes']['key_insight']}")

    # 3. Deep-Dive Replay: Aug 2024 Yen Carry-Trade Unwind (Core Global)
    c24 = replay_crisis_event("YEN_UNWIND_2024", group="Core_Global")
    print(f"\n3. CRISIS REPLAY — {c24['crisis_meta']['name']} (Core_Global):")
    print(c24["scorecard_df"][cols_r].to_string(index=False))
    print(f"   [Graph Summary] {c24['notes']['graph_summary']}")

    # 4. Bellwether Stress Replay: 2025–2026 Tariff, ~5% Yield & Brent Energy Shock
    c26_bw = replay_crisis_event("MACRO_SHOCK_2025_26", group="Bellwethers")
    print(f"\n4. BELLWETHER REPLAY — {c26_bw['crisis_meta']['name']} (Incl. RELIANCE.NS vs. XOM vs. NVDA):")
    print(c26_bw["scorecard_df"][cols_r].to_string(index=False))
    print(f"   [Key Insight] {c26_bw['notes']['key_insight']}")
    print("=" * 108)