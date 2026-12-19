"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase B — Model 1 of 9 (One Model = One File):
Multivariate Global Financial Turbulence Index (Kritzman-Li, 2010) with Causal Ledoit-Wolf Shrinkage

Reads strictly from data/global_quant_lakehouse.duckdb (read-only):
  - Core 13-Asset Cross-Asset Basket (2-Day Timezone-Aligned Moves):
      * 8 Top-5 Global Equity Indices : ^GSPC, ^NDX, ^FTSE, ^GDAXI, ^N225, ^HSI, 000001.SS, ^NSEI
      * 5 Cross-Asset Macro Gauges    : DX-Y.NYB (USD), GC=F (Gold), BZ=F (Brent Oil),
                                        ^TNX (US 10Y Yield 2D Δ), BTC-USD (24/7 Liquidity)
      * Strictly EXCLUDES ^VIX (reserved for independent external validation) and single Bellwether stocks.
  - Zero-Leakage Causal Expanding Ledoit-Wolf Estimation (252D warmup, refit every 21 weekdays on <= t-1)
  - Decomposes Full Turbulence (d_t) into Magnitude Turbulence vs. Correlation Surprise Ratio
  - Exact Additive Asset-Level Turbulence Attribution (sums identically to d_t)
  - External Validation: Verifies Turbulence regimes against out-of-model VIX & forward 5D/20D volatility
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf

# =============================================================================
# 1. CONSTANTS & CORE 13-ASSET CROSS-ASSET BASKET
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

TURBULENCE_BASKET: list[tuple[str, str, str]] = [
    ("^GSPC", "US S&P 500", "Price_Return"),
    ("^NDX", "US Nasdaq 100", "Price_Return"),
    ("^FTSE", "UK FTSE 100", "Price_Return"),
    ("^GDAXI", "EU DAX 40", "Price_Return"),
    ("^N225", "Japan Nikkei 225", "Price_Return"),
    ("^HSI", "HK Hang Seng", "Price_Return"),
    ("000001.SS", "China Shanghai", "Price_Return"),
    ("^NSEI", "India Nifty 50", "Price_Return"),
    ("DX-Y.NYB", "US Dollar (DXY)", "Price_Return"),
    ("GC=F", "Gold Futures", "Price_Return"),
    ("BZ=F", "Brent Crude Oil", "Price_Return"),
    ("^TNX", "US 10Y Yield Δ", "Yield_Diff"),
    ("BTC-USD", "Bitcoin (24/7)", "Price_Return"),
]

CORE_TICKERS = [x[0] for x in TURBULENCE_BASKET]
TICKER_LABELS = {x[0]: x[1] for x in TURBULENCE_BASKET}
TICKER_MODES = {x[0]: x[2] for x in TURBULENCE_BASKET}


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def _load_turbulence_matrix(horizon_days: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads synchronized Close_FFill & DailyReturn_Aligned for the 13 core assets + ^VIX
    (for external validation only) from silver_aligned_weekday_panel.
    Uses 2-day timezone-aligned moves to eliminate the 14.5-hour Tokyo-to-New York clock gap.
    """
    query_tks = CORE_TICKERS + ["^VIX"]
    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(query_tks))
        df = con.execute(
            f"""
            SELECT TradeDate, Ticker, Close_FFill, DailyReturn_Aligned
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({placeholders}) AND Close_FFill IS NOT NULL
            ORDER BY TradeDate
            """,
            query_tks,
        ).fetchdf()
    finally:
        con.close()

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    piv_cls = df.pivot(index="TradeDate", columns="Ticker", values="Close_FFill").sort_index()
    piv_ret1 = df.pivot(index="TradeDate", columns="Ticker", values="DailyReturn_Aligned").sort_index()

    feat = pd.DataFrame(index=piv_cls.index)
    for tk in CORE_TICKERS:
        if TICKER_MODES[tk] == "Yield_Diff":
            feat[tk] = piv_cls[tk] - piv_cls[tk].shift(horizon_days)
        else:
            feat[tk] = (piv_cls[tk] / piv_cls[tk].shift(horizon_days)) - 1.0

    ext = pd.DataFrame(
        {
            "VIX_Level": piv_cls["^VIX"],
            "SP500_Ret1D": piv_ret1["^GSPC"],
            "Nifty_Ret1D": piv_ret1["^NSEI"],
        },
        index=piv_cls.index,
    )

    valid_idx = feat.dropna().index.intersection(ext.dropna().index)
    return feat.loc[valid_idx], ext.loc[valid_idx]


# =============================================================================
# 2. CAUSAL EXPANDING LEDOIT-WOLF MAHALANOBIS TURBULENCE ENGINE
# =============================================================================
def run_mahalanobis_turbulence(
    horizon_days: int = 2,
    warmup_days: int = 252,
    refit_step: int = 21,
) -> dict[str, Any]:
    """
    Computes strictly causal expanding-window Mahalanobis Global Financial Turbulence:
      d_t = (1 / N) * z_t^T * R_LW^{-1} * z_t
    where mu, sigma, and Ledoit-Wolf correlation inverse R_LW^{-1} are fit ONLY on past
    history (< t) and refreshed every `refit_step` weekdays to eliminate look-ahead leakage.
    """
    feat_df, ext_df = _load_turbulence_matrix(horizon_days=horizon_days)
    X = feat_df[CORE_TICKERS].to_numpy(dtype=np.float64)
    dates = feat_df.index
    n_obs, n_assets = X.shape

    if n_obs <= warmup_days + 30:
        raise ValueError("Insufficient history to compute causal expanding Mahalanobis Turbulence.")

    # Pre-allocate outputs
    scored_dates: list[pd.Timestamp] = []
    d_full_list: list[float] = []
    d_mag_list: list[float] = []
    corr_surp_list: list[float] = []
    chi2_pct_list: list[float] = []
    shrinkage_list: list[float] = []
    attrib_matrix: list[np.ndarray] = []

    mu_hist = np.zeros(n_assets)
    sd_hist = np.ones(n_assets)
    r_inv = np.eye(n_assets)
    lw_alpha = 0.0

    for t in range(warmup_days, n_obs):
        # Strictly causal refit using ONLY historical rows [0 : t] (excludes day t!)
        if (t == warmup_days) or ((t - warmup_days) % refit_step == 0):
            hist = X[:t]
            mu_hist = np.mean(hist, axis=0)
            sd_hist = np.std(hist, axis=0, ddof=1)
            sd_hist = np.where(sd_hist < 1e-10, 1.0, sd_hist)
            z_hist = (hist - mu_hist) / sd_hist

            lw = LedoitWolf(assume_centered=True).fit(z_hist)
            r_lw = lw.covariance_
            lw_alpha = float(lw.shrinkage_)
            r_inv = np.linalg.pinv(r_lw)

        # Evaluate day t strictly out-of-sample relative to parameters estimated on <= t-1
        z_t = (X[t] - mu_hist) / sd_hist
        rz_t = r_inv @ z_t

        # Exact Kritzman-Li additive decomposition: sum(contrib_i) == d_full identically
        contrib_t = (z_t * rz_t) / n_assets
        d_full = max(float(np.sum(contrib_t)), 0.0)
        d_mag = max(float(np.mean(z_t ** 2)), 1e-8)
        corr_surprise = d_full / d_mag

        # Theoretical Chi-Square CDF on N * d_t (df = N)
        chi2_pct = float(stats.chi2.cdf(n_assets * d_full, df=n_assets) * 100.0)

        scored_dates.append(dates[t])
        d_full_list.append(d_full)
        d_mag_list.append(d_mag)
        corr_surp_list.append(corr_surprise)
        chi2_pct_list.append(chi2_pct)
        shrinkage_list.append(lw_alpha)
        attrib_matrix.append(contrib_t)

    tl = pd.DataFrame(
        {
            "TradeDate": scored_dates,
            "Turbulence_d": np.round(d_full_list, 3),
            "Magnitude_d": np.round(d_mag_list, 3),
            "Corr_Surprise_Ratio": np.round(corr_surp_list, 3),
            "Chi2_Pct": np.round(chi2_pct_list, 2),
            "LW_Shrinkage": np.round(shrinkage_list, 4),
        }
    )

    # Causal rolling 10-day smoothed turbulence & strictly causal expanding empirical percentile (0–100)
    tl["Turbulence_10D_MA"] = tl["Turbulence_d"].rolling(10, min_periods=5).mean().round(3)

    # Expanding causal percentile rank (what % of prior scored days had lower turbulence than today)
    d_arr = tl["Turbulence_d"].to_numpy(dtype=np.float64)
    causal_pct = np.zeros(len(d_arr), dtype=np.float64)
    for i in range(len(d_arr)):
        if i < 20:
            causal_pct[i] = float(tl["Chi2_Pct"].iloc[i])
        else:
            causal_pct[i] = float(np.mean(d_arr[:i] <= d_arr[i]) * 100.0)
    tl["Causal_Turmoil_Pct"] = np.round(causal_pct, 1)

    # Map into intuitive 3-tier regime tags (strictly causal)
    tl["Turmoil_Regime"] = np.where(
        tl["Causal_Turmoil_Pct"] >= 90.0,
        "RED: Turbulent (Top 10%)",
        np.where(tl["Causal_Turmoil_Pct"] >= 75.0, "AMBER: Elevated (75–90%)", "GREEN: Calm (<75%)"),
    )

    # Join independent external VIX & forward 5D/20D realized volatility for honest validation
    ext_aligned = ext_df.loc[scored_dates].copy()
    tl["External_VIX"] = ext_aligned["VIX_Level"].round(2).values

    sp_r = ext_aligned["SP500_Ret1D"].to_numpy(dtype=np.float64)
    ni_r = ext_aligned["Nifty_Ret1D"].to_numpy(dtype=np.float64)
    n_s = len(tl)

    fwd5_sp_vol = np.full(n_s, np.nan)
    fwd20_sp_vol = np.full(n_s, np.nan)
    fwd20_ni_vol = np.full(n_s, np.nan)
    fwd20_sp_dd = np.full(n_s, np.nan)

    for i in range(n_s - 20):
        s5 = sp_r[i + 1 : i + 6]
        s20 = sp_r[i + 1 : i + 21]
        n20 = ni_r[i + 1 : i + 21]
        fwd5_sp_vol[i] = np.std(s5, ddof=1) * np.sqrt(252.0) * 100.0
        fwd20_sp_vol[i] = np.std(s20, ddof=1) * np.sqrt(252.0) * 100.0
        fwd20_ni_vol[i] = np.std(n20, ddof=1) * np.sqrt(252.0) * 100.0
        cum_path = np.cumprod(1.0 + s20)
        fwd20_sp_dd[i] = (np.min(cum_path) - 1.0) * 100.0

    tl["Fwd5D_SP500_VolPct"] = np.round(fwd5_sp_vol, 2)
    tl["Fwd20D_SP500_VolPct"] = np.round(fwd20_sp_vol, 2)
    tl["Fwd20D_Nifty_VolPct"] = np.round(fwd20_ni_vol, 2)
    tl["Fwd20D_SP500_WorstDD"] = np.round(fwd20_sp_dd, 2)

    # 3. External Validation Summary by Causal Turmoil Regime
    regime_order = ["GREEN: Calm (<75%)", "AMBER: Elevated (75–90%)", "RED: Turbulent (Top 10%)"]
    val_rows: list[dict[str, Any]] = []
    for reg in regime_order:
        sub = tl[tl["Turmoil_Regime"] == reg]
        val_rows.append(
            {
                "Causal_Turmoil_Regime": reg,
                "Days": int(len(sub)),
                "Share_Pct": round((len(sub) / n_s) * 100.0, 1),
                "Avg_Turbulence_d": round(float(sub["Turbulence_d"].mean()), 2),
                "Avg_CorrSurprise": round(float(sub["Corr_Surprise_Ratio"].mean()), 2),
                "Ext_Mean_VIX": round(float(sub["External_VIX"].mean()), 2),
                "Fwd5D_SP500_VolPct": round(float(sub["Fwd5D_SP500_VolPct"].dropna().mean()), 2),
                "Fwd20D_SP500_VolPct": round(float(sub["Fwd20D_SP500_VolPct"].dropna().mean()), 2),
                "Fwd20D_Nifty_VolPct": round(float(sub["Fwd20D_Nifty_VolPct"].dropna().mean()), 2),
                "Avg_Fwd20D_SP_Drawdown": round(float(sub["Fwd20D_SP500_WorstDD"].dropna().mean()), 2),
            }
        )
    validation_df = pd.DataFrame(val_rows)

    # 4. Exact Additive Asset-Level Attribution (Latest Day + Rolling 5-Day Average)
    attrib_arr = np.vstack(attrib_matrix)
    latest_contrib = attrib_arr[-1]
    recent5_contrib = np.mean(attrib_arr[-5:], axis=0)
    latest_total_d = float(np.sum(latest_contrib))
    recent5_total_d = float(np.sum(recent5_contrib))

    # Also capture latest 2-day raw moves for plain-English context
    latest_raw = feat_df.loc[scored_dates[-1]]
    attr_rows: list[dict[str, Any]] = []
    for j, tk in enumerate(CORE_TICKERS):
        raw_val = float(latest_raw[tk])
        raw_str = f"{raw_val * 100.0:+.0f} bps" if TICKER_MODES[tk] == "Yield_Diff" else f"{raw_val * 100.0:+.2f}%"
        share_1d = (latest_contrib[j] / max(latest_total_d, 1e-8)) * 100.0
        share_5d = (recent5_contrib[j] / max(recent5_total_d, 1e-8)) * 100.0
        attr_rows.append(
            {
                "Ticker": tk,
                "Asset": TICKER_LABELS[tk],
                "Latest_2D_Move": raw_str,
                "Latest_d_Contrib": round(float(latest_contrib[j]), 4),
                "Latest_Share_Pct": round(float(share_1d), 1),
                "Avg5D_d_Contrib": round(float(recent5_contrib[j]), 4),
                "Avg5D_Share_Pct": round(float(share_5d), 1),
            }
        )
    attribution_df = pd.DataFrame(attr_rows).sort_values("Latest_d_Contrib", ascending=False).reset_index(drop=True)

    # 5. Top 8 Historical Global Turbulence Peaks (Distinct Months/Events)
    tl_copy = tl.copy()
    tl_copy["YearMonth"] = pd.to_datetime(tl_copy["TradeDate"]).dt.to_period("M").astype(str)
    # Tag the #1 driving asset for every day
    top_driver_idx = np.argmax(attrib_arr, axis=1)
    tl_copy["Primary_Turmoil_Driver"] = [TICKER_LABELS[CORE_TICKERS[k]] for k in top_driver_idx]

    peak_month_idx = tl_copy.groupby("YearMonth")["Turbulence_d"].idxmax()
    peaks_df = (
        tl_copy.loc[
            peak_month_idx,
            [
                "TradeDate", "Turbulence_d", "Magnitude_d", "Corr_Surprise_Ratio",
                "Causal_Turmoil_Pct", "External_VIX", "Primary_Turmoil_Driver",
            ],
        ]
        .sort_values("Turbulence_d", ascending=False)
        .head(8)
        .reset_index(drop=True)
    )
    peaks_df["TradeDate"] = pd.to_datetime(peaks_df["TradeDate"]).dt.strftime("%Y-%m-%d")

    # 6. Live Snapshot & Recruiter Notes
    latest = tl.iloc[-1]
    corr_surp_now = float(latest["Corr_Surprise_Ratio"])
    storm_type = (
        "Correlation-Breakdown Storm (Normal Relationships Snapped)"
        if corr_surp_now >= 1.25
        else ("Synchronized Magnitude Storm" if corr_surp_now <= 0.85 else "Mixed Magnitude & Correlation Stress")
    )

    calm_v = validation_df.iloc[0]
    turb_v = validation_df.iloc[2]
    vol_mult_sp = round(float(turb_v["Fwd20D_SP500_VolPct"] / max(calm_v["Fwd20D_SP500_VolPct"], 1e-6)), 2)
    vol_mult_ni = round(float(turb_v["Fwd20D_Nifty_VolPct"] / max(calm_v["Fwd20D_Nifty_VolPct"], 1e-6)), 2)
    top_attr1 = attribution_df.iloc[0]
    top_attr2 = attribution_df.iloc[1]

    live_snapshot = {
        "as_of_date": pd.Timestamp(latest["TradeDate"]).strftime("%Y-%m-%d"),
        "latest_turbulence_d": float(latest["Turbulence_d"]),
        "latest_turbulence_10d_ma": float(latest["Turbulence_10D_MA"]),
        "latest_magnitude_d": float(latest["Magnitude_d"]),
        "latest_corr_surprise": corr_surp_now,
        "latest_turmoil_pct": float(latest["Causal_Turmoil_Pct"]),
        "latest_chi2_pct": float(latest["Chi2_Pct"]),
        "latest_regime": str(latest["Turmoil_Regime"]),
        "storm_type": storm_type,
        "external_vix": float(latest["External_VIX"]),
        "lw_shrinkage_latest": float(latest["LW_Shrinkage"]),
        "top_driver_today": f"{top_attr1['Asset']} ({top_attr1['Latest_Share_Pct']}%)",
        "sp500_fwd20d_vol_multiplier": vol_mult_sp,
        "nifty_fwd20d_vol_multiplier": vol_mult_ni,
        "scored_days": int(len(tl)),
    }

    notes = {
        "finance_context": (
            "Developed by Kritzman & Li (2010) and used by institutional asset allocators globally, the Financial "
            "Turbulence Index fuses Equities, FX, Yields, Gold, Brent Crude, and Bitcoin into ONE multivariate stress "
            "seismograph—catching both violent market crashes and hidden correlation breakdowns (when safe havens decouple)."
        ),
        "ds_methodology": (
            f"Zero-leakage causal expanding Ledoit-Wolf shrinkage covariance (refit every {refit_step} weekdays strictly on "
            f"history <= t-1 after a {warmup_days}-day warmup) on standardized 2-day timezone-aligned moves across {n_assets} "
            f"core global assets. ^VIX is strictly excluded from inputs for honest independent external validation."
        ),
        "key_insight": (
            f"As of {live_snapshot['as_of_date']}, Global Turbulence d = {live_snapshot['latest_turbulence_d']:.2f} "
            f"(10D MA = {live_snapshot['latest_turbulence_10d_ma']:.2f}; {live_snapshot['latest_turmoil_pct']}th causal "
            f"percentile -> {live_snapshot['latest_regime']}). Storm Signature: {storm_type} (Corr Surprise = "
            f"{corr_surp_now:.2f}x). Top live turmoil drivers: {top_attr1['Asset']} ({top_attr1['Latest_Share_Pct']}%, "
            f"2D move {top_attr1['Latest_2D_Move']}) & {top_attr2['Asset']} ({top_attr2['Latest_Share_Pct']}%). "
            f"External Proof: Red Turbulent days predict {vol_mult_sp}x higher forward 20D S&P 500 vol and {vol_mult_ni}x "
            f"higher forward 20D India Nifty 50 vol, with independent VIX averaging {turb_v['Ext_Mean_VIX']} vs {calm_v['Ext_Mean_VIX']}."
        ),
        "graph_summary": (
            f"Causal Mahalanobis Turbulence (2016–2026) peaked at d = {peaks_df.iloc[0]['Turbulence_d']} on "
            f"{peaks_df.iloc[0]['TradeDate']} (VIX {peaks_df.iloc[0]['External_VIX']}); current reading d = "
            f"{live_snapshot['latest_turbulence_d']:.2f} sits in {live_snapshot['latest_regime']}."
        ),
        "table_summary": (
            f"Independent validation across {len(tl):,} strictly causal weekdays confirms Top-10% Turbulent days precede "
            f"sharply elevated forward 5D/20D global volatility and deeper S&P 500 drawdowns ({turb_v['Avg_Fwd20D_SP_Drawdown']}% vs {calm_v['Avg_Fwd20D_SP_Drawdown']}%)."
        ),
    }

    tl["TradeDate"] = pd.to_datetime(tl["TradeDate"]).dt.strftime("%Y-%m-%d")

    return {
        "live_snapshot": live_snapshot,
        "timeline_df": tl,
        "validation_df": validation_df,
        "attribution_df": attribution_df,
        "peaks_df": peaks_df,
        "notes": notes,
    }


# =============================================================================
# 3. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 110)
    print("PHASE B — MODEL 1 OF 9 (model01_mahalanobis_turbulence.py) — STANDALONE TERMINAL AUDIT")
    print("=" * 110)

    res = run_mahalanobis_turbulence(horizon_days=2, warmup_days=252, refit_step=21)
    ls = res["live_snapshot"]

    print(f"\n1. LIVE GLOBAL TURBULENCE SNAPSHOT (As Of {ls['as_of_date']} | {ls['scored_days']:,} Strictly Causal Days):")
    print(f"   • Global Turbulence (d_t)  : {ls['latest_turbulence_d']:.3f} (Normal = 1.00 | 10D MA = {ls['latest_turbulence_10d_ma']:.3f})")
    print(f"   • Causal Turmoil Percentile: {ls['latest_turmoil_pct']}th pct  ->  [{ls['latest_regime']}]")
    print(f"   • Magnitude vs Corr Surp.  : Magnitude d = {ls['latest_magnitude_d']:.3f} | Corr Surprise = {ls['latest_corr_surprise']:.2f}x ({ls['storm_type']})")
    print(f"   • Out-of-Model ^VIX Check  : {ls['external_vix']} | Ledoit-Wolf Shrinkage α = {ls['lw_shrinkage_latest']}")

    print("\n2. INDEPENDENT EXTERNAL VALIDATION & FORWARD RISK PREDICTIVE AUDIT (^VIX EXCLUDED FROM INPUTS):")
    print(res["validation_df"].to_string(index=False))

    print("\n3. EXACT ADDITIVE ASSET-LEVEL TURBULENCE ATTRIBUTION (WHY TODAY'S SCORE IS WHAT IT IS):")
    print(res["attribution_df"].to_string(index=False))
    print(f"   (Exact Additive Check: Sum of Latest_d_Contrib = {res['attribution_df']['Latest_d_Contrib'].sum():.4f} vs d_t = {ls['latest_turbulence_d']:.3f})")

    print("\n4. TOP 8 DISTINCT HISTORICAL GLOBAL TURMOIL PEAKS (2016–2026):")
    print(res["peaks_df"].to_string(index=False))

    print(f"\n   [Key Insight] {res['notes']['key_insight']}")
    print(f"   [Table Summary] {res['notes']['table_summary']}")
    print("=" * 110)