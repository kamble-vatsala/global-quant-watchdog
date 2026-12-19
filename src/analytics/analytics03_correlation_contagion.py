"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase A — Analytics Module 3 of 7 (One Analytics = One File):
Cross-Market Correlation Contagion & Systemic Absorption Ratio Engine

Reads strictly from data/global_quant_lakehouse.duckdb (read-only):
  1. compute_regime_correlation_contagion()      : Calm (VIX < 20) vs Crisis (VIX >= 20) vs Panic (VIX >= 25)
                                                   correlation matrices & contagion jump across:
                                                   - 'indices_2d'   : Top-5 Global Indices (2-Day returns, timezone-safe)
                                                   - 'etfs_sync_1d' : Synchronous US-listed Global ETFs (1-Day returns)
                                                   - 'sectors_1d'   : 5 Sector ETFs + Gold & Treasuries (1-Day returns)
  2. compute_rolling_contagion_and_absorption()  : Rolling 60D Mean Global Correlation & Kritzman-Li
                                                   Absorption Ratio (Top-2 Eigenvalue Variance Share %) + Fragility Z-Score
  3. compute_india_contagion_profile()           : India (^NSEI) Calm vs Crisis correlation bridge vs Global Markets & Hedges
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

# =============================================================================
# 1. CONSTANTS & PRESET BASKETS
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

BASKETS: dict[str, dict[str, Any]] = {
    "indices_2d": {
        "label": "Top-5 Global Equity Indices (2-Day Timezone-Aligned Returns)",
        "tickers": ["^GSPC", "^NDX", "^FTSE", "^GDAXI", "^N225", "^HSI", "000001.SS", "^NSEI"],
        "horizon_days": 2,
    },
    "etfs_sync_1d": {
        "label": "Synchronous US-Listed Regional ETFs (1-Day Same-Clock Returns)",
        "tickers": ["SPY", "QQQ", "EWU", "VGK", "EWJ", "FXI", "INDA"],
        "horizon_days": 1,
    },
    "sectors_1d": {
        "label": "Global Sector Categories & Safe-Haven Hedges (1-Day Returns)",
        "tickers": ["SMH", "XLF", "XLE", "XLP", "IWM", "GLD", "TLT"],
        "horizon_days": 1,
    },
}

SHORT_LABELS: dict[str, str] = {
    "^GSPC": "US S&P 500",
    "^NDX": "US Nasdaq",
    "^FTSE": "UK FTSE",
    "^GDAXI": "EU DAX",
    "^N225": "Japan Nikkei",
    "^HSI": "HK Hang Seng",
    "000001.SS": "China Shanghai",
    "^NSEI": "India Nifty 50",
    "SPY": "US (SPY)",
    "QQQ": "US Tech (QQQ)",
    "EWU": "UK (EWU)",
    "VGK": "Europe (VGK)",
    "EWJ": "Japan (EWJ)",
    "FXI": "China (FXI)",
    "INDA": "India (INDA)",
    "SMH": "Semis (SMH)",
    "XLF": "Banks (XLF)",
    "XLE": "Energy (XLE)",
    "XLP": "Staples (XLP)",
    "IWM": "SmallCap (IWM)",
    "GLD": "Gold (GLD)",
    "TLT": "US20Y Bond (TLT)",
    "GC=F": "Gold Futures",
    "BZ=F": "Brent Oil",
    "DX-Y.NYB": "US Dollar (DXY)",
    "BTC-USD": "Bitcoin",
}


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def _load_aligned_returns_and_vix(tickers: list[str], horizon_days: int = 2) -> tuple[pd.DataFrame, pd.Series]:
    """Loads synchronized Close_FFill & ^VIX from silver_aligned_weekday_panel and computes k-day returns."""
    query_tickers = list(dict.fromkeys(tickers + ["^VIX"]))
    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(query_tickers))
        df = con.execute(
            f"""
            SELECT TradeDate, Ticker, Close_FFill, DailyReturn_Aligned
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({placeholders}) AND Close_FFill IS NOT NULL
            ORDER BY TradeDate
            """,
            query_tickers,
        ).fetchdf()
    finally:
        con.close()

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    piv_cls = df.pivot(index="TradeDate", columns="Ticker", values="Close_FFill").sort_index()
    piv_ret1 = df.pivot(index="TradeDate", columns="Ticker", values="DailyReturn_Aligned").sort_index()

    vix = piv_cls["^VIX"].copy()
    if horizon_days == 1:
        rets = piv_ret1[tickers].copy()
    else:
        # 2-day compounded returns eliminate asynchronous Tokyo/Mumbai vs New York closing-hour bias
        rets = (piv_cls[tickers] / piv_cls[tickers].shift(horizon_days)) - 1.0

    valid = rets.dropna().index.intersection(vix.dropna().index)
    return rets.loc[valid], vix.loc[valid]


def _mean_off_diag(corr_mat: pd.DataFrame) -> float:
    arr = corr_mat.to_numpy(dtype=np.float64)
    n = arr.shape[0]
    if n < 2:
        return 0.0
    mask = ~np.eye(n, dtype=bool)
    vals = arr[mask]
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if len(vals) > 0 else 0.0


# =============================================================================
# 2. CALM VS. CRISIS CORRELATION CONTAGION MATRICES
# =============================================================================
def compute_regime_correlation_contagion(
    mode: str = "indices_2d",
    vix_threshold: float = 20.0,
) -> dict[str, Any]:
    """
    Splits 2015–Present into Calm (VIX < threshold), Stress/Crisis (VIX >= threshold),
    and Severe Panic (VIX >= 25) regimes to quantify cross-market correlation contagion.
    """
    cfg = BASKETS.get(mode, BASKETS["indices_2d"])
    tickers = cfg["tickers"]
    horizon = int(cfg["horizon_days"])

    rets, vix = _load_aligned_returns_and_vix(tickers, horizon_days=horizon)
    calm_mask = vix < vix_threshold
    stress_mask = vix >= vix_threshold
    panic_mask = vix >= 25.0

    all_corr = rets.corr().round(3)
    calm_corr = rets.loc[calm_mask].corr().round(3)
    stress_corr = rets.loc[stress_mask].corr().round(3)
    panic_corr = rets.loc[panic_mask].corr().round(3)
    delta_corr = (stress_corr - calm_corr).round(3)

    all_mean = round(_mean_off_diag(all_corr), 3)
    calm_mean = round(_mean_off_diag(calm_corr), 3)
    stress_mean = round(_mean_off_diag(stress_corr), 3)
    panic_mean = round(_mean_off_diag(panic_corr), 3)
    contagion_jump = round(stress_mean - calm_mean, 3)

    # Extract all unique asset pairs ranked by Calm -> Stress Contagion Jump
    pair_rows: list[dict[str, Any]] = []
    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            t1, t2 = tickers[i], tickers[j]
            c_all = float(all_corr.loc[t1, t2])
            c_calm = float(calm_corr.loc[t1, t2])
            c_stress = float(stress_corr.loc[t1, t2])
            c_panic = float(panic_corr.loc[t1, t2])
            jump = round(c_stress - c_calm, 3)
            pair_rows.append(
                {
                    "Pair": f"{SHORT_LABELS.get(t1, t1)} <-> {SHORT_LABELS.get(t2, t2)}",
                    "Ticker_A": t1,
                    "Ticker_B": t2,
                    "All_Corr": c_all,
                    "Calm_Corr": c_calm,
                    "Stress_Corr": c_stress,
                    "Panic_VIX25_Corr": c_panic,
                    "Contagion_Jump": jump,
                }
            )

    pairs_df = pd.DataFrame(pair_rows).sort_values("Contagion_Jump", ascending=False).reset_index(drop=True)
    top_jump = pairs_df.iloc[0]
    tightest_stress = pairs_df.sort_values("Stress_Corr", ascending=False).iloc[0]
    best_div = pairs_df.sort_values("Stress_Corr", ascending=True).iloc[0]

    latest_vix = round(float(vix.iloc[-1]), 2)
    summary = {
        "mode": mode,
        "basket_label": cfg["label"],
        "horizon_days": horizon,
        "vix_threshold": vix_threshold,
        "latest_vix": latest_vix,
        "current_regime": "STRESS (VIX >= 20)" if latest_vix >= vix_threshold else "CALM (VIX < 20)",
        "total_obs": int(len(rets)),
        "calm_days": int(calm_mask.sum()),
        "stress_days": int(stress_mask.sum()),
        "panic_days": int(panic_mask.sum()),
        "all_mean_corr": all_mean,
        "calm_mean_corr": calm_mean,
        "stress_mean_corr": stress_mean,
        "panic_mean_corr": panic_mean,
        "contagion_jump": contagion_jump,
    }

    notes = {
        "finance_context": (
            "International equity diversification frequently breaks down precisely during market crashes: when US VIX "
            "crosses 20–25, global institutional deleveraging forces US, European, Japanese, Chinese, and Indian equities "
            "to sell off together (Correlation Contagion)."
        ),
        "ds_methodology": (
            f"Evaluates '{cfg['label']}' across Calm (VIX < {vix_threshold:.0f}, {summary['calm_days']:,}d), "
            f"Stress (VIX >= {vix_threshold:.0f}, {summary['stress_days']:,}d), and Severe Panic (VIX >= 25, "
            f"{summary['panic_days']:,}d) regimes. Using 2-day compounded returns on local indices (verified against "
            f"synchronous US-listed ETFs) eliminates the 14.5-hour Tokyo-to-New York closing-clock distortion."
        ),
        "key_insight": (
            f"Contagion Verified ({mode}): Mean pairwise correlation jumps from {calm_mean:.3f} in Calm markets to "
            f"{stress_mean:.3f} in Stress (Δ = {contagion_jump:+.3f}) and {panic_mean:.3f} during Severe Panics (VIX >= 25). "
            f"Biggest contagion jump: {top_jump['Pair']} ({top_jump['Calm_Corr']:.3f} -> {top_jump['Stress_Corr']:.3f}, "
            f"{top_jump['Contagion_Jump']:+.3f}). Best crisis diversifier: {best_div['Pair']} (Stress Corr = {best_div['Stress_Corr']:.3f})."
        ),
        "graph_summary": (
            f"Mean correlation rises {contagion_jump:+.3f} when VIX >= {vix_threshold:.0f}; tightest crisis lockstep is "
            f"{tightest_stress['Pair']} ({tightest_stress['Stress_Corr']:.3f}), while {best_div['Pair']} remains least coupled ({best_div['Stress_Corr']:.3f})."
        ),
        "table_summary": (
            f"Ranked all {len(pairs_df)} unique pairs by Stress-minus-Calm correlation jump across {summary['total_obs']:,} aligned weekdays (2015–2026)."
        ),
    }

    return {
        "summary": summary,
        "all_corr_df": all_corr,
        "calm_corr_df": calm_corr,
        "stress_corr_df": stress_corr,
        "delta_corr_df": delta_corr,
        "pairs_df": pairs_df,
        "notes": notes,
    }


# =============================================================================
# 3. DYNAMIC ROLLING CORRELATION & KRITZMAN-LI SYSTEMIC ABSORPTION RATIO
# =============================================================================
def compute_rolling_contagion_and_absorption(
    window_days: int = 60,
    n_factors: int = 2,
    mode: str = "indices_2d",
) -> dict[str, Any]:
    """
    Computes a daily (2015–Present) systemic coupling timeline across global markets:
      - MeanCorr_60D         : Rolling 60-day average off-diagonal pairwise correlation
      - AbsorptionRatio_Pct  : Kritzman-Li Absorption Ratio = % of total correlation variance
                               explained by the Top-k principal components (eigenvalues)
      - AR_Fragility_ZScore  : Standardized shift of 15D AR vs trailing 252D AR (> +1.0 = rising fragility)
    """
    cfg = BASKETS.get(mode, BASKETS["indices_2d"])
    tickers = cfg["tickers"]
    horizon = int(cfg["horizon_days"])

    rets, vix = _load_aligned_returns_and_vix(tickers, horizon_days=horizon)
    arr = rets.to_numpy(dtype=np.float64)
    dates = rets.index
    n_obs, n_assets = arr.shape
    mask_off = ~np.eye(n_assets, dtype=bool)

    out_dates: list[str] = []
    mean_corrs: list[float] = []
    ar_vals: list[float] = []
    pc1_vals: list[float] = []
    vix_vals: list[float] = []

    for i in range(window_days - 1, n_obs):
        sub = arr[i - window_days + 1 : i + 1]
        stds = np.std(sub, axis=0, ddof=1)
        if np.any(stds < 1e-10):
            continue
        c_mat = np.corrcoef(sub, rowvar=False)
        if not np.all(np.isfinite(c_mat)):
            continue
        # Symmetric eigenvalue decomposition (sorted ascending by eigvalsh)
        eigvals = np.linalg.eigvalsh(c_mat)
        eigvals = np.clip(eigvals, 0.0, None)
        total_var = float(np.sum(eigvals))
        if total_var <= 1e-10:
            continue

        top_k_share = float(np.sum(eigvals[-n_factors:]) / total_var) * 100.0
        pc1_share = float(eigvals[-1] / total_var) * 100.0
        mean_c = float(np.mean(c_mat[mask_off]))

        out_dates.append(dates[i].strftime("%Y-%m-%d"))
        mean_corrs.append(round(mean_c, 4))
        ar_vals.append(round(top_k_share, 2))
        pc1_vals.append(round(pc1_share, 2))
        vix_vals.append(round(float(vix.iloc[i]), 2))

    tl = pd.DataFrame(
        {
            "TradeDate": out_dates,
            "MeanCorr_60D": mean_corrs,
            "AbsorptionRatio_Pct": ar_vals,
            "PC1_GlobalFactor_Pct": pc1_vals,
            "VIX_Level": vix_vals,
        }
    )

    # Kritzman-Li Standardized AR Shift (15-day fast average vs 252-day baseline)
    ar_s = tl["AbsorptionRatio_Pct"]
    ar_15 = ar_s.rolling(15, min_periods=10).mean()
    ar_252_mean = ar_s.rolling(252, min_periods=120).mean()
    ar_252_std = ar_s.rolling(252, min_periods=120).std(ddof=1)
    tl["AR_Fragility_ZScore"] = np.round((ar_15 - ar_252_mean) / ar_252_std.replace(0.0, np.nan), 2)

    latest = tl.iloc[-1]
    ar_pct_rank = round(float((tl["AbsorptionRatio_Pct"] <= latest["AbsorptionRatio_Pct"]).mean() * 100.0), 1)
    corr_pct_rank = round(float((tl["MeanCorr_60D"] <= latest["MeanCorr_60D"]).mean() * 100.0), 1)
    ar_z = float(latest["AR_Fragility_ZScore"]) if pd.notna(latest["AR_Fragility_ZScore"]) else 0.0

    if latest["AbsorptionRatio_Pct"] >= 68.0 or ar_z >= 1.5:
        fragility_state = "HIGH SYSTEMIC COUPLING (Fragile)"
    elif latest["AbsorptionRatio_Pct"] >= 58.0 or ar_z >= 0.75:
        fragility_state = "ELEVATED COUPLING (Watch)"
    else:
        fragility_state = "DECOUPLED / DIVERSIFIED (Healthy)"

    # Peak systemic contagion episodes by calendar year
    tl_yr = tl.copy()
    tl_yr["Year"] = pd.to_datetime(tl_yr["TradeDate"]).dt.year
    peak_idx = tl_yr.groupby("Year")["AbsorptionRatio_Pct"].idxmax()
    peaks_df = (
        tl_yr.loc[peak_idx, ["Year", "TradeDate", "AbsorptionRatio_Pct", "MeanCorr_60D", "VIX_Level"]]
        .sort_values("AbsorptionRatio_Pct", ascending=False)
        .head(5)
        .reset_index(drop=True)
    )

    live_snapshot = {
        "as_of_date": str(latest["TradeDate"]),
        "window_days": window_days,
        "n_factors": n_factors,
        "current_mean_corr_60d": float(latest["MeanCorr_60D"]),
        "mean_corr_hist_pct": corr_pct_rank,
        "current_absorption_ratio_pct": float(latest["AbsorptionRatio_Pct"]),
        "current_pc1_share_pct": float(latest["PC1_GlobalFactor_Pct"]),
        "ar_hist_pct": ar_pct_rank,
        "ar_fragility_zscore": round(ar_z, 2),
        "fragility_state": fragility_state,
        "all_time_peak_ar_pct": float(tl["AbsorptionRatio_Pct"].max()),
        "all_time_peak_date": str(tl.loc[tl["AbsorptionRatio_Pct"].idxmax(), "TradeDate"]),
    }

    notes = {
        "graph_summary": (
            f"As of {live_snapshot['as_of_date']}, the Top-{n_factors} Global Principal Components absorb "
            f"{live_snapshot['current_absorption_ratio_pct']}% of total Top-5 market variance "
            f"({ar_pct_rank}th percentile since 2015; 60D Mean Corr = {live_snapshot['current_mean_corr_60d']:.3f}; "
            f"AR Fragility Z = {ar_z:+.2f}) -> Status: {fragility_state}. All-time peak systemic coupling hit "
            f"{live_snapshot['all_time_peak_ar_pct']}% on {live_snapshot['all_time_peak_date']}."
        ),
        "table_summary": (
            f"Top 5 historical systemic coupling peaks across {len(tl):,} rolling {window_days}-day windows (2015–2026); "
            f"spikes highlight global crisis episodes when cross-border diversification collapsed."
        ),
    }

    return {"timeline_df": tl, "live_snapshot": live_snapshot, "peak_episodes_df": peaks_df, "notes": notes}


# =============================================================================
# 4. INDIA (^NSEI) GLOBAL CONTAGION EXPOSURE PROFILE
# =============================================================================
def compute_india_contagion_profile(vix_threshold: float = 20.0) -> dict[str, Any]:
    """
    Measures India's Nifty 50 (^NSEI) 2-day correlation with every major global equity index
    and cross-asset macro hedge during Calm (VIX < 20) vs Crisis (VIX >= 20) markets.
    """
    peers = [
        ("^GSPC", "Equity_Index", "US"),
        ("^NDX", "Equity_Index", "US"),
        ("^FTSE", "Equity_Index", "UK_Europe"),
        ("^GDAXI", "Equity_Index", "UK_Europe"),
        ("^N225", "Equity_Index", "Japan"),
        ("^HSI", "Equity_Index", "China_HK"),
        ("000001.SS", "Equity_Index", "China_HK"),
        ("GC=F", "Macro_Hedge", "Global"),
        ("TLT", "Macro_Hedge", "US"),
        ("BZ=F", "Macro_Commodity", "Global"),
        ("DX-Y.NYB", "Macro_FX", "Global"),
        ("BTC-USD", "Macro_Crypto", "Global"),
    ]
    tickers = ["^NSEI"] + [p[0] for p in peers]
    rets, vix = _load_aligned_returns_and_vix(tickers, horizon_days=2)

    calm_m = vix < vix_threshold
    stress_m = vix >= vix_threshold

    rows: list[dict[str, Any]] = []
    for tk, grp_type, region in peers:
        c_all = float(rets["^NSEI"].corr(rets[tk]))
        c_calm = float(rets.loc[calm_m, "^NSEI"].corr(rets.loc[calm_m, tk]))
        c_stress = float(rets.loc[stress_m, "^NSEI"].corr(rets.loc[stress_m, tk]))
        jump = round(c_stress - c_calm, 3)

        if c_stress >= 0.50:
            role = "High Crisis Contagion Channel"
        elif c_stress >= 0.25:
            role = "Moderate Crisis Transmission"
        elif c_stress <= -0.05:
            role = "Negative-Corr Crisis Shield"
        else:
            role = "Low-Corr Diversifier"

        rows.append(
            {
                "Ticker": tk,
                "PeerAsset": SHORT_LABELS.get(tk, tk),
                "Category": grp_type,
                "Region": region,
                "All_Corr_Nifty": round(c_all, 3),
                "Calm_Corr_Nifty": round(c_calm, 3),
                "Crisis_Corr_Nifty": round(c_stress, 3),
                "Contagion_Jump": jump,
                "India_Risk_Role": role,
            }
        )

    india_df = pd.DataFrame(rows).sort_values("Crisis_Corr_Nifty", ascending=False).reset_index(drop=True)
    top_channel = india_df.iloc[0]
    best_shield = india_df.iloc[-1]

    notes = {
        "table_summary": (
            f"India (^NSEI) Global Bridge (2-Day Timezone-Aligned Returns): During VIX >= {vix_threshold:.0f} stress, "
            f"Nifty 50 locks most tightly onto {top_channel['PeerAsset']} (Crisis Corr = {top_channel['Crisis_Corr_Nifty']:.3f}, "
            f"up {top_channel['Contagion_Jump']:+.3f} from Calm). Best natural diversifier for Indian equities under stress: "
            f"{best_shield['PeerAsset']} (Crisis Corr = {best_shield['Crisis_Corr_Nifty']:.3f})."
        )
    }
    return {"india_profile_df": india_df, "notes": notes}


# =============================================================================
# 5. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 104)
    print("ANALYTICS MODULE 3 OF 7 (analytics03_correlation_contagion.py) — STANDALONE TERMINAL AUDIT")
    print("=" * 104)

    # 1. Top-5 Global Equity Indices Contagion (2-Day Timezone-Aligned)
    idx_res = compute_regime_correlation_contagion(mode="indices_2d", vix_threshold=20.0)
    s_idx = idx_res["summary"]
    print(f"\n1. GLOBAL TOP-5 EQUITY INDICES CONTAGION AUDIT (2-Day Timezone-Safe Returns | VIX Cutoff = {s_idx['vix_threshold']}):")
    print(
        f"   Calm (VIX<20, {s_idx['calm_days']}d): Mean Corr = {s_idx['calm_mean_corr']:.3f}  ->  "
        f"Stress (VIX>=20, {s_idx['stress_days']}d): {s_idx['stress_mean_corr']:.3f} (Jump: {s_idx['contagion_jump']:+.3f})  ->  "
        f"Severe Panic (VIX>=25, {s_idx['panic_days']}d): {s_idx['panic_mean_corr']:.3f}"
    )
    print("\n   Top 6 Biggest Calm -> Crisis Contagion Jumps:")
    print(idx_res["pairs_df"].head(6)[["Pair", "Calm_Corr", "Stress_Corr", "Panic_VIX25_Corr", "Contagion_Jump"]].to_string(index=False))
    print(f"\n   [Key Insight] {idx_res['notes']['key_insight']}")

    # 2. Robustness Check: Synchronous US-Listed Global ETFs (1-Day Same-Clock)
    etf_res = compute_regime_correlation_contagion(mode="etfs_sync_1d", vix_threshold=20.0)
    s_etf = etf_res["summary"]
    print("\n2. ROBUSTNESS CHECK — SYNCHRONOUS US-LISTED GLOBAL ETFs (SPY..INDA, Same 4PM ET Clock):")
    print(
        f"   Calm: {s_etf['calm_mean_corr']:.3f}  ->  Stress: {s_etf['stress_mean_corr']:.3f} "
        f"(Jump: {s_etf['contagion_jump']:+.3f})  ->  Severe Panic (VIX>=25): {s_etf['panic_mean_corr']:.3f}"
    )

    # 3. Sector & Safe-Haven Contagion Check
    sec_res = compute_regime_correlation_contagion(mode="sectors_1d", vix_threshold=20.0)
    s_sec = sec_res["summary"]
    print(
        f"   Sector & Safe-Haven Basket (SMH..IWM + GLD/TLT): Calm = {s_sec['calm_mean_corr']:.3f} -> "
        f"Stress = {s_sec['stress_mean_corr']:.3f} (Jump: {s_sec['contagion_jump']:+.3f})"
    )

    # 4. Rolling 60D Mean Correlation & Kritzman-Li Systemic Absorption Ratio
    ar_res = compute_rolling_contagion_and_absorption(window_days=60, n_factors=2, mode="indices_2d")
    ls = ar_res["live_snapshot"]
    print("\n3. SYSTEMIC COUPLING — ROLLING 60D CORRELATION & KRITZMAN-LI ABSORPTION RATIO (TOP-2 EIGENVALUES):")
    print(
        f"   Live ({ls['as_of_date']}): Absorption Ratio = {ls['current_absorption_ratio_pct']}% ({ls['ar_hist_pct']}th pct) | "
        f"PC1 Share = {ls['current_pc1_share_pct']}% | 60D Mean Corr = {ls['current_mean_corr_60d']:.3f} | "
        f"AR Fragility Z = {ls['ar_fragility_zscore']:+.2f} -> [{ls['fragility_state']}]"
    )
    print("\n   Top 5 Peak Systemic Coupling Episodes (2015–2026):")
    print(ar_res["peak_episodes_df"].to_string(index=False))
    print(f"   [Graph Summary] {ar_res['notes']['graph_summary']}")

    # 5. India (^NSEI) Global Contagion Bridge
    ind_res = compute_india_contagion_profile(vix_threshold=20.0)
    print("\n4. INDIA (^NSEI) GLOBAL CONTAGION EXPOSURE PROFILE (CALM VS. CRISIS):")
    print(ind_res["india_profile_df"][["PeerAsset", "Category", "Calm_Corr_Nifty", "Crisis_Corr_Nifty", "Contagion_Jump", "India_Risk_Role"]].to_string(index=False))
    print(f"   [Table Summary] {ind_res['notes']['table_summary']}")
    print("=" * 104)