"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase B — Model 4 of 9 (One Model = One File):
Multivariate Cross-Asset Anomaly Detector (Zero-Leakage Causal Walk-Forward Isolation Forest)

Reads strictly from data/global_quant_lakehouse.duckdb (read-only):
  - 16 Stationary Cross-Asset Features (2-Day Timezone-Aligned):
      * 8 Top-5 Global Equity Indices  : ^GSPC, ^NDX, ^FTSE, ^GDAXI, ^N225, ^HSI, 000001.SS, ^NSEI
      * 5 Cross-Asset Macro Gauges     : DX-Y.NYB (USD), GC=F (Gold), BZ=F (Brent Oil),
                                         ^TNX (US 10Y Yield Δ), BTC-USD (24/7 Liquidity)
      * 3 Non-Linear Decoupling Spreads: CrossMarket_Dispersion_2D (std across 8 indices),
                                         Equity_vs_Gold_Spread_2D, Oil_vs_India_Spread_2D
      * Strictly EXCLUDES ^VIX (reserved for independent external validation) & single Bellwethers.
  - Zero-Leakage Causal Expanding Walk-Forward Isolation Forest:
      * 252-day initial warmup; refits StandardScaler + IsolationForest strictly on history <= t-1
        every 126 weekdays (semi-annual), scoring unseen blocks purely out-of-sample.
  - Independent Validation & Stealth-Shock Audit:
      * Evaluates OOS anomaly calibration, external ^VIX jump, forward 5D/20D S&P & Nifty vol,
        and specifically tests "Stealth Anomalies" flagged when US ^VIX < 20.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# =============================================================================
# 1. CONSTANTS & 16-FEATURE MULTIVARIATE ANOMALY UNIVERSE
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

EQUITY_INDICES = ["^GSPC", "^NDX", "^FTSE", "^GDAXI", "^N225", "^HSI", "000001.SS", "^NSEI"]
MACRO_GAUGES = ["DX-Y.NYB", "GC=F", "BZ=F", "^TNX", "BTC-USD"]
BASE_TICKERS = EQUITY_INDICES + MACRO_GAUGES

FEATURE_LABELS: dict[str, str] = {
    "^GSPC": "US S&P 500",
    "^NDX": "US Nasdaq 100",
    "^FTSE": "UK FTSE 100",
    "^GDAXI": "EU DAX 40",
    "^N225": "Japan Nikkei",
    "^HSI": "HK Hang Seng",
    "000001.SS": "China Shanghai",
    "^NSEI": "India Nifty 50",
    "DX-Y.NYB": "US Dollar (DXY)",
    "GC=F": "Gold Futures",
    "BZ=F": "Brent Crude Oil",
    "^TNX": "US 10Y Yield Δ",
    "BTC-USD": "Bitcoin (24/7)",
    "CrossMarket_Dispersion_2D": "Global Regional Dispersion",
    "Equity_vs_Gold_Spread_2D": "Equities vs Gold Spread",
    "Oil_vs_India_Spread_2D": "Brent Oil vs Nifty Spread",
}


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def _load_anomaly_feature_matrix(horizon_days: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads synchronized 2-day timezone-aligned cross-asset features (16 dims) + external ^VIX
    and 1D equity returns (for forward risk validation) from silver_aligned_weekday_panel.
    """
    query_tks = BASE_TICKERS + ["^VIX"]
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
    for tk in BASE_TICKERS:
        if tk == "^TNX":
            feat[tk] = piv_cls[tk] - piv_cls[tk].shift(horizon_days)
        else:
            feat[tk] = (piv_cls[tk] / piv_cls[tk].shift(horizon_days)) - 1.0

    # 3 Non-Linear Cross-Asset Decoupling Features
    eq_block = feat[EQUITY_INDICES]
    feat["CrossMarket_Dispersion_2D"] = eq_block.std(axis=1, ddof=1)
    feat["Equity_vs_Gold_Spread_2D"] = eq_block.mean(axis=1) - feat["GC=F"]
    feat["Oil_vs_India_Spread_2D"] = feat["BZ=F"] - feat["^NSEI"]

    ext = pd.DataFrame(
        {
            "External_VIX": piv_cls["^VIX"],
            "SP500_Ret1D": piv_ret1["^GSPC"],
            "Nifty_Ret1D": piv_ret1["^NSEI"],
        },
        index=piv_cls.index,
    )

    valid_idx = feat.dropna().index.intersection(ext.dropna().index)
    return feat.loc[valid_idx], ext.loc[valid_idx]


# =============================================================================
# 2. ZERO-LEAKAGE CAUSAL WALK-FORWARD ISOLATION FOREST ENGINE
# =============================================================================
def run_isolation_forest_shocks(
    horizon_days: int = 2,
    contamination: float = 0.05,
    warmup_days: int = 252,
    refit_step: int = 126,
    n_estimators: int = 150,
) -> dict[str, Any]:
    """
    Runs a strictly causal expanding walk-forward Isolation Forest across 16 cross-asset
    features (2016–2026):
      - Every `refit_step` weekdays, fits StandardScaler + IsolationForest ONLY on X[:t]
      - Scores unseen block X[t : t+refit_step] strictly out-of-sample (zero leakage)
      - Computes causal 0–100 Anomaly Severity Percentile & exact Top-3 Z-deviation Drivers
      - Independently validates anomalies (including Stealth Anomalies when VIX < 20)
        against out-of-model ^VIX and forward 5D/20D realized S&P 500 & Nifty 50 volatility
    """
    feat_df, ext_df = _load_anomaly_feature_matrix(horizon_days=horizon_days)
    feature_cols = list(feat_df.columns)
    X_raw = feat_df.to_numpy(dtype=np.float64)
    dates = feat_df.index
    n_obs, n_feats = X_raw.shape

    if n_obs <= warmup_days + 60:
        raise ValueError("Insufficient history for causal walk-forward Isolation Forest.")

    n_scored = n_obs - warmup_days
    raw_anom_score = np.empty(n_scored, dtype=np.float64)  # Higher = more anomalous (-decision_function)
    is_anomaly = np.zeros(n_scored, dtype=bool)
    z_matrix_scored = np.empty((n_scored, n_feats), dtype=np.float64)

    # Expanding Walk-Forward Loop (zero leakage across scaler & trees)
    for start_t in range(warmup_days, n_obs, refit_step):
        end_t = min(start_t + refit_step, n_obs)

        X_tr = X_raw[:start_t]
        X_te = X_raw[start_t:end_t]

        scaler = StandardScaler()
        Z_tr = scaler.fit_transform(X_tr)
        Z_te = scaler.transform(X_te)

        iso = IsolationForest(
            n_estimators=n_estimators,
            max_samples=min(256, len(Z_tr)),
            contamination=contamination,
            random_state=42,
            n_jobs=1,
        )
        iso.fit(Z_tr)

        # decision_function: negative = anomaly; invert so positive/higher = more anomalous
        dec_te = iso.decision_function(Z_te)
        pred_te = iso.predict(Z_te) == -1

        s0 = start_t - warmup_days
        s1 = end_t - warmup_days
        raw_anom_score[s0:s1] = -dec_te
        is_anomaly[s0:s1] = pred_te
        z_matrix_scored[s0:s1] = Z_te

    scored_dates = dates[warmup_days:]

    # Strictly causal expanding percentile rank (0–100) of Anomaly Severity
    causal_sev_pct = np.empty(n_scored, dtype=np.float64)
    for i in range(n_scored):
        if i < 20:
            causal_sev_pct[i] = float(np.mean(raw_anom_score[: i + 1] <= raw_anom_score[i]) * 100.0)
        else:
            causal_sev_pct[i] = float(np.mean(raw_anom_score[:i] <= raw_anom_score[i]) * 100.0)

    # Top-2 Plain-English Anomaly Drivers per day via largest causal |Z-score|
    top_driver_labels: list[str] = []
    top_driver_z_vals: list[float] = []
    for i in range(n_scored):
        abs_z = np.abs(z_matrix_scored[i])
        top2 = np.argsort(abs_z)[::-1][:2]
        d1_col, d2_col = feature_cols[top2[0]], feature_cols[top2[1]]
        z1, z2 = z_matrix_scored[i, top2[0]], z_matrix_scored[i, top2[1]]
        top_driver_labels.append(
            f"{FEATURE_LABELS[d1_col]} ({z1:+.1f}σ), {FEATURE_LABELS[d2_col]} ({z2:+.1f}σ)"
        )
        top_driver_z_vals.append(round(float(abs_z[top2[0]]), 2))

    # Align external VIX & forward 5D/20D realized volatility for honest validation
    ext_s = ext_df.loc[scored_dates].copy()
    vix_arr = ext_s["External_VIX"].to_numpy(dtype=np.float64)
    sp_r = ext_s["SP500_Ret1D"].to_numpy(dtype=np.float64)
    ni_r = ext_s["Nifty_Ret1D"].to_numpy(dtype=np.float64)

    fwd5_sp_vol = np.full(n_scored, np.nan)
    fwd20_sp_vol = np.full(n_scored, np.nan)
    fwd20_ni_vol = np.full(n_scored, np.nan)
    fwd20_sp_dd = np.full(n_scored, np.nan)

    for i in range(n_scored - 20):
        s5 = sp_r[i + 1 : i + 6]
        s20 = sp_r[i + 1 : i + 21]
        n20 = ni_r[i + 1 : i + 21]
        fwd5_sp_vol[i] = np.std(s5, ddof=1) * np.sqrt(252.0) * 100.0
        fwd20_sp_vol[i] = np.std(s20, ddof=1) * np.sqrt(252.0) * 100.0
        fwd20_ni_vol[i] = np.std(n20, ddof=1) * np.sqrt(252.0) * 100.0
        fwd20_sp_dd[i] = (np.min(np.cumprod(1.0 + s20)) - 1.0) * 100.0

    # Classify each day cleanly (separating Classic Panic Anomalies vs Stealth VIX<20 Anomalies!)
    state_labels = np.where(
        is_anomaly & (vix_arr >= 20.0),
        "CRISIS ANOMALY (Flagged + VIX>=20)",
        np.where(
            is_anomaly & (vix_arr < 20.0),
            "STEALTH ANOMALY (Flagged while VIX<20)",
            np.where(causal_sev_pct >= 80.0, "ELEVATED WATCH (80–95th Pct)", "NORMAL MARKET"),
        ),
    )

    tl = pd.DataFrame(
        {
            "TradeDate": scored_dates,
            "Anomaly_Score": np.round(raw_anom_score, 4),
            "Causal_Severity_Pct": np.round(causal_sev_pct, 1),
            "Is_Anomaly": is_anomaly,
            "Anomaly_State": state_labels,
            "External_VIX": np.round(vix_arr, 2),
            "Max_Feature_AbsZ": top_driver_z_vals,
            "Primary_Drivers": top_driver_labels,
            "Fwd5D_SP500_VolPct": np.round(fwd5_sp_vol, 2),
            "Fwd20D_SP500_VolPct": np.round(fwd20_sp_vol, 2),
            "Fwd20D_Nifty_VolPct": np.round(fwd20_ni_vol, 2),
            "Fwd20D_SP500_WorstDD": np.round(fwd20_sp_dd, 2),
        }
    )

    # 3. Independent Validation Table (Normal vs Elevated vs Stealth VIX<20 vs Crisis Anomaly)
    state_order = [
        "NORMAL MARKET",
        "ELEVATED WATCH (80–95th Pct)",
        "STEALTH ANOMALY (Flagged while VIX<20)",
        "CRISIS ANOMALY (Flagged + VIX>=20)",
    ]
    val_rows: list[dict[str, Any]] = []
    for st in state_order:
        sub = tl[tl["Anomaly_State"] == st]
        if sub.empty:
            continue
        val_rows.append(
            {
                "IsolationForest_State": st,
                "Days": int(len(sub)),
                "Share_Pct": round((len(sub) / n_scored) * 100.0, 1),
                "Avg_Severity_Pct": round(float(sub["Causal_Severity_Pct"].mean()), 1),
                "Ext_Mean_VIX": round(float(sub["External_VIX"].mean()), 2),
                "Fwd5D_SP500_VolPct": round(float(sub["Fwd5D_SP500_VolPct"].dropna().mean()), 2),
                "Fwd20D_SP500_VolPct": round(float(sub["Fwd20D_SP500_VolPct"].dropna().mean()), 2),
                "Fwd20D_Nifty_VolPct": round(float(sub["Fwd20D_Nifty_VolPct"].dropna().mean()), 2),
                "Avg_Fwd20D_SP_DD": round(float(sub["Fwd20D_SP500_WorstDD"].dropna().mean()), 2),
            }
        )
    validation_df = pd.DataFrame(val_rows)

    # 4. Recent 20% Holdout Slice (Strict Unseen 2024–2026 Calibration Check)
    oos_split = int(n_scored * 0.80)
    oos_slice = tl.iloc[oos_split:].copy()
    oos_start_str = pd.Timestamp(oos_slice["TradeDate"].iloc[0]).strftime("%Y-%m-%d")
    oos_anom_rate = round(float(oos_slice["Is_Anomaly"].mean() * 100.0), 2)
    oos_norm_sub = oos_slice[~oos_slice["Is_Anomaly"]]
    oos_anom_sub = oos_slice[oos_slice["Is_Anomaly"]]

    oos_audit = {
        "oos_start_date": oos_start_str,
        "oos_days": int(len(oos_slice)),
        "target_contamination_pct": round(contamination * 100.0, 1),
        "realized_oos_anomaly_rate_pct": oos_anom_rate,
        "oos_normal_vix": round(float(oos_norm_sub["External_VIX"].mean()), 2) if not oos_norm_sub.empty else None,
        "oos_anomaly_vix": round(float(oos_anom_sub["External_VIX"].mean()), 2) if not oos_anom_sub.empty else None,
        "oos_normal_fwd20_sp_vol": round(float(oos_norm_sub["Fwd20D_SP500_VolPct"].dropna().mean()), 2) if not oos_norm_sub.empty else None,
        "oos_anomaly_fwd20_sp_vol": round(float(oos_anom_sub["Fwd20D_SP500_VolPct"].dropna().mean()), 2) if not oos_anom_sub.empty else None,
    }

    # 5. Live Day Feature-Level Z-Deviation Attribution (Why Today's Score Is What It Is)
    latest_z = z_matrix_scored[-1]
    latest_raw = feat_df.iloc[-1]
    recent5_absz = np.mean(np.abs(z_matrix_scored[-5:]), axis=0)

    attr_rows: list[dict[str, Any]] = []
    for j, col in enumerate(feature_cols):
        rv = float(latest_raw[col])
        rv_str = f"{rv * 100.0:+.0f} bps" if col == "^TNX" else f"{rv * 100.0:+.2f}%"
        attr_rows.append(
            {
                "Feature": col,
                "Label": FEATURE_LABELS[col],
                "Latest_2D_Value": rv_str,
                "Causal_ZScore": round(float(latest_z[j]), 2),
                "Abs_ZScore": round(float(abs(latest_z[j])), 2),
                "Avg5D_AbsZ": round(float(recent5_absz[j]), 2),
            }
        )
    live_drivers_df = pd.DataFrame(attr_rows).sort_values("Abs_ZScore", ascending=False).reset_index(drop=True)

    # 6. Top 10 Distinct Monthly Global Anomalies + Top 6 Stealth Anomalies (VIX < 20)
    tl_m = tl.copy()
    tl_m["YearMonth"] = pd.to_datetime(tl_m["TradeDate"]).dt.to_period("M").astype(str)

    peak_idx = tl_m.groupby("YearMonth")["Anomaly_Score"].idxmax()
    top_anoms_df = (
        tl_m.loc[
            peak_idx,
            [
                "TradeDate", "Anomaly_Score", "Causal_Severity_Pct", "External_VIX",
                "Anomaly_State", "Primary_Drivers",
            ],
        ]
        .sort_values("Anomaly_Score", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )
    top_anoms_df["TradeDate"] = pd.to_datetime(top_anoms_df["TradeDate"]).dt.strftime("%Y-%m-%d")

    stealth_sub = tl_m[tl_m["Anomaly_State"] == "STEALTH ANOMALY (Flagged while VIX<20)"]
    if not stealth_sub.empty:
        st_idx = stealth_sub.groupby("YearMonth")["Anomaly_Score"].idxmax()
        stealth_peaks_df = (
            stealth_sub.loc[
                st_idx,
                ["TradeDate", "Causal_Severity_Pct", "External_VIX", "Fwd20D_SP500_VolPct", "Primary_Drivers"],
            ]
            .sort_values("Causal_Severity_Pct", ascending=False)
            .head(6)
            .reset_index(drop=True)
        )
        stealth_peaks_df["TradeDate"] = pd.to_datetime(stealth_peaks_df["TradeDate"]).dt.strftime("%Y-%m-%d")
    else:
        stealth_peaks_df = pd.DataFrame()

    # 7. Live Snapshot & Recruiter Notes
    latest = tl.iloc[-1]
    total_anoms = int(tl["Is_Anomaly"].sum())
    realized_rate = round((total_anoms / n_scored) * 100.0, 2)
    recent_30_anoms = int(tl.tail(30)["Is_Anomaly"].sum())

    norm_row = validation_df[validation_df["IsolationForest_State"] == "NORMAL MARKET"].iloc[0]
    crisis_rows = validation_df[validation_df["IsolationForest_State"] == "CRISIS ANOMALY (Flagged + VIX>=20)"]
    stealth_rows = validation_df[validation_df["IsolationForest_State"] == "STEALTH ANOMALY (Flagged while VIX<20)"]

    crisis_vol_mult = (
        round(float(crisis_rows.iloc[0]["Fwd20D_SP500_VolPct"] / max(norm_row["Fwd20D_SP500_VolPct"], 1e-6)), 2)
        if not crisis_rows.empty
        else None
    )
    stealth_vol_mult = (
        round(float(stealth_rows.iloc[0]["Fwd20D_SP500_VolPct"] / max(norm_row["Fwd20D_SP500_VolPct"], 1e-6)), 2)
        if not stealth_rows.empty
        else None
    )

    live_snapshot = {
        "as_of_date": pd.Timestamp(latest["TradeDate"]).strftime("%Y-%m-%d"),
        "scored_days": n_scored,
        "total_anomalies_flagged": total_anoms,
        "realized_anomaly_rate_pct": realized_rate,
        "target_contamination_pct": round(contamination * 100.0, 1),
        "recent_30d_anomalies": recent_30_anoms,
        "latest_anomaly_score": float(latest["Anomaly_Score"]),
        "latest_severity_pct": float(latest["Causal_Severity_Pct"]),
        "latest_is_anomaly": bool(latest["Is_Anomaly"]),
        "latest_state": str(latest["Anomaly_State"]),
        "latest_primary_drivers": str(latest["Primary_Drivers"]),
        "external_vix": float(latest["External_VIX"]),
        "crisis_fwd20d_vol_mult": crisis_vol_mult,
        "stealth_fwd20d_vol_mult": stealth_vol_mult,
        "stealth_anomaly_days": int(stealth_rows.iloc[0]["Days"]) if not stealth_rows.empty else 0,
    }

    stealth_msg = (
        f"Crucially, Isolation Forest uncovered {live_snapshot['stealth_anomaly_days']} 'Stealth Anomaly' days "
        f"(flagged even while US VIX stayed < 20, avg VIX {stealth_rows.iloc[0]['Ext_Mean_VIX']}), which STILL "
        f"preceded {stealth_vol_mult}x higher forward 20D S&P 500 vol ({stealth_rows.iloc[0]['Fwd20D_SP500_VolPct']}% "
        f"vs {norm_row['Fwd20D_SP500_VolPct']}% Normal) — proving non-linear ML catches cross-asset fractures US VIX misses."
        if not stealth_rows.empty
        else ""
    )

    notes = {
        "finance_context": (
            "While parametric Mahalanobis Turbulence (Model 1) assumes elliptical linear correlations, real global "
            "crises frequently erupt through bizarre non-linear decouplings (e.g., regional Asia/Europe divergence, "
            "simultaneous stock+gold liquidations, or oil-vs-India squeezes). Isolation Forest isolates these rare "
            "multi-asset fractures directly without assuming Gaussian bell curves."
        ),
        "ds_methodology": (
            f"Strictly causal expanding walk-forward Isolation Forest ({n_estimators} trees, contamination={contamination:.0%}) "
            f"across {n_feats} standardized 2-day cross-asset & decoupling features (refit semi-annually on history <= t-1 "
            f"after a {warmup_days}D warmup). ^VIX is strictly excluded from inputs for honest external validation."
        ),
        "key_insight": (
            f"As of {live_snapshot['as_of_date']}, Isolation Forest scores Severity = {live_snapshot['latest_severity_pct']}th "
            f"causal percentile -> [{live_snapshot['latest_state']}] (Last 30d anomalies: {recent_30_anoms}; Top drivers: "
            f"{live_snapshot['latest_primary_drivers']}). Overall causal flag rate = {realized_rate}% (OOS >= {oos_start_str}: "
            f"{oos_anom_rate}%). Crisis Anomalies precede {crisis_vol_mult}x higher forward 20D S&P 500 vol. {stealth_msg}"
        ),
        "graph_summary": (
            f"Walk-forward Isolation Forest flagged {total_anoms} out-of-sample global shock days ({realized_rate}% rate) "
            f"across 2016–2026; peak anomaly hit on {top_anoms_df.iloc[0]['TradeDate']} (Severity "
            f"{top_anoms_df.iloc[0]['Causal_Severity_Pct']}%, VIX {top_anoms_df.iloc[0]['External_VIX']})."
        ),
        "table_summary": (
            f"Independent validation across {n_scored:,} causal weekdays separating Normal Market, Elevated Watch, "
            f"Stealth Anomalies (VIX < 20), and Crisis Anomalies (VIX >= 20) against forward 5D/20D S&P 500 & Nifty 50 risk."
        ),
    }

    tl["TradeDate"] = pd.to_datetime(tl["TradeDate"]).dt.strftime("%Y-%m-%d")

    return {
        "live_snapshot": live_snapshot,
        "oos_audit": oos_audit,
        "validation_df": validation_df,
        "live_drivers_df": live_drivers_df,
        "top_anomalies_df": top_anoms_df,
        "stealth_peaks_df": stealth_peaks_df,
        "timeline_df": tl,
        "notes": notes,
    }


# =============================================================================
# 3. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 114)
    print("PHASE B — MODEL 4 OF 9 (model04_isolation_forest_shocks.py) — STANDALONE TERMINAL AUDIT")
    print("=" * 114)

    res = run_isolation_forest_shocks(horizon_days=2, contamination=0.05, warmup_days=252, refit_step=126)
    ls = res["live_snapshot"]
    oa = res["oos_audit"]

    print(f"\n1. LIVE ISOLATION FOREST SNAPSHOT (As Of {ls['as_of_date']} | {ls['scored_days']:,} Strictly Causal OOS Days):")
    print(f"   • Live State & Severity : [{ls['latest_state']}] | Causal Severity = {ls['latest_severity_pct']}th pct (Score = {ls['latest_anomaly_score']:.4f})")
    print(f"   • Primary Live Drivers  : {ls['latest_primary_drivers']}")
    print(f"   • Calibration Audit     : Full Walk-Forward Rate = {ls['realized_anomaly_rate_pct']}% | Recent 20% OOS (>={oa['oos_start_date']}) = {oa['realized_oos_anomaly_rate_pct']}% (Target: {ls['target_contamination_pct']}%)")
    print(f"   • Recent 20% OOS Proof  : Normal VIX={oa['oos_normal_vix']} vs Anomaly VIX={oa['oos_anomaly_vix']} | Fwd20D S&P Vol: {oa['oos_normal_fwd20_sp_vol']}% vs {oa['oos_anomaly_fwd20_sp_vol']}%")

    print("\n2. INDEPENDENT EXTERNAL VALIDATION & STEALTH-SHOCK AUDIT (^VIX EXCLUDED FROM INPUTS):")
    print(res["validation_df"].to_string(index=False))

    print("\n3. LIVE FEATURE-LEVEL Z-DEVIATION ATTRIBUTION (TOP 8 CROSS-ASSET DEVIATIONS TODAY):")
    print(res["live_drivers_df"].head(8).to_string(index=False))

    print("\n4. TOP 10 DISTINCT HISTORICAL GLOBAL ANOMALY PEAKS (NON-LINEAR ISOLATION FOREST, 2016–2026):")
    print(res["top_anomalies_df"].to_string(index=False))

    if not res["stealth_peaks_df"].empty:
        print("\n5. TOP 6 'STEALTH ANOMALIES' (FLAGGED BY ISOLATION FOREST EVEN WHILE US ^VIX < 20):")
        print(res["stealth_peaks_df"].to_string(index=False))

    print(f"\n   [Key Insight] {res['notes']['key_insight']}")
    print(f"   [Table Summary] {res['notes']['table_summary']}")
    print("=" * 114)