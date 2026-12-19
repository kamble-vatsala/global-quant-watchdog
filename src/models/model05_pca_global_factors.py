"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase B — Model 5 of 9 (One Model = One File):
PCA Global Risk Factors & Zero-Leakage K-Means Global Market State Clustering

Reads strictly from data/global_quant_lakehouse.duckdb (read-only):
  Part A — Cross-Asset PCA Global Risk Factors (13 Core Assets, 2-Day Timezone-Aligned):
    - Fits StandardScaler + PCA on chronological 80% Train -> evaluates Variance Stability on 20% Unseen OOS
    - Sign-anchors PC1 (^GSPC > 0) for consistent Risk-On orientation across environments
    - Computes Scree Explained Variance, Factor Loadings (PC1–PC4), auto-named macro interpretations,
      and each country/asset's Global Factor Communality (%) vs. Local Idiosyncratic Share (%)
  Part B — K-Means Global Macro State Clustering & Historical Analog Finder:
    - Engineers 9 strictly causal 20-day rolling macro-weather features (strictly EXCLUDING ^VIX)
    - Fits StandardScaler -> PCA(4D) -> KMeans strictly on 80% Train; benchmarks K in {3, 4, 5}
      on Train & Unseen OOS Silhouette Scores
    - Auto-labels each Macro Archetype deterministically, validates externally against out-of-model ^VIX
      & forward 20D S&P 500 / Nifty 50 risk, and surfaces today's live state + 5 closest historical analogs
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# =============================================================================
# 1. CONSTANTS & 13-ASSET CORE GLOBAL UNIVERSE (^VIX EXCLUDED FOR VALIDATION)
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

EQUITY_INDICES = ["^GSPC", "^NDX", "^FTSE", "^GDAXI", "^N225", "^HSI", "000001.SS", "^NSEI"]
WEST_INDICES = ["^GSPC", "^NDX", "^FTSE", "^GDAXI"]
ASIA_INDICES = ["^N225", "^HSI", "000001.SS", "^NSEI"]
MACRO_GAUGES = ["DX-Y.NYB", "GC=F", "BZ=F", "^TNX", "BTC-USD"]
CORE_TICKERS = EQUITY_INDICES + MACRO_GAUGES

ASSET_LABELS: dict[str, str] = {
    "^GSPC": "US S&P 500",
    "^NDX": "US Nasdaq 100",
    "^FTSE": "UK FTSE 100",
    "^GDAXI": "EU DAX 40",
    "^N225": "Japan Nikkei 225",
    "^HSI": "HK Hang Seng",
    "000001.SS": "China Shanghai",
    "^NSEI": "India Nifty 50",
    "DX-Y.NYB": "US Dollar (DXY)",
    "GC=F": "Gold Futures",
    "BZ=F": "Brent Crude Oil",
    "^TNX": "US 10Y Yield Δ",
    "BTC-USD": "Bitcoin (24/7)",
}


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def _load_core_panels() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Loads synchronized Close_FFill, DailyReturn_Aligned (13 core assets) + External ^VIX."""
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

    valid = piv_cls[query_tks].dropna().index
    return piv_cls.loc[valid, CORE_TICKERS], piv_ret1.loc[valid, CORE_TICKERS], piv_cls.loc[valid, "^VIX"]


def _interpret_pc(pc_idx: int, loadings_s: pd.Series) -> str:
    """Generates a plain-English macro label from a Principal Component's strongest +/- loadings."""
    top_pos = loadings_s.sort_values(ascending=False).head(2)
    top_neg = loadings_s.sort_values(ascending=True).head(2)
    if pc_idx == 0:
        return "Global Equity Risk-On / Risk-Off Tide"
    pos_txt = " & ".join(ASSET_LABELS[k].split()[0] for k in top_pos.index if top_pos[k] >= 0.25)
    neg_txt = " & ".join(ASSET_LABELS[k].split()[0] for k in top_neg.index if top_neg[k] <= -0.25)
    if pos_txt and neg_txt:
        return f"{pos_txt} vs. {neg_txt} Rotation"
    if pos_txt:
        return f"{pos_txt} Macro Factor"
    return f"Cross-Asset Residual Factor {pc_idx + 1}"


# =============================================================================
# 2. PART A — CROSS-ASSET PCA GLOBAL RISK FACTORS (80/20 OOS VERIFIED)
# =============================================================================
def run_global_pca_factors(
    horizon_days: int = 2,
    train_ratio: float = 0.80,
) -> dict[str, Any]:
    """
    Decomposes the 13 core cross-asset 2-day timezone-aligned moves into orthogonal
    Global Risk Factors via PCA, checking 80/20 Train vs. Unseen OOS variance stability
    and measuring Global Factor Communality (%) vs. Local Idiosyncratic Share (%) per market.
    """
    piv_cls, _, _ = _load_core_panels()

    feat = pd.DataFrame(index=piv_cls.index)
    for tk in CORE_TICKERS:
        if tk == "^TNX":
            feat[tk] = piv_cls[tk] - piv_cls[tk].shift(horizon_days)
        else:
            feat[tk] = (piv_cls[tk] / piv_cls[tk].shift(horizon_days)) - 1.0
    feat = feat.dropna()

    X = feat[CORE_TICKERS].to_numpy(dtype=np.float64)
    n_obs, n_assets = X.shape
    split_idx = int(n_obs * train_ratio)
    oos_start = feat.index[split_idx].strftime("%Y-%m-%d")

    # Fit strictly on chronological 80% Train split; project unseen 20% OOS split
    scaler = StandardScaler()
    Z_tr = scaler.fit_transform(X[:split_idx])
    Z_oos = scaler.transform(X[split_idx:])

    pca = PCA(n_components=n_assets, random_state=42)
    pca.fit(Z_tr)

    # Deterministic sign anchoring: force ^GSPC loading on PC1 > 0, and largest abs loading > 0 on PC2..k
    comps = pca.components_.copy()
    gspc_idx = CORE_TICKERS.index("^GSPC")
    if comps[0, gspc_idx] < 0:
        comps[0] *= -1.0
    for k in range(1, n_assets):
        max_j = int(np.argmax(np.abs(comps[k])))
        if comps[k, max_j] < 0:
            comps[k] *= -1.0

    # Variance explained on Train vs. Unseen OOS projections
    scores_tr = Z_tr @ comps.T
    scores_oos = Z_oos @ comps.T
    var_tr = np.var(scores_tr, axis=0, ddof=1)
    var_oos = np.var(scores_oos, axis=0, ddof=1)
    evr_tr = (var_tr / np.sum(var_tr)) * 100.0
    evr_oos = (var_oos / np.sum(var_oos)) * 100.0

    loadings_df = pd.DataFrame(
        comps[:4].T,
        index=CORE_TICKERS,
        columns=["PC1_Loading", "PC2_Loading", "PC3_Loading", "PC4_Loading"],
    )

    scree_rows: list[dict[str, Any]] = []
    cum_tr = 0.0
    cum_oos = 0.0
    for k in range(min(6, n_assets)):
        cum_tr += float(evr_tr[k])
        cum_oos += float(evr_oos[k])
        interp = _interpret_pc(k, loadings_df.iloc[:, k]) if k < 4 else f"Higher-Order Residual PC{k + 1}"
        scree_rows.append(
            {
                "Component": f"PC{k + 1}",
                "Train_Var_Pct": round(float(evr_tr[k]), 2),
                "Train_CumVar_Pct": round(cum_tr, 2),
                "OOS_Var_Pct": round(float(evr_oos[k]), 2),
                "OOS_CumVar_Pct": round(cum_oos, 2),
                "Eigenvalue_Train": round(float(var_tr[k]), 2),
                "Macro_Interpretation": interp,
            }
        )
    scree_df = pd.DataFrame(scree_rows)

    # Asset-level Loadings & 3-Factor Global Communality (%) vs. Local Idiosyncratic Risk (%)
    # Correlation-scaled loadings = eigenvector * sqrt(eigenvalue) -> sum of squares across top 3 PCs = R^2 explained!
    corr_loadings_3 = comps[:3].T * np.sqrt(var_tr[:3])
    communality_3 = np.clip(np.sum(corr_loadings_3 ** 2, axis=1), 0.0, 1.0) * 100.0
    pc1_r2 = np.clip((corr_loadings_3[:, 0] ** 2), 0.0, 1.0) * 100.0

    asset_factor_rows: list[dict[str, Any]] = []
    for j, tk in enumerate(CORE_TICKERS):
        comm = float(communality_3[j])
        asset_factor_rows.append(
            {
                "Ticker": tk,
                "Asset": ASSET_LABELS[tk],
                "PC1_GlobalTide": round(float(comps[0, j]), 3),
                "PC2_CrossCurrent": round(float(comps[1, j]), 3),
                "PC3_MacroAxis": round(float(comps[2, j]), 3),
                "PC4_Axis": round(float(comps[3, j]), 3),
                "PC1_Share_Pct": round(float(pc1_r2[j]), 1),
                "Top3_Global_Share_Pct": round(comm, 1),
                "Local_Idiosyncratic_Pct": round(100.0 - comm, 1),
            }
        )
    asset_factors_df = (
        pd.DataFrame(asset_factor_rows)
        .sort_values("Top3_Global_Share_Pct", ascending=False)
        .reset_index(drop=True)
    )

    top_global_asset = asset_factors_df.iloc[0]
    most_local_eq = asset_factors_df[asset_factors_df["Ticker"].isin(EQUITY_INDICES)].sort_values("Local_Idiosyncratic_Pct", ascending=False).iloc[0]
    india_row = asset_factors_df[asset_factors_df["Ticker"] == "^NSEI"].iloc[0]

    pca_summary = {
        "oos_start_date": oos_start,
        "train_days": split_idx,
        "oos_days": n_obs - split_idx,
        "pc1_train_var_pct": float(scree_df.iloc[0]["Train_Var_Pct"]),
        "pc1_oos_var_pct": float(scree_df.iloc[0]["OOS_Var_Pct"]),
        "top3_train_cum_pct": float(scree_df.iloc[2]["Train_CumVar_Pct"]),
        "top3_oos_cum_pct": float(scree_df.iloc[2]["OOS_CumVar_Pct"]),
        "top4_train_cum_pct": float(scree_df.iloc[3]["Train_CumVar_Pct"]),
        "most_global_asset": f"{top_global_asset['Asset']} ({top_global_asset['Top3_Global_Share_Pct']}%)",
        "most_local_equity": f"{most_local_eq['Asset']} ({most_local_eq['Local_Idiosyncratic_Pct']}% local)",
        "india_global_share_pct": float(india_row["Top3_Global_Share_Pct"]),
        "india_local_share_pct": float(india_row["Local_Idiosyncratic_Pct"]),
    }

    return {
        "pca_summary": pca_summary,
        "scree_df": scree_df,
        "asset_factors_df": asset_factors_df,
    }


# =============================================================================
# 3. PART B — ZERO-LEAKAGE K-MEANS GLOBAL MACRO STATE CLUSTERING & ANALOGS
# =============================================================================
def _assign_unique_state_names(profiles_df: pd.DataFrame) -> dict[int, str]:
    """
    Deterministically assigns unique, domain-accurate Macro State Archetype names
    to each discovered K-Means cluster based on realized Global Vol, Global Equity Return,
    US10Y/Oil Inflation Pressure, and Regional Dispersion.
    """
    k = len(profiles_df)
    used_ids: set[int] = set()
    name_map: dict[int, str] = {}

    # 1. Highest Volatility Cluster -> Systemic Global Turmoil / Panic
    panic_id = int(profiles_df.sort_values(["Avg_GlobalVol20D_Pct", "Avg_GlobalRet20D_Pct"], ascending=[False, True]).iloc[0]["Cluster_ID"])
    name_map[panic_id] = "Systemic Global Panic / Risk-Off"
    used_ids.add(panic_id)

    # 2. Highest Positive Equity Momentum among remaining -> Broad Risk-On Expansion
    rem = profiles_df[~profiles_df["Cluster_ID"].isin(used_ids)]
    bull_id = int(rem.sort_values(["Avg_GlobalRet20D_Pct", "Avg_GlobalVol20D_Pct"], ascending=[False, True]).iloc[0]["Cluster_ID"])
    name_map[bull_id] = "Broad Risk-On Global Expansion"
    used_ids.add(bull_id)

    # 3. Remaining clusters categorized by Macro Driver (Rates/USD Tightening vs Oil/Gold Reflation vs Regional Chop)
    rem2 = profiles_df[~profiles_df["Cluster_ID"].isin(used_ids)].copy()
    if len(rem2) == 1:
        cid = int(rem2.iloc[0]["Cluster_ID"])
        r = rem2.iloc[0]
        if r["Avg_US10Y_20D_bps"] >= 10.0 or r["Avg_USD_20D_Pct"] >= 0.5:
            name_map[cid] = "Rates & USD Tightening Squeeze"
        elif r["Avg_Brent_20D_Pct"] >= 3.0 or r["Avg_Gold_20D_Pct"] >= 2.0:
            name_map[cid] = "Commodity & Gold Reflation Rotation"
        else:
            name_map[cid] = "Choppy / Regional Divergence"
        used_ids.add(cid)
    else:
        # Rank remaining by US10Y+USD tightening pressure first
        rem2["TighteningScore"] = rem2["Avg_US10Y_20D_bps"] / 20.0 + rem2["Avg_USD_20D_Pct"]
        tight_id = int(rem2.sort_values("TighteningScore", ascending=False).iloc[0]["Cluster_ID"])
        name_map[tight_id] = "Rates & USD Tightening Squeeze"
        used_ids.add(tight_id)

        rem3 = profiles_df[~profiles_df["Cluster_ID"].isin(used_ids)].copy()
        for idx_i, (_, r) in enumerate(rem3.sort_values("Avg_Brent_20D_Pct", ascending=False).iterrows()):
            cid = int(r["Cluster_ID"])
            if idx_i == 0 and (r["Avg_Brent_20D_Pct"] >= 2.0 or r["Avg_Gold_20D_Pct"] >= 1.5):
                name_map[cid] = "Commodity & Gold Reflation Rotation"
            elif idx_i == 0:
                name_map[cid] = "Choppy / Regional Divergence"
            else:
                name_map[cid] = "Low-Vol Consolidation / Rangebound"
            used_ids.add(cid)

    return name_map


def run_kmeans_global_states(
    train_ratio: float = 0.80,
    forced_k: int | None = None,
) -> dict[str, Any]:
    """
    Clusters global macro weather states using 9 strictly causal 20-day rolling cross-asset
    features (^VIX strictly excluded for honest independent validation):
      - Fits StandardScaler + PCA(4D) + KMeans strictly on chronological 80% Train split
      - Evaluates K in {3, 4, 5} via Train & Unseen 20% OOS Silhouette Scores
      - Produces 2D (PC1, PC2) scatter coordinates, Archetype Profiles, Independent ^VIX &
        Forward 20D S&P/Nifty Validation, and Today's 5 Nearest Historical Macro Analogs
    """
    piv_cls, piv_ret1, vix_s = _load_core_panels()

    # Build 9 strictly causal 20-day rolling macro-state descriptors (data <= t only!)
    eq_ret_1d = piv_ret1[EQUITY_INDICES]
    eq_comp_1d = eq_ret_1d.mean(axis=1)

    state_df = pd.DataFrame(index=piv_cls.index)
    state_df["GlobalEq_Mom20D"] = (1.0 + eq_comp_1d).rolling(20).apply(np.prod, raw=True) - 1.0
    state_df["GlobalEq_Vol20D"] = eq_comp_1d.rolling(20).std(ddof=1) * np.sqrt(252.0)
    state_df["Global_Dispersion20D"] = eq_ret_1d.std(axis=1, ddof=1).rolling(20).mean() * np.sqrt(252.0)

    west_20d = ((piv_cls[WEST_INDICES] / piv_cls[WEST_INDICES].shift(20)) - 1.0).mean(axis=1)
    asia_20d = ((piv_cls[ASIA_INDICES] / piv_cls[ASIA_INDICES].shift(20)) - 1.0).mean(axis=1)
    state_df["West_vs_Asia_Spread20D"] = west_20d - asia_20d

    state_df["USD_Mom20D"] = (piv_cls["DX-Y.NYB"] / piv_cls["DX-Y.NYB"].shift(20)) - 1.0
    state_df["US10Y_Chg20D"] = piv_cls["^TNX"] - piv_cls["^TNX"].shift(20)
    state_df["Brent_Mom20D"] = (piv_cls["BZ=F"] / piv_cls["BZ=F"].shift(20)) - 1.0
    state_df["Gold_Mom20D"] = (piv_cls["GC=F"] / piv_cls["GC=F"].shift(20)) - 1.0
    state_df["BTC_Mom20D"] = (piv_cls["BTC-USD"] / piv_cls["BTC-USD"].shift(20)) - 1.0

    state_df = state_df.dropna()
    feat_cols = list(state_df.columns)
    X_all = state_df.to_numpy(dtype=np.float64)
    dates = state_df.index
    n_obs = len(state_df)

    split_idx = int(n_obs * train_ratio)
    oos_start = dates[split_idx].strftime("%Y-%m-%d")

    # Fit Scaler & 4D State-PCA strictly on chronological 80% Train split (zero leakage)
    scaler = StandardScaler()
    Z_tr = scaler.fit_transform(X_all[:split_idx])
    Z_oos = scaler.transform(X_all[split_idx:])
    Z_all = np.vstack([Z_tr, Z_oos])

    state_pca = PCA(n_components=4, random_state=42)
    P_tr = state_pca.fit_transform(Z_tr)
    P_oos = state_pca.transform(Z_oos)
    P_all = np.vstack([P_tr, P_oos])
    state_pca_var_4d = round(float(np.sum(state_pca.explained_variance_ratio_) * 100.0), 1)
    state_pca_var_2d = round(float(np.sum(state_pca.explained_variance_ratio_[:2]) * 100.0), 1)

    # Benchmark K in {3, 4, 5} on Train Silhouette, Unseen OOS Silhouette & Calinski-Harabasz
    k_rows: list[dict[str, Any]] = []
    fitted_models: dict[int, KMeans] = {}
    for k in (3, 4, 5):
        km = KMeans(n_clusters=k, n_init=25, random_state=42)
        lbl_tr = km.fit_predict(P_tr)
        lbl_oos = km.predict(P_oos)

        sil_tr = float(silhouette_score(P_tr, lbl_tr))
        sil_oos = float(silhouette_score(P_oos, lbl_oos)) if len(np.unique(lbl_oos)) >= 2 else np.nan
        ch_tr = float(calinski_harabasz_score(P_tr, lbl_tr))
        fitted_models[k] = km

        k_rows.append(
            {
                "K_Clusters": k,
                "Train_Silhouette": round(sil_tr, 4),
                "OOS_Silhouette": round(sil_oos, 4) if np.isfinite(sil_oos) else np.nan,
                "Train_Calinski_Harabasz": round(ch_tr, 1),
                "Inertia_Train": round(float(km.inertia_), 1),
            }
        )

    k_bench_df = pd.DataFrame(k_rows)
    if forced_k in (3, 4, 5):
        best_k = int(forced_k)
    else:
        # Pick K with highest Train Silhouette (tie-break by OOS Silhouette)
        best_k = int(k_bench_df.sort_values(["Train_Silhouette", "OOS_Silhouette"], ascending=[False, False]).iloc[0]["K_Clusters"])

    best_km = fitted_models[best_k]
    labels_all = best_km.predict(P_all)

    # Align External ^VIX & Forward 20-Day S&P 500 / Nifty 50 outcomes for independent validation
    vix_al = vix_s.loc[dates].to_numpy(dtype=np.float64)
    sp_r = piv_ret1.loc[dates, "^GSPC"].to_numpy(dtype=np.float64)
    ni_r = piv_ret1.loc[dates, "^NSEI"].to_numpy(dtype=np.float64)

    fwd20_sp_ret = np.full(n_obs, np.nan)
    fwd20_sp_vol = np.full(n_obs, np.nan)
    fwd20_ni_ret = np.full(n_obs, np.nan)
    fwd20_ni_vol = np.full(n_obs, np.nan)

    for i in range(n_obs - 20):
        s20 = sp_r[i + 1 : i + 21]
        n20 = ni_r[i + 1 : i + 21]
        fwd20_sp_ret[i] = (np.prod(1.0 + s20) - 1.0) * 100.0
        fwd20_sp_vol[i] = np.std(s20, ddof=1) * np.sqrt(252.0) * 100.0
        fwd20_ni_ret[i] = (np.prod(1.0 + n20) - 1.0) * 100.0
        fwd20_ni_vol[i] = np.std(n20, ddof=1) * np.sqrt(252.0) * 100.0

    # Build Raw Cluster Profiles first (to name deterministically)
    prof_rows: list[dict[str, Any]] = []
    for cid in range(best_k):
        m = labels_all == cid
        sub = state_df.loc[m]
        prof_rows.append(
            {
                "Cluster_ID": cid,
                "Days": int(m.sum()),
                "Time_Share_Pct": round((m.sum() / n_obs) * 100.0, 1),
                "Avg_GlobalRet20D_Pct": round(float(sub["GlobalEq_Mom20D"].mean() * 100.0), 2),
                "Avg_GlobalVol20D_Pct": round(float(sub["GlobalEq_Vol20D"].mean() * 100.0), 2),
                "Avg_USD_20D_Pct": round(float(sub["USD_Mom20D"].mean() * 100.0), 2),
                "Avg_US10Y_20D_bps": round(float(sub["US10Y_Chg20D"].mean() * 100.0), 1),
                "Avg_Brent_20D_Pct": round(float(sub["Brent_Mom20D"].mean() * 100.0), 2),
                "Avg_Gold_20D_Pct": round(float(sub["Gold_Mom20D"].mean() * 100.0), 2),
                "Avg_BTC_20D_Pct": round(float(sub["BTC_Mom20D"].mean() * 100.0), 2),
                "Ext_Mean_VIX": round(float(np.mean(vix_al[m])), 2),
                "Fwd20D_SP500_RetPct": round(float(np.nanmean(fwd20_sp_ret[m])), 2),
                "Fwd20D_SP500_VolPct": round(float(np.nanmean(fwd20_sp_vol[m])), 2),
                "Fwd20D_Nifty_RetPct": round(float(np.nanmean(fwd20_ni_ret[m])), 2),
                "Fwd20D_Nifty_VolPct": round(float(np.nanmean(fwd20_ni_vol[m])), 2),
            }
        )
    profiles_df = pd.DataFrame(prof_rows)
    name_map = _assign_unique_state_names(profiles_df)
    profiles_df.insert(1, "Macro_Archetype", profiles_df["Cluster_ID"].map(name_map))
    profiles_df = profiles_df.sort_values("Avg_GlobalVol20D_Pct", ascending=True).reset_index(drop=True)

    # Full 2D/4D Scatter Timeline Payload
    timeline_df = pd.DataFrame(
        {
            "TradeDate": dates.strftime("%Y-%m-%d"),
            "Window": np.where(np.arange(n_obs) < split_idx, "Train (2015–2024)", "Unseen OOS (2024–2026)"),
            "Cluster_ID": labels_all,
            "Macro_Archetype": [name_map[int(c)] for c in labels_all],
            "State_PC1": np.round(P_all[:, 0], 3),
            "State_PC2": np.round(P_all[:, 1], 3),
            "GlobalEq_Mom20D_Pct": np.round(state_df["GlobalEq_Mom20D"].to_numpy() * 100.0, 2),
            "GlobalEq_Vol20D_Pct": np.round(state_df["GlobalEq_Vol20D"].to_numpy() * 100.0, 2),
            "External_VIX": np.round(vix_al, 2),
        }
    )

    # Find Top 5 Distinct Historical Macro Analogs to Today (Euclidean distance in 4D PCA Space, >= 60 days prior)
    today_vec = P_all[-1]
    dists = np.linalg.norm(P_all[:-60] - today_vec, axis=1)
    analog_pool = timeline_df.iloc[:-60].copy()
    analog_pool["PCA_Distance"] = np.round(dists, 3)
    analog_pool["Fwd20D_SP500_RetPct"] = np.round(fwd20_sp_ret[:-60], 2)
    analog_pool["Fwd20D_Nifty_RetPct"] = np.round(fwd20_ni_ret[:-60], 2)
    analog_pool["YearMonth"] = pd.to_datetime(analog_pool["TradeDate"]).dt.to_period("M").astype(str)

    # Pick closest unique month per analog so we don't list 5 consecutive days from the same week
    min_month_idx = analog_pool.groupby("YearMonth")["PCA_Distance"].idxmin()
    analogs_df = (
        analog_pool.loc[
            min_month_idx,
            [
                "TradeDate", "PCA_Distance", "Macro_Archetype", "GlobalEq_Mom20D_Pct",
                "GlobalEq_Vol20D_Pct", "External_VIX", "Fwd20D_SP500_RetPct", "Fwd20D_Nifty_RetPct",
            ],
        ]
        .sort_values("PCA_Distance", ascending=True)
        .head(5)
        .reset_index(drop=True)
    )

    latest = timeline_df.iloc[-1]
    k_sel_row = k_bench_df[k_bench_df["K_Clusters"] == best_k].iloc[0]

    live_state = {
        "as_of_date": str(latest["TradeDate"]),
        "oos_start_date": oos_start,
        "selected_k": best_k,
        "train_silhouette": float(k_sel_row["Train_Silhouette"]),
        "oos_silhouette": float(k_sel_row["OOS_Silhouette"]),
        "state_pca_4d_var_pct": state_pca_var_4d,
        "state_pca_2d_var_pct": state_pca_var_2d,
        "current_cluster_id": int(latest["Cluster_ID"]),
        "current_archetype": str(latest["Macro_Archetype"]),
        "current_global_mom20d_pct": float(latest["GlobalEq_Mom20D_Pct"]),
        "current_global_vol20d_pct": float(latest["GlobalEq_Vol20D_Pct"]),
        "external_vix": float(latest["External_VIX"]),
        "closest_analog_date": str(analogs_df.iloc[0]["TradeDate"]),
        "closest_analog_sp500_fwd20d": float(analogs_df.iloc[0]["Fwd20D_SP500_RetPct"]),
    }

    return {
        "live_state": live_state,
        "k_benchmark_df": k_bench_df,
        "profiles_df": profiles_df,
        "analogs_df": analogs_df,
        "timeline_df": timeline_df,
    }


# =============================================================================
# 4. UNIFIED MODEL 5 RUNNER (FOR FASTAPI & TAB 3)
# =============================================================================
def run_pca_kmeans_global_suite(forced_k: int | None = None) -> dict[str, Any]:
    """Runs both Part A (PCA Global Risk Factors) and Part B (K-Means Global States) end-to-end."""
    part_a = run_global_pca_factors(horizon_days=2, train_ratio=0.80)
    part_b = run_kmeans_global_states(train_ratio=0.80, forced_k=forced_k)

    ps = part_a["pca_summary"]
    ls = part_b["live_state"]
    prof = part_b["profiles_df"]
    panic_r = prof.iloc[-1]
    calm_r = prof.iloc[0]

    notes = {
        "finance_context": (
            "Global portfolios rarely face 13 independent risks—most daily equity, bond, currency, and commodity swings "
            "collapse onto 3–4 hidden Global Risk Factors (Risk-On Tide, Rates/Dollar, Commodities/Gold). Grouping days "
            "into multi-asset Macro States reveals both the live regime and its closest historical market analogs."
        ),
        "ds_methodology": (
            f"Part A fits zero-leakage 80/20 PCA on 13 core cross-asset 2-day moves (verifying Train vs. Unseen OOS "
            f"explained variance). Part B compresses 9 causal 20-day macro descriptors (^VIX strictly excluded) via "
            f"4D PCA ({ls['state_pca_4d_var_pct']}% var) -> K-Means (K={ls['selected_k']} selected by Silhouette: "
            f"Train {ls['train_silhouette']:.3f}, OOS {ls['oos_silhouette']:.3f})."
        ),
        "key_insight": (
            f"Top 3 Global PCA Factors explain {ps['top3_train_cum_pct']}% of cross-asset variance on Train and "
            f"{ps['top3_oos_cum_pct']}% on Unseen OOS ({ps['oos_start_date']}–2026), confirming stable global risk structure. "
            f"India's Nifty 50 is {ps['india_global_share_pct']}% globally driven vs. {ps['india_local_share_pct']}% local "
            f"(most global asset: {ps['most_global_asset']}). Today ({ls['as_of_date']}), K-Means places the world in "
            f"'{ls['current_archetype']}' (Closest historical analog: {ls['closest_analog_date']}); externally, "
            f"'{panic_r['Macro_Archetype']}' averages VIX {panic_r['Ext_Mean_VIX']} vs. {calm_r['Ext_Mean_VIX']} in '{calm_r['Macro_Archetype']}'."
        ),
        "graph_summary": (
            f"2D PCA Macro-State Map captures {ls['state_pca_2d_var_pct']}% of 9-indicator global weather variance across "
            f"K={ls['selected_k']} distinct regimes; live marker ({ls['as_of_date']}) sits inside '{ls['current_archetype']}'."
        ),
        "table_summary": (
            f"Top 5 historical analog periods closest to today's 9-indicator global macro vector in 4D PCA space, "
            f"showing realized forward 20-day S&P 500 & India Nifty 50 returns after each historical match."
        ),
    }

    return {
        "pca_summary": ps,
        "scree_df": part_a["scree_df"],
        "asset_factors_df": part_a["asset_factors_df"],
        "live_state": ls,
        "k_benchmark_df": part_b["k_benchmark_df"],
        "profiles_df": part_b["profiles_df"],
        "analogs_df": part_b["analogs_df"],
        "timeline_df": part_b["timeline_df"],
        "notes": notes,
    }


# =============================================================================
# 5. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 114)
    print("PHASE B — MODEL 5 OF 9 (model05_pca_global_factors.py) — STANDALONE TERMINAL AUDIT")
    print("=" * 114)

    res = run_pca_kmeans_global_suite()
    ps = res["pca_summary"]
    ls = res["live_state"]

    print(f"\n1. PART A — PCA SCREE VARIANCE & 80/20 OOS FACTOR STABILITY (UNSEEN OOS >= {ps['oos_start_date']}):")
    print(res["scree_df"].to_string(index=False))

    print("\n2. ASSET FACTOR LOADINGS & GLOBAL VS. LOCAL RISK DECOMPOSITION (TOP-3 PCA COMMUNALITY):")
    print(res["asset_factors_df"].to_string(index=False))

    print(f"\n3. PART B — K-MEANS CLUSTER SELECTION BENCHMARK (9 CAUSAL MACRO FEATURES -> 4D PCA, {ls['state_pca_4d_var_pct']}% VAR):")
    print(res["k_benchmark_df"].to_string(index=False))
    print(
        f"   -> Selected K = {ls['selected_k']} | Live Global Macro State ({ls['as_of_date']}): "
        f"[{ls['current_archetype']}] (20D Global Ret = {ls['current_global_mom20d_pct']:+.2f}%, "
        f"Vol = {ls['current_global_vol20d_pct']}%, Ext VIX = {ls['external_vix']})"
    )

    p_cols = [
        "Macro_Archetype", "Days", "Time_Share_Pct", "Avg_GlobalRet20D_Pct", "Avg_GlobalVol20D_Pct",
        "Avg_USD_20D_Pct", "Avg_US10Y_20D_bps", "Avg_Brent_20D_Pct", "Ext_Mean_VIX",
        "Fwd20D_SP500_RetPct", "Fwd20D_SP500_VolPct", "Fwd20D_Nifty_VolPct",
    ]
    print("\n4. DISCOVERED GLOBAL MACRO ARCHETYPES & INDEPENDENT ^VIX / FORWARD-20D VALIDATION:")
    print(res["profiles_df"][p_cols].to_string(index=False))

    print(f"\n5. TOP 5 HISTORICAL MACRO ANALOGS TO TODAY ({ls['as_of_date']}) IN 4D PCA WEATHER SPACE:")
    print(res["analogs_df"].to_string(index=False))

    print(f"\n   [Key Insight] {res['notes']['key_insight']}")
    print(f"   [Table Summary] {res['notes']['table_summary']}")
    print("=" * 114)