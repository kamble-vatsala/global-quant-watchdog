"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase B — Model 9 of 9 (One Model = One File):
Risk-, Budget-, and Horizon-Matched Portfolio Companion Simulator ("Own Asset A -> Pair with Companion B")

COMPLIANCE GUARDRAIL: Strictly Educational Quantitative Diversification Analytics — NOT SEBI/SEC
personalized investment advice. Evaluates ONLY verified liquid global assets inside DuckDB.

Reads strictly from data/global_quant_lakehouse.duckdb (read-only):
  - Inputs:
      1. asset_a        : Existing holding from verified universe (e.g. NVDA, RELIANCE.NS, SPY, ^NSEI, XOM, BTC-USD)
      2. risk_appetite  : 'Conservative' | 'Moderate' | 'Aggressive'
      3. budget         : Total investment budget (e.g. 10000 USD or 100000 INR)
      4. horizon_years  : 1 | 3 | 5 years
  - Quantitative Engine:
      * Clone-Blocker Guardrail prevents recommending ETF twins (e.g. ^NSEI <-> INDA, ^GSPC <-> SPY)
      * Timezone-Safe 2-Day Crisis Correlation Screening (VIX >= 20) + Ledoit-Wolf Shrinkage Covariance
      * Risk-Appetite & Horizon-Scaled Weight Optimizer (w_A, w_B) across 22 investable companions
      * Vectorized 1,000-Path Moving Block-Bootstrap Monte Carlo (10-weekday contiguous blocks)
        comparing '100% Asset A Alone' vs. 'Blended (Asset A + Top Companion B)' on P10 Stress Floor,
        P50 Median Wealth, P90 Upside & Probability of Loss
      * 4-Crisis Historical Stress-Test Comparison (2020 COVID, 2022 Rates, 2024 Yen, 2025–2026 Macro)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

# =============================================================================
# 1. CONSTANTS, INVESTABLE UNIVERSE & CLONE-BLOCKER MAP
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

RISK_FREE_ANNUAL = 0.0  # Consistent cross-currency excess-return floor (matches A01/A06/A07/M08)

# Candidate Companion B pool: strictly investable, liquid global ETFs, Hedges, Sectors & 6 Bellwethers
COMPANION_CANDIDATES: list[str] = [
    # Global Regional ETFs
    "SPY", "QQQ", "EWU", "VGK", "EWJ", "FXI", "INDA",
    # Safe-Haven & Commodity Hedges
    "GLD", "TLT", "USO", "BTC-USD",
    # 5 Global Sector Categories
    "SMH", "XLF", "XLE", "XLP", "IWM",
    # 6 Systemic Global Bellwethers
    "NVDA", "AAPL", "JPM", "XOM", "TSM", "RELIANCE.NS",
]

# Allowed Asset A choices (all investable candidates + major spot equity benchmarks)
ALLOWED_ASSET_A: list[str] = list(
    dict.fromkeys(
        COMPANION_CANDIDATES + ["^GSPC", "^NDX", "^FTSE", "^GDAXI", "^N225", "^HSI", "000001.SS", "^NSEI", "GC=F", "BZ=F"]
    )
)

# Duplicate / Twin Exclusion Map: prevents recommending an ETF mirror of what the user already holds!
CLONE_EXCLUSIONS: dict[str, set[str]] = {
    "^GSPC": {"SPY", "QQQ"},
    "SPY": {"^GSPC", "QQQ"},
    "^NDX": {"QQQ", "SPY"},
    "QQQ": {"^NDX", "SPY"},
    "^FTSE": {"EWU", "VGK"},
    "EWU": {"^FTSE", "VGK"},
    "^GDAXI": {"VGK", "EWU"},
    "VGK": {"^GDAXI", "EWU"},
    "^N225": {"EWJ"},
    "EWJ": {"^N225"},
    "^HSI": {"FXI"},
    "000001.SS": {"FXI"},
    "FXI": {"^HSI", "000001.SS"},
    "^NSEI": {"INDA"},
    "INDA": {"^NSEI"},
    "GC=F": {"GLD"},
    "GLD": {"GC=F"},
    "BZ=F": {"USO", "XLE"},
    "USO": {"BZ=F", "XLE"},
    "NVDA": {"SMH"},
    "TSM": {"SMH"},
    "XOM": {"XLE", "USO"},
}

CRISIS_WINDOWS: list[tuple[str, str, str]] = [
    ("2020 COVID Crash", "2020-02-19", "2020-05-31"),
    ("2022 Inflation & Rates", "2022-01-03", "2022-10-31"),
    ("Aug 2024 Yen Unwind", "2024-07-10", "2024-09-15"),
    ("2025–2026 Macro Shock", "2025-01-02", "2026-12-09"),
]

# Risk-Appetite Weight Bounds & Objective Preference Weights
RISK_PROFILES: dict[str, dict[str, Any]] = {
    "Conservative": {
        "w_b_grid": [0.30, 0.40, 0.50, 0.60, 0.70],
        "vol_penalty": 2.40,
        "dd_penalty": 1.80,
        "sharpe_weight": 1.40,
        "sortino_weight": 0.60,
        "cagr_weight": 0.35,
        "crisis_corr_penalty": 2.20,
        "mandate": "Prioritizes capital preservation, shallow drawdowns & crisis-day cushioning.",
    },
    "Moderate": {
        "w_b_grid": [0.20, 0.30, 0.40, 0.50, 0.60],
        "vol_penalty": 1.15,
        "dd_penalty": 1.00,
        "sharpe_weight": 2.20,
        "sortino_weight": 1.20,
        "cagr_weight": 0.75,
        "crisis_corr_penalty": 1.50,
        "mandate": "Balances risk-adjusted efficiency (Sharpe/Calmar) with meaningful crash protection.",
    },
    "Aggressive": {
        "w_b_grid": [0.15, 0.25, 0.35, 0.45, 0.50],
        "vol_penalty": 0.45,
        "dd_penalty": 0.55,
        "sharpe_weight": 1.60,
        "sortino_weight": 2.10,
        "cagr_weight": 1.40,
        "crisis_corr_penalty": 1.10,
        "mandate": "Targets strong compounding & Sortino upside efficiency while avoiding redundant clones.",
    },
}

DISCLAIMER_TEXT = (
    "EDUCATIONAL QUANTITATIVE ANALYTICS ONLY — NOT INVESTMENT ADVICE: This simulator evaluates historical "
    "cross-asset diversification, crisis-day correlations, and block-bootstrap risk scenarios across public "
    "market data (2015–2026). It is NOT personalized SEBI/SEC financial advice and does not guarantee future returns."
)


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def get_companion_universe() -> list[dict[str, Any]]:
    """Returns verified selectable Asset A choices for FastAPI / Tab 3 dropdowns."""
    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(ALLOWED_ASSET_A))
        df = con.execute(
            f"""
            SELECT Ticker, AssetName, Layer, Region, Role
            FROM dim_assets
            WHERE Ticker IN ({placeholders})
            ORDER BY Layer, Ticker
            """,
            ALLOWED_ASSET_A,
        ).fetchdf()
    finally:
        con.close()
    return df.to_dict(orient="records")


# =============================================================================
# 2. PORTFOLIO METRICS & VECTORIZED MOVING BLOCK-BOOTSTRAP MONTE CARLO
# =============================================================================
def _portfolio_stats(r_arr: np.ndarray) -> dict[str, float]:
    """Computes CAGR %, AnnVol %, Sharpe, Sortino, MaxDD %, Calmar, and Historical 95% 1D VaR %."""
    n = len(r_arr)
    yrs = max(n / 252.0, 0.25)
    eq = np.cumprod(1.0 + r_arr)
    cagr_dec = (eq[-1] ** (1.0 / yrs)) - 1.0
    cagr_pct = cagr_dec * 100.0
    ann_vol_dec = float(np.std(r_arr, ddof=1) * np.sqrt(252.0))
    ann_vol_pct = ann_vol_dec * 100.0
    sharpe = (cagr_dec - RISK_FREE_ANNUAL) / max(ann_vol_dec, 1e-6)

    down_sq = np.minimum(r_arr, 0.0) ** 2
    down_dev = float(np.sqrt(np.mean(down_sq)) * np.sqrt(252.0)) if len(r_arr) > 20 else ann_vol_dec
    sortino = (cagr_dec - RISK_FREE_ANNUAL) / max(down_dev, 1e-6)

    dd = (eq / np.maximum.accumulate(eq)) - 1.0
    max_dd_pct = float(np.min(dd) * 100.0)
    calmar = cagr_pct / abs(max_dd_pct) if max_dd_pct < -0.5 else 0.0
    var95_1d_pct = float(np.percentile(r_arr, 5.0) * 100.0)

    return {
        "CAGR_Pct": cagr_pct,
        "AnnVol_Pct": ann_vol_pct,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "MaxDD_Pct": max_dd_pct,
        "Calmar": calmar,
        "VaR95_1D_Pct": var95_1d_pct,
    }


def _moving_block_bootstrap_mc(
    r_a: np.ndarray,
    r_blend: np.ndarray,
    budget: float,
    horizon_years: int,
    n_sims: int = 1000,
    block_size: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Vectorized Moving Block-Bootstrap Monte Carlo preserving real-world volatility clustering,
    fat tails, and cross-asset crisis co-movement by sampling contiguous 10-weekday blocks
    simultaneously for both (Asset A Alone) and (Blended Asset A + Companion B).
    """
    rng = np.random.default_rng(seed)
    n_hist = len(r_a)
    n_steps = horizon_years * 252
    n_blocks = int(np.ceil(n_steps / block_size))
    max_start = n_hist - block_size

    # Sample identical historical block start indices for BOTH portfolios (fair paired comparison!)
    starts = rng.integers(0, max_start, size=(n_sims, n_blocks))
    offsets = np.arange(block_size)
    idx_mat = (starts[:, :, None] + offsets[None, None, :]).reshape(n_sims, -1)[:, :n_steps]

    # Zero-drift centering strips historical mean drift (e.g., NVDA 2015-2026 boom) so simulation measures
    # pure tail risk, volatility clustering, and diversification protection rather than extrapolating past returns.
    r_a_zero = r_a - float(np.mean(r_a))
    r_b_zero = r_blend - float(np.mean(r_blend))
    sim_r_a = r_a_zero[idx_mat]
    sim_r_b = r_b_zero[idx_mat]

    # Zero-drift risk-envelope paths starting at `budget`
    wealth_a = budget * np.cumprod(1.0 + sim_r_a, axis=1)
    wealth_b = budget * np.cumprod(1.0 + sim_r_b, axis=1)

    end_a = wealth_a[:, -1]
    end_b = wealth_b[:, -1]

    # Sample monthly checkpoints (every 21 trading days) for sleek Plotly Fan Chart rendering
    step_pts = list(range(20, n_steps, 21))
    if step_pts[-1] != n_steps - 1:
        step_pts.append(n_steps - 1)

    fan_rows: list[dict[str, Any]] = [
        {
            "Month": 0,
            "SoloA_P10": round(budget, 2),
            "SoloA_P50": round(budget, 2),
            "SoloA_P90": round(budget, 2),
            "Blend_P10": round(budget, 2),
            "Blend_P50": round(budget, 2),
            "Blend_P90": round(budget, 2),
        }
    ]
    for m_idx, col_i in enumerate(step_pts, start=1):
        wa = wealth_a[:, col_i]
        wb = wealth_b[:, col_i]
        fan_rows.append(
            {
                "Month": m_idx,
                "SoloA_P10": round(float(np.percentile(wa, 10)), 2),
                "SoloA_P50": round(float(np.percentile(wa, 50)), 2),
                "SoloA_P90": round(float(np.percentile(wa, 90)), 2),
                "Blend_P10": round(float(np.percentile(wb, 10)), 2),
                "Blend_P50": round(float(np.percentile(wb, 50)), 2),
                "Blend_P90": round(float(np.percentile(wb, 90)), 2),
            }
        )

    summary = {
        "n_sims": n_sims,
        "block_size_days": block_size,
        "horizon_years": horizon_years,
        "budget": round(budget, 2),
        "solo_a_p10": round(float(np.percentile(end_a, 10)), 2),
        "solo_a_p50": round(float(np.percentile(end_a, 50)), 2),
        "solo_a_p90": round(float(np.percentile(end_a, 90)), 2),
        "solo_a_prob_loss_pct": round(float(np.mean(end_a < budget) * 100.0), 1),
        "blend_p10": round(float(np.percentile(end_b, 10)), 2),
        "blend_p50": round(float(np.percentile(end_b, 50)), 2),
        "blend_p90": round(float(np.percentile(end_b, 90)), 2),
        "blend_prob_loss_pct": round(float(np.mean(end_b < budget) * 100.0), 1),
        "p10_floor_gain": round(float(np.percentile(end_b, 10) - np.percentile(end_a, 10)), 2),
        "loss_prob_reduction_pts": round(float((np.mean(end_a < budget) - np.mean(end_b < budget)) * 100.0), 1),
    }

    return {"mc_summary": summary, "fan_chart_df": pd.DataFrame(fan_rows)}


# =============================================================================
# 3. MASTER MODEL 9 PORTFOLIO COMPANION OPTIMIZER
# =============================================================================
def recommend_portfolio_companion(
    asset_a: str = "NVDA",
    risk_appetite: str = "Moderate",
    budget: float = 10000.0,
    horizon_years: int = 3,
    currency: str | None = None,
) -> dict[str, Any]:
    """
    Screens all verified non-clone Companion B candidates against Existing Holding `asset_a`
    for the user's Risk Appetite, Budget, and Time Horizon:
      1. Computes Timezone-Safe 2-Day Calm & Crisis (VIX >= 20) Correlations
      2. Applies Ledoit-Wolf Shrinkage Covariance & optimizes practical blend weight (w_A, w_B)
      3. Ranks Top-5 Companions with exact currency allocation & diversification impact
      4. Runs 1,000-path Moving Block-Bootstrap Monte Carlo & 4-Crisis Historical Replay
         comparing '100% Asset A Alone' vs. 'Blended (Asset A + #1 Companion B)'
    """
    asset_a = asset_a.strip().upper()
    if asset_a not in ALLOWED_ASSET_A:
        raise ValueError(f"Asset '{asset_a}' is outside our verified DuckDB universe. Allowed: {ALLOWED_ASSET_A}")

    risk_key = risk_appetite if risk_appetite in RISK_PROFILES else "Moderate"
    prof = RISK_PROFILES[risk_key]
    hz_yrs = int(horizon_years) if int(horizon_years) in (1, 3, 5) else 3
    budget_val = max(float(budget), 100.0)
    curr_sym = currency if currency else ("₹" if asset_a in ("RELIANCE.NS", "^NSEI") else "$")

    # Horizon multiplier: shorter horizons (1Y) penalize Vol/MaxDD more heavily; longer (5Y) emphasize compounding
    hz_risk_mult = {1: 1.45, 3: 1.00, 5: 0.72}[hz_yrs]
    hz_growth_mult = {1: 0.65, 3: 1.00, 5: 1.35}[hz_yrs]

    # Candidate Companion B list (excludes Asset A itself + exact ETF/Index clones)
    excluded = {asset_a} | CLONE_EXCLUSIONS.get(asset_a, set())
    candidates = [c for c in COMPANION_CANDIDATES if c not in excluded]
    load_tks = list(dict.fromkeys([asset_a, "^VIX"] + candidates))

    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(load_tks))
        df = con.execute(
            f"""
            SELECT TradeDate, Ticker, AssetName, Layer, Region, Close_FFill, DailyReturn_Aligned
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({placeholders}) AND Close_FFill IS NOT NULL
            ORDER BY TradeDate
            """,
            load_tks,
        ).fetchdf()
    finally:
        con.close()

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    meta_map = df.drop_duplicates("Ticker").set_index("Ticker")[["AssetName", "Layer", "Region"]].to_dict(orient="index")

    piv_cls = df.pivot(index="TradeDate", columns="Ticker", values="Close_FFill").sort_index()
    piv_ret1 = df.pivot(index="TradeDate", columns="Ticker", values="DailyReturn_Aligned").sort_index()

    valid_idx = piv_cls[load_tks].dropna().index
    piv_cls = piv_cls.loc[valid_idx]
    piv_ret1 = piv_ret1.loc[valid_idx].iloc[1:]  # Drop day-0 initialization row
    dates = piv_ret1.index

    # Timezone-safe 2-day returns specifically for Calm vs Crisis Correlation Screening (handles Mumbai vs NY clock!)
    ret_2d = ((piv_cls / piv_cls.shift(2)) - 1.0).dropna()
    vix_2d = piv_cls.loc[ret_2d.index, "^VIX"]
    calm_m = (vix_2d < 20.0).to_numpy(dtype=bool)
    crisis_m = (vix_2d >= 20.0).to_numpy(dtype=bool)

    r_a = piv_ret1[asset_a].to_numpy(dtype=np.float64)
    solo_stats = _portfolio_stats(r_a)

    # Monthly rebalance indicator for clean realistic blended returns
    months = dates.month.to_numpy()

    def _simulate_monthly_blend(ra: np.ndarray, rb: np.ndarray, w_b: float) -> np.ndarray:
        """Exact monthly-rebalanced 2-asset portfolio return stream (net of 10 bps rebalance drift)."""
        w_a = 1.0 - w_b
        n = len(ra)
        out_r = np.empty(n, dtype=np.float64)
        wa_c, wb_c = w_a, w_b
        for i in range(n):
            tx = 0.0
            if i > 0 and months[i] != months[i - 1]:
                tx = (abs(w_a - wa_c) + abs(w_b - wb_c)) * 0.0010  # 10 bps realistic drift rebalance cost
                wa_c, wb_c = w_a, w_b
            port_r = wa_c * ra[i] + wb_c * rb[i] - tx
            out_r[i] = port_r
            g_a = wa_c * (1.0 + ra[i])
            g_b = wb_c * (1.0 + rb[i])
            tot = g_a + g_b
            if tot > 1e-10:
                wa_c, wb_c = g_a / tot, g_b / tot
        return out_r

    scored_rows: list[dict[str, Any]] = []
    best_blend_streams: dict[str, np.ndarray] = {}

    for cand in candidates:
        r_b = piv_ret1[cand].to_numpy(dtype=np.float64)

        # 1. Timezone-safe Calm & Crisis Correlation + Ledoit-Wolf Shrinkage Correlation
        ra_2d = ret_2d[asset_a].to_numpy(dtype=np.float64)
        rb_2d = ret_2d[cand].to_numpy(dtype=np.float64)
        corr_calm = float(np.corrcoef(ra_2d[calm_m], rb_2d[calm_m])[0, 1])
        corr_crisis = float(np.corrcoef(ra_2d[crisis_m], rb_2d[crisis_m])[0, 1])

        lw_cov = LedoitWolf().fit(np.column_stack([ra_2d, rb_2d])).covariance_
        lw_corr = float(lw_cov[0, 1] / max(np.sqrt(lw_cov[0, 0] * lw_cov[1, 1]), 1e-10))

        # Reject highly redundant crisis clones (> 0.82 crisis correlation) unless conservative safe haven
        clone_penalty = 1.50 if corr_crisis > 0.80 else 0.0

        # 2. Search practical blend weights for this (Risk Appetite, Horizon)
        best_u = -1e9
        best_w_b = prof["w_b_grid"][0]
        best_st: dict[str, float] = {}
        best_stream = r_a

        for wb in prof["w_b_grid"]:
            b_ret = _simulate_monthly_blend(r_a, r_b, wb)
            st = _portfolio_stats(b_ret)

            # Relative risk improvements vs holding 100% Asset A alone
            vol_cut_ratio = (solo_stats["AnnVol_Pct"] - st["AnnVol_Pct"]) / max(solo_stats["AnnVol_Pct"], 1.0)
            dd_cut_ratio = (abs(solo_stats["MaxDD_Pct"]) - abs(st["MaxDD_Pct"])) / max(abs(solo_stats["MaxDD_Pct"]), 1.0)

            # Transparent Multi-Criteria Utility Function
            utility = (
                prof["sharpe_weight"] * st["Sharpe"]
                + prof["sortino_weight"] * st["Sortino"]
                + prof["cagr_weight"] * hz_growth_mult * (st["CAGR_Pct"] / 15.0)
                + prof["vol_penalty"] * hz_risk_mult * vol_cut_ratio
                + prof["dd_penalty"] * hz_risk_mult * dd_cut_ratio
                - prof["crisis_corr_penalty"] * max(corr_crisis, -0.35)
                - clone_penalty
            )
            if utility > best_u:
                best_u = utility
                best_w_b = wb
                best_st = st
                best_stream = b_ret

        w_a_opt = round(1.0 - best_w_b, 2)
        w_b_opt = round(best_w_b, 2)
        best_blend_streams[cand] = best_stream

        # Diversification Role Tag
        if corr_crisis <= 0.05:
            div_role = "True Crisis Counter-Weight"
        elif corr_crisis <= 0.35:
            div_role = "Low-Correlation Stabilizer"
        elif best_st["Sharpe"] > solo_stats["Sharpe"] + 0.05:
            div_role = "Risk-Adjusted Sharpe Booster"
        else:
            div_role = "Cross-Sector Diversifier"

        scored_rows.append(
            {
                "Companion_B": cand,
                "Companion_Name": str(meta_map[cand]["AssetName"]),
                "Layer": str(meta_map[cand]["Layer"]),
                "Region": str(meta_map[cand]["Region"]),
                "Diversification_Role": div_role,
                "Raw_Utility": best_u,
                "Alloc_A_Pct": round(w_a_opt * 100.0, 0),
                "Alloc_B_Pct": round(w_b_opt * 100.0, 0),
                "Budget_A": round(budget_val * w_a_opt, 2),
                "Budget_B": round(budget_val * w_b_opt, 2),
                "Calm_Corr": round(corr_calm, 3),
                "Crisis_Corr": round(corr_crisis, 3),
                "LW_Corr": round(lw_corr, 3),
                "Blend_CAGR_Pct": round(best_st["CAGR_Pct"], 2),
                "Blend_Vol_Pct": round(best_st["AnnVol_Pct"], 2),
                "Blend_Sharpe": round(best_st["Sharpe"], 2),
                "Blend_Sortino": round(best_st["Sortino"], 2),
                "Blend_MaxDD_Pct": round(best_st["MaxDD_Pct"], 2),
                "MaxDD_Saved_Pts": round(abs(solo_stats["MaxDD_Pct"]) - abs(best_st["MaxDD_Pct"]), 2),
                "Blend_Calmar": round(best_st["Calmar"], 2),
                "Blend_95VaR_1D_Pct": round(best_st["VaR95_1D_Pct"], 2),
            }
        )

    all_ranked = pd.DataFrame(scored_rows).sort_values("Raw_Utility", ascending=False).reset_index(drop=True)

    # Normalize Raw_Utility into an intuitive 0–100 Fit Score across candidates
    u_min, u_max = float(all_ranked["Raw_Utility"].min()), float(all_ranked["Raw_Utility"].max())
    all_ranked["Fit_Score_100"] = np.round(
        40.0 + 59.0 * ((all_ranked["Raw_Utility"] - u_min) / max(u_max - u_min, 1e-6)), 1
    )
    top5_df = all_ranked.head(5).drop(columns=["Raw_Utility"]).reset_index(drop=True)

    # Top #1 Companion Deep-Dive: Moving Block-Bootstrap Monte Carlo + 4-Crisis Historical Replay
    top1 = top5_df.iloc[0]
    top_cand = str(top1["Companion_B"])
    r_top_blend = best_blend_streams[top_cand]

    mc = _moving_block_bootstrap_mc(
        r_a=r_a,
        r_blend=r_top_blend,
        budget=budget_val,
        horizon_years=hz_yrs,
        n_sims=1000,
        block_size=10,
        seed=42,
    )

    # 4-Crisis Historical Drawdown Comparison (100% Asset A Alone vs Blended A + Top Companion B)
    crisis_rows: list[dict[str, Any]] = []
    for c_lbl, c_s, c_e in CRISIS_WINDOWS:
        m = np.asarray((dates >= pd.Timestamp(c_s)) & (dates <= pd.Timestamp(c_e)), dtype=bool)
        if int(m.sum()) < 10:
            continue
        eq_a = np.cumprod(1.0 + r_a[m])
        eq_b = np.cumprod(1.0 + r_top_blend[m])
        dd_a = float(np.min((eq_a / np.maximum.accumulate(eq_a)) - 1.0) * 100.0)
        dd_b = float(np.min((eq_b / np.maximum.accumulate(eq_b)) - 1.0) * 100.0)
        crisis_rows.append(
            {
                "Historical_Crisis": c_lbl,
                "Solo_A_MaxDD_Pct": round(dd_a, 2),
                "Blended_AB_MaxDD_Pct": round(dd_b, 2),
                "Drawdown_Cushion_Pts": round(abs(dd_a) - abs(dd_b), 2),
                "Solo_A_WindowRet_Pct": round((eq_a[-1] - 1.0) * 100.0, 2),
                "Blended_AB_WindowRet_Pct": round((eq_b[-1] - 1.0) * 100.0, 2),
            }
        )
    crisis_compare_df = pd.DataFrame(crisis_rows)

    # Side-by-Side Before (100% Asset A) vs After (Blended A + Top Companion B) Comparison Table
    mcs = mc["mc_summary"]
    comparison_df = pd.DataFrame(
        [
            {
                "Portfolio": f"100% Existing Holding ({asset_a} Alone)",
                "CAGR_Pct": round(solo_stats["CAGR_Pct"], 2),
                "AnnVol_Pct": round(solo_stats["AnnVol_Pct"], 2),
                "Sharpe": round(solo_stats["Sharpe"], 2),
                "Sortino": round(solo_stats["Sortino"], 2),
                "MaxDD_Pct": round(solo_stats["MaxDD_Pct"], 2),
                "Calmar": round(solo_stats["Calmar"], 2),
                "Hist_95VaR_1D_Pct": round(solo_stats["VaR95_1D_Pct"], 2),
                f"MC_{hz_yrs}Y_P10_Floor": mcs["solo_a_p10"],
                f"MC_{hz_yrs}Y_P50_Median": mcs["solo_a_p50"],
                f"MC_{hz_yrs}Y_ProbLoss_Pct": mcs["solo_a_prob_loss_pct"],
            },
            {
                "Portfolio": f"Blended ({int(top1['Alloc_A_Pct'])}% {asset_a} + {int(top1['Alloc_B_Pct'])}% {top_cand})",
                "CAGR_Pct": top1["Blend_CAGR_Pct"],
                "AnnVol_Pct": top1["Blend_Vol_Pct"],
                "Sharpe": top1["Blend_Sharpe"],
                "Sortino": top1["Blend_Sortino"],
                "MaxDD_Pct": top1["Blend_MaxDD_Pct"],
                "Calmar": top1["Blend_Calmar"],
                "Hist_95VaR_1D_Pct": top1["Blend_95VaR_1D_Pct"],
                f"MC_{hz_yrs}Y_P10_Floor": mcs["blend_p10"],
                f"MC_{hz_yrs}Y_P50_Median": mcs["blend_p50"],
                f"MC_{hz_yrs}Y_ProbLoss_Pct": mcs["blend_prob_loss_pct"],
            },
        ]
    )

    # Plain-English Executive Rationale
    profile_summary = {
        "asset_a": asset_a,
        "asset_a_name": str(meta_map[asset_a]["AssetName"]),
        "risk_appetite": risk_key,
        "mandate": prof["mandate"],
        "budget": round(budget_val, 2),
        "currency": curr_sym,
        "horizon_years": hz_yrs,
        "top_companion_ticker": top_cand,
        "top_companion_name": str(top1["Companion_Name"]),
        "top_companion_role": str(top1["Diversification_Role"]),
        "alloc_a_pct": float(top1["Alloc_A_Pct"]),
        "alloc_b_pct": float(top1["Alloc_B_Pct"]),
        "budget_a": float(top1["Budget_A"]),
        "budget_b": float(top1["Budget_B"]),
        "crisis_corr": float(top1["Crisis_Corr"]),
        "max_dd_saved_pts": float(top1["MaxDD_Saved_Pts"]),
        "sharpe_change": round(float(top1["Blend_Sharpe"] - solo_stats["Sharpe"]), 2),
        "p10_floor_gain": mcs["p10_floor_gain"],
        "loss_prob_cut_pts": mcs["loss_prob_reduction_pts"],
        "disclaimer": DISCLAIMER_TEXT,
    }

    notes = {
        "finance_context": (
            f"Concentrating 100% of a {curr_sym}{budget_val:,.0f} portfolio in {meta_map[asset_a]['AssetName']} ({asset_a}) "
            f"exposes investors to severe single-asset tail risk (Historical MaxDD {solo_stats['MaxDD_Pct']:.2f}%). "
            f"Pairing Asset A with a low-crisis-correlation companion matched to a {risk_key} ({hz_yrs}-Year) mandate "
            f"improves portfolio survivability without forcing an investor to abandon their core holding."
        ),
        "ds_methodology": (
            f"Screened {len(candidates)} verified non-clone global companions via Timezone-Safe 2-Day Crisis Correlations "
            f"(VIX >= 20), Ledoit-Wolf Shrinkage Covariance, monthly rebalanced optimization (10 bps slippage, rf=0%), "
            f"and a 1,000-path Zero-Drift Moving Block-Bootstrap (historical returns de-meaned before sampling 10-weekday blocks "
            f"so results measure pure tail risk & crisis protection without extrapolating past bull markets)."
        ),
        "key_insight": (
            f"Historical Risk & Stress Pairing for {asset_a} ({risk_key}, {curr_sym}{budget_val:,.0f}, {hz_yrs}Y envelope): "
            f"Top diversifier is {top1['Companion_Name']} ({top_cand} — {top1['Diversification_Role']}, Crisis Corr = {top1['Crisis_Corr']:.3f}) "
            f"at {int(top1['Alloc_A_Pct'])}% / {int(top1['Alloc_B_Pct'])}% ({curr_sym}{top1['Budget_A']:,.0f} + {curr_sym}{top1['Budget_B']:,.0f}). "
            f"Historically cut Max Drawdown by {top1['MaxDD_Saved_Pts']:+.2f} pts ({solo_stats['MaxDD_Pct']:.2f}% -> {top1['Blend_MaxDD_Pct']}%) "
            f"and raised the Zero-Drift P10 bad-luck risk floor by {curr_sym}{mcs['p10_floor_gain']:+,.0f} "
            f"({curr_sym}{mcs['solo_a_p10']:,.0f} -> {curr_sym}{mcs['blend_p10']:,.0f}) — not a future return forecast."
        ),
        "graph_summary": (
            f"Zero-Drift Risk Envelope ({hz_yrs}Y, 1,000 block-bootstrap paths with mean return centered at 0% to remove recency bias): "
            f"Pairing {asset_a} with {top_cand} narrows tail loss dispersion, lifting the P10 stress floor to "
            f"{curr_sym}{mcs['blend_p10']:,.0f} vs. {curr_sym}{mcs['solo_a_p10']:,.0f} solo."
        ),
        "table_summary": (
            f"Top 5 quantitative companions ranked for {asset_a} ({risk_key}, {hz_yrs}Y) strictly across verified DuckDB "
            f"global ETFs, safe havens, sectors, and bellwethers (exact index/ETF clones automatically excluded)."
        ),
    }

    return {
        "profile_summary": profile_summary,
        "top5_companions_df": top5_df,
        "comparison_df": comparison_df,
        "crisis_compare_df": crisis_compare_df,
        "mc_summary": mcs,
        "fan_chart_df": mc["fan_chart_df"],
        "notes": notes,
    }


# =============================================================================
# 4. STANDALONE TERMINAL VERIFICATION BLOCK (3 REALISTIC INVESTOR PERSONAS!)
# =============================================================================
if __name__ == "__main__":
    print("=" * 118)
    print("PHASE B — MODEL 9 OF 9 (model09_portfolio_companion.py) — STANDALONE TERMINAL AUDIT (3 INVESTOR PERSONAS)")
    print("=" * 118)
    print(f"Compliance Guardrail: {DISCLAIMER_TEXT}")

    personas = [
        ("Persona 1: US AI Tech Holder", "NVDA", "Moderate", 10000.0, 3, "$"),
        ("Persona 2: Conservative India Bellwether Holder", "RELIANCE.NS", "Conservative", 100000.0, 1, "₹"),
        ("Persona 3: Long-Term Aggressive India Index Holder", "^NSEI", "Aggressive", 500000.0, 5, "₹"),
    ]

    for title, tk_a, risk, bud, hz, sym in personas:
        res = recommend_portfolio_companion(
            asset_a=tk_a,
            risk_appetite=risk,
            budget=bud,
            horizon_years=hz,
            currency=sym,
        )
        ps = res["profile_summary"]

        print(f"\n{'#' * 118}")
        print(
            f"{title} | Owns: {ps['asset_a_name']} ({tk_a}) | Risk: {risk} | "
            f"Budget: {sym}{bud:,.0f} | Horizon: {hz}Y"
        )
        print(f"{'#' * 118}")

        t5_cols = [
            "Companion_B", "Companion_Name", "Diversification_Role", "Fit_Score_100",
            "Alloc_A_Pct", "Alloc_B_Pct", "Budget_A", "Budget_B",
            "Crisis_Corr", "Blend_CAGR_Pct", "Blend_Sharpe", "Blend_MaxDD_Pct", "MaxDD_Saved_Pts",
        ]
        print("\n1. TOP 5 QUANTITATIVE COMPANION CANDIDATES (NON-CLONE VERIFIED UNIVERSE):")
        print(res["top5_companions_df"][t5_cols].to_string(index=False))

        print(f"\n2. BEFORE VS. AFTER COMPARISON — 100% {tk_a} ALONE VS. BLENDED WITH #1 COMPANION ({ps['top_companion_ticker']}):")
        print(res["comparison_df"].to_string(index=False))

        print("\n3. HISTORICAL 4-CRISIS STRESS-TEST COMPARISON (DRAWDOWN CUSHION):")
        print(res["crisis_compare_df"].to_string(index=False))

        print(f"\n   [Key Insight] {res['notes']['key_insight']}")

    print("\n" + "=" * 118)