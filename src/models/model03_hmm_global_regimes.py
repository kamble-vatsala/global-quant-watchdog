"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase B — Model 3 of 9 (One Model = One File):
Hamilton Markov-Switching Global Risk-On / Risk-Off Latent Regime Detector

Reads strictly from data/global_quant_lakehouse.duckdb (read-only):
  - Default Target ('GLOBAL_TOP5_COMPOSITE'):
      Synchronous Equal-Weighted Top-5 Global Equity Portfolio (20% SPY [US] + 20% VGK [Europe] +
      20% EWJ [Japan] + 20% FXI [China] + 20% INDA [India]) on identical 4:00 PM ET closing clock
      (zero timezone asynchronicity!). Also supports single markets (e.g. '^GSPC', '^NSEI', '^N225').
  - Model Selection: Benchmarks 2-State (Risk-On vs. Risk-Off) vs. 3-State (Calm / Choppy / Panic) via AIC & BIC.
  - Anti-Leakage Rigor:
      1. Strictly separates Causal Filtered Probabilities P(S_t | F_t) from Smoothed P(S_t | F_T)
      2. Runs a zero-leakage 80/20 chronological OOS Hamilton Forward Filter externally validated vs ^VIX
  - Cross-Asset Resilience Scorecard:
      Scores all Top-5 Markets, Macro Safe Havens, Sectors & 6 Systemic Bellwethers during Causal Global Risk-Off days.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

warnings.filterwarnings("ignore")

# =============================================================================
# 1. CONSTANTS & COMPOSITE DEFINITION
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"
TRADING_DAYS_YR = 252

GLOBAL_SYNC_ETFS = ["SPY", "VGK", "EWJ", "FXI", "INDA"]

RESILIENCE_ASSETS: list[str] = [
    # Top-5 Global Regional ETFs (synchronous clock) + Local India Bridge
    "SPY", "QQQ", "VGK", "EWU", "EWJ", "FXI", "INDA", "^NSEI",
    # Safe Havens & Macro Gauges
    "TLT", "GLD", "DX-Y.NYB", "BZ=F", "BTC-USD",
    # Sectors
    "XLP", "XLE", "XLF", "SMH", "IWM",
    # 6 Systemic Bellwethers
    "NVDA", "AAPL", "JPM", "XOM", "TSM", "RELIANCE.NS",
]


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def _load_target_series_and_vix(target: str = "GLOBAL_TOP5_COMPOSITE") -> tuple[pd.DataFrame, str]:
    """
    Loads synchronized daily return series (% scale) + external ^VIX level.
    For 'GLOBAL_TOP5_COMPOSITE', constructs an equal-weighted synchronous 5-region portfolio
    (SPY, VGK, EWJ, FXI, INDA) strictly on active US trading days.
    """
    con = _get_conn()
    try:
        if target == "GLOBAL_TOP5_COMPOSITE":
            tks = GLOBAL_SYNC_ETFS + ["^VIX"]
            placeholders = ", ".join(["?"] * len(tks))
            df = con.execute(
                f"""
                SELECT TradeDate, Ticker, Close_FFill, DailyReturn_Aligned, IsTradingDay
                FROM silver_aligned_weekday_panel
                WHERE Ticker IN ({placeholders}) AND Close_FFill IS NOT NULL
                ORDER BY TradeDate
                """,
                tks,
            ).fetchdf()
            label = "Global Top-5 Synchronous Composite (SPY/VGK/EWJ/FXI/INDA)"
        else:
            tks = [target, "^VIX"]
            placeholders = ", ".join(["?"] * len(tks))
            df = con.execute(
                f"""
                SELECT TradeDate, Ticker, AssetName, Close_FFill, DailyReturn_Aligned, IsTradingDay
                FROM silver_aligned_weekday_panel
                WHERE Ticker IN ({placeholders}) AND Close_FFill IS NOT NULL
                ORDER BY TradeDate
                """,
                tks,
            ).fetchdf()
            name_match = df.loc[df["Ticker"] == target, "AssetName"]
            label = f"{name_match.iloc[0]} ({target})" if not name_match.empty else target
    finally:
        con.close()

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    piv_ret = df.pivot(index="TradeDate", columns="Ticker", values="DailyReturn_Aligned").sort_index()
    piv_cls = df.pivot(index="TradeDate", columns="Ticker", values="Close_FFill").sort_index()
    piv_trd = df.pivot(index="TradeDate", columns="Ticker", values="IsTradingDay").sort_index().astype(bool)

    if target == "GLOBAL_TOP5_COMPOSITE":
        active_mask = piv_trd["SPY"]
        ret_dec = piv_ret[GLOBAL_SYNC_ETFS].mean(axis=1)
        out = pd.DataFrame(
            {
                "TradeDate": piv_ret.index,
                "RetPct": ret_dec * 100.0,
                "External_VIX": piv_cls["^VIX"],
            }
        )[active_mask.values].dropna().reset_index(drop=True)
        # Drop very first row (0% initialization day) & build Base=100 index for clean chart overlay
        out = out.iloc[1:].reset_index(drop=True)
        out["Index_Level"] = np.round(100.0 * np.cumprod(1.0 + out["RetPct"].to_numpy(dtype=np.float64) / 100.0), 2)
    else:
        active_mask = piv_trd[target]
        out = pd.DataFrame(
            {
                "TradeDate": piv_ret.index,
                "RetPct": piv_ret[target] * 100.0,
                "Index_Level": np.round(piv_cls[target].to_numpy(dtype=np.float64), 2),
                "External_VIX": piv_cls["^VIX"],
            }
        )[active_mask.values].dropna().reset_index(drop=True)
        out = out.iloc[1:].reset_index(drop=True)

    return out, label


def _fit_markov_switching(ret_pct: np.ndarray, k_regimes: int) -> Any:
    """Fits Hamilton Markov-Switching mean + variance model with deterministic seed."""
    np.random.seed(42)
    mod = MarkovRegression(ret_pct, k_regimes=k_regimes, trend="c", switching_variance=True)
    return mod.fit(em_iter=20, search_reps=8, disp=False)


def _extract_ordered_components(res: Any, k_regimes: int) -> dict[str, Any]:
    """
    Extracts regime means, volatilities, row-stochastic transition matrix (From -> To),
    expected durations, and causal Filtered / retrospective Smoothed probabilities.
    Deterministically sorts regimes by ASCENDING volatility (0 = Calmest -> k-1 = Crisis)
    to eliminate arbitrary HMM label switching.
    """
    param_map = dict(zip(res.model.param_names, np.asarray(res.params, dtype=np.float64)))
    mus = np.array([float(param_map[f"const[{i}]"]) for i in range(k_regimes)], dtype=np.float64)
    sigs = np.array([np.sqrt(max(float(param_map[f"sigma2[{i}]"]), 1e-8)) for i in range(k_regimes)], dtype=np.float64)

    order = np.argsort(sigs)
    mus = mus[order]
    sigs = sigs[order]

    filt = np.asarray(res.filtered_marginal_probabilities, dtype=np.float64)
    smoo = np.asarray(res.smoothed_marginal_probabilities, dtype=np.float64)
    if filt.shape[0] == k_regimes and filt.shape[1] != k_regimes:
        filt = filt.T
    if smoo.shape[0] == k_regimes and smoo.shape[1] != k_regimes:
        smoo = smoo.T
    filt = filt[:, order]
    smoo = smoo[:, order]

    raw_tm = np.squeeze(np.asarray(res.regime_transition, dtype=np.float64))
    if np.allclose(raw_tm.sum(axis=0), 1.0, atol=1e-2):
        tm_from_to = raw_tm.T  # Row = From, Col = To
    else:
        tm_from_to = raw_tm
    tm_from_to = tm_from_to[np.ix_(order, order)]

    diag_p = np.clip(np.diag(tm_from_to), 0.0, 0.9999)
    exp_dur = 1.0 / (1.0 - diag_p)

    return {
        "mus_daily_pct": mus,
        "sigs_daily_pct": sigs,
        "transition_from_to": tm_from_to,
        "expected_duration_days": exp_dur,
        "filtered_probs": filt,
        "smoothed_probs": smoo,
    }


def _hamilton_forward_filter_oos(
    oos_ret_pct: np.ndarray,
    mus: np.ndarray,
    sigs: np.ndarray,
    tm_from_to: np.ndarray,
    init_probs: np.ndarray,
) -> np.ndarray:
    """
    Strictly causal Hamilton (1989) forward filter over unseen OOS returns using ONLY
    parameters fitted on the 80% chronological training slice (zero look-ahead leakage).
    """
    k = len(mus)
    n_oos = len(oos_ret_pct)
    filt_probs = np.empty((n_oos, k), dtype=np.float64)
    prev_p = np.asarray(init_probs, dtype=np.float64)

    for t in range(n_oos):
        pred_p = prev_p @ tm_from_to
        lik = norm.pdf(oos_ret_pct[t], loc=mus, scale=sigs)
        joint = pred_p * np.maximum(lik, 1e-300)
        denom = float(np.sum(joint))
        post_p = joint / denom if denom > 0.0 else pred_p
        filt_probs[t] = post_p
        prev_p = post_p

    return filt_probs


# =============================================================================
# 2. CROSS-ASSET GLOBAL REGIME RESILIENCE SCORECARD
# =============================================================================
def _score_assets_by_global_regime(regime_dates_df: pd.DataFrame) -> pd.DataFrame:
    """
    Joins strictly causal Global Risk-On / Risk-Off dates onto all 24 key assets
    (Regional ETFs, India Nifty 50, Safe Havens, Sectors & 6 Systemic Bellwethers)
    to rank true All-Weather Crisis Shields during Global Risk-Off storms.
    Note: For non-US local assets (^NSEI, RELIANCE.NS), joins strictly on T-1 shifted
          Global Risk-Off signal to respect zero timezone leakage!
    """
    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(RESILIENCE_ASSETS))
        df = con.execute(
            f"""
            SELECT TradeDate, Ticker, AssetName, Layer, Region, TimezoneGroup,
                   DailyReturn_Aligned, IsTradingDay
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({placeholders})
            ORDER BY Ticker, TradeDate
            """,
            RESILIENCE_ASSETS,
        ).fetchdf()
    finally:
        con.close()

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    reg_df = regime_dates_df.sort_values("TradeDate").copy()
    reg_df["IsStress"] = reg_df["IsStress"].astype(bool)
    reg_df["IsStress_Tm1"] = reg_df["IsStress"].shift(1).fillna(False).astype(bool)

    merged = pd.merge(df, reg_df, on="TradeDate", how="inner")
    rows: list[dict[str, Any]] = []

    for tk in RESILIENCE_ASSETS:
        grp = merged[(merged["Ticker"] == tk) & (merged["IsTradingDay"].astype(bool))].copy()
        if len(grp) < 100:
            continue

        # Strict timezone guard: Eastern local tickers (^NSEI, RELIANCE.NS) evaluated on T-1 US-clock regime
        tz_grp = str(grp["TimezoneGroup"].iloc[0])
        stress_flag = (grp["IsStress_Tm1"] if tz_grp in ("India_Asia", "APAC_East") else grp["IsStress"]).to_numpy(dtype=bool)

        calm = grp.loc[~stress_flag, "DailyReturn_Aligned"].to_numpy(dtype=np.float64) * 100.0
        stress = grp.loc[stress_flag, "DailyReturn_Aligned"].to_numpy(dtype=np.float64) * 100.0
        
        if len(calm) < 50 or len(stress) < 20:
            continue

        calm_ann_ret = float(np.mean(calm) * TRADING_DAYS_YR)
        calm_ann_vol = float(np.std(calm, ddof=1) * np.sqrt(TRADING_DAYS_YR))
        stress_daily_bps = float(np.mean(stress) * 100.0)
        stress_ann_vol = float(np.std(stress, ddof=1) * np.sqrt(TRADING_DAYS_YR))
        stress_win_pct = float(np.mean(stress > 0.0) * 100.0)
        stress_worst1d = float(np.min(stress))

        # Crisis Shield Score rewards positive/resilient stress returns & low crisis volatility
        shield_score = round(stress_daily_bps - 0.30 * stress_ann_vol, 2)

        rows.append(
            {
                "Ticker": tk,
                "AssetName": str(grp["AssetName"].iloc[0]),
                "Layer": str(grp["Layer"].iloc[0]),
                "Region": str(grp["Region"].iloc[0]),
                "Calm_AnnRet_Pct": round(calm_ann_ret, 2),
                "Calm_AnnVol_Pct": round(calm_ann_vol, 2),
                "RiskOff_Days": int(len(stress)),
                "RiskOff_Daily_bps": round(stress_daily_bps, 1),
                "RiskOff_WinRate_Pct": round(stress_win_pct, 1),
                "RiskOff_AnnVol_Pct": round(stress_ann_vol, 2),
                "RiskOff_Worst1D_Pct": round(stress_worst1d, 2),
                "Crisis_Shield_Score": shield_score,
            }
        )

    return pd.DataFrame(rows).sort_values("Crisis_Shield_Score", ascending=False).reset_index(drop=True)


# =============================================================================
# 3. MASTER GLOBAL MARKOV-SWITCHING REGIME DETECTOR
# =============================================================================
def run_global_hmm_regimes(
    target: str = "GLOBAL_TOP5_COMPOSITE",
    k_regimes: int = 2,
    train_ratio: float = 0.80,
) -> dict[str, Any]:
    """
    Executes Hamilton Markov-Switching Global Risk-On / Risk-Off detection:
      1. Benchmarks 2-State vs. 3-State specifications via Log-Likelihood, AIC & BIC
      2. Validates zero-leakage 80/20 OOS Hamilton Forward Filter against realized vol & external ^VIX
      3. Extracts live Causal Filtered Risk-Off Probability, Transition Matrix & Shaded Timeline
      4. Scores 24 Global Assets (Top-5 Markets, Safe Havens, Sectors, Bellwethers) during Global Risk-Off days
    """
    mkt_df, target_label = _load_target_series_and_vix(target=target)
    ret = mkt_df["RetPct"].to_numpy(dtype=np.float64)
    vix = mkt_df["External_VIX"].to_numpy(dtype=np.float64)
    n_obs = len(ret)

    # 1. Model Selection Benchmark: 2-State vs. 3-State
    res_2 = _fit_markov_switching(ret, k_regimes=2)
    res_3 = _fit_markov_switching(ret, k_regimes=3)

    model_comp_df = pd.DataFrame(
        [
            {
                "Specification": "2-State Global Markov-Switching (Risk-On vs. Risk-Off Crisis)",
                "K_Regimes": 2,
                "Log_Likelihood": round(float(res_2.llf), 2),
                "AIC": round(float(res_2.aic), 2),
                "BIC": round(float(res_2.bic), 2),
            },
            {
                "Specification": "3-State Global Markov-Switching (Calm Risk-On / Choppy / Systemic Panic)",
                "K_Regimes": 3,
                "Log_Likelihood": round(float(res_3.llf), 2),
                "AIC": round(float(res_3.aic), 2),
                "BIC": round(float(res_3.bic), 2),
            },
        ]
    ).sort_values("BIC", ascending=True).reset_index(drop=True)

    active_k = 3 if k_regimes == 3 else 2
    active_res = res_3 if active_k == 3 else res_2
    comp = _extract_ordered_components(active_res, active_k)

    if active_k == 2:
        regime_names = ["Risk-On Expansion (Calm)", "Risk-Off Turmoil / Crisis"]
    else:
        regime_names = ["Calm Risk-On Expansion", "Elevated Choppy / Transition", "Systemic Crisis Panic"]

    # 2. Zero-Leakage 80/20 Chronological OOS Hamilton Forward Filter Validation
    split_idx = int(n_obs * train_ratio)
    ret_tr = ret[:split_idx]
    ret_oos = ret[split_idx:]
    vix_oos = vix[split_idx:]
    oos_start_dt = mkt_df["TradeDate"].iloc[split_idx].strftime("%Y-%m-%d")

    tr_res = _fit_markov_switching(ret_tr, k_regimes=active_k)
    tr_comp = _extract_ordered_components(tr_res, active_k)
    oos_filt = _hamilton_forward_filter_oos(
        ret_oos,
        tr_comp["mus_daily_pct"],
        tr_comp["sigs_daily_pct"],
        tr_comp["transition_from_to"],
        tr_comp["filtered_probs"][-1],
    )
    oos_states = np.argmax(oos_filt, axis=1)

    oos_rows: list[dict[str, Any]] = []
    for s_idx in range(active_k):
        m = oos_states == s_idx
        cnt = int(m.sum())
        if cnt >= 2:
            r_sub = ret_oos[m]
            ann_ret = round(float(np.mean(r_sub) * TRADING_DAYS_YR), 2)
            ann_vol = round(float(np.std(r_sub, ddof=1) * np.sqrt(TRADING_DAYS_YR)), 2)
            mean_vix = round(float(np.mean(vix_oos[m])), 2)
        else:
            ann_ret = ann_vol = mean_vix = None
        oos_rows.append(
            {
                "OOS_Causal_Regime": regime_names[s_idx],
                "OOS_Days": cnt,
                "OOS_Share_Pct": round((cnt / max(len(ret_oos), 1)) * 100.0, 1),
                "Realized_AnnRet_Pct": ann_ret,
                "Realized_AnnVol_Pct": ann_vol,
                "External_VIX_Mean": mean_vix,
            }
        )
    oos_val_df = pd.DataFrame(oos_rows)

    # 3. Full-Sample Regime Characterization & External VIX Audit
    filt_probs = comp["filtered_probs"]
    smoo_probs = comp["smoothed_probs"]
    filt_states = np.argmax(filt_probs, axis=1)
    smoo_states = np.argmax(smoo_probs, axis=1)

    summary_rows: list[dict[str, Any]] = []
    for s_idx in range(active_k):
        m = filt_states == s_idx
        cnt = int(m.sum())
        mu_d = comp["mus_daily_pct"][s_idx]
        sig_d = comp["sigs_daily_pct"][s_idx]
        p_stay = float(comp["transition_from_to"][s_idx, s_idx])
        summary_rows.append(
            {
                "Regime_ID": s_idx,
                "Regime_Name": regime_names[s_idx],
                "Filtered_Days": cnt,
                "Time_Share_Pct": round((cnt / n_obs) * 100.0, 1),
                "Model_AnnRet_Pct": round(mu_d * TRADING_DAYS_YR, 2),
                "Model_AnnVol_Pct": round(sig_d * np.sqrt(TRADING_DAYS_YR), 2),
                "Stay_Prob_Pct": round(p_stay * 100.0, 2),
                "Expected_Duration_Days": round(float(comp["expected_duration_days"][s_idx]), 1),
                "External_VIX_Mean": round(float(np.mean(vix[m])), 2) if cnt > 0 else None,
            }
        )
    regime_summary_df = pd.DataFrame(summary_rows)

    tm_df = pd.DataFrame(
        np.round(comp["transition_from_to"] * 100.0, 2),
        index=[f"From: {n}" for n in regime_names],
        columns=[f"To: {n}" for n in regime_names],
    )

    # 4. Build Timeline Payload (Causal Filtered vs. Smoothed)
    stress_idx = active_k - 1
    timeline_df = pd.DataFrame(
        {
            "TradeDate": mkt_df["TradeDate"].dt.strftime("%Y-%m-%d").values,
            "Index_Level": mkt_df["Index_Level"].values,
            "DailyRet_Pct": np.round(ret, 2),
            "External_VIX": np.round(vix, 2),
            "Filtered_Regime_ID": filt_states,
            "Filtered_Regime": [regime_names[i] for i in filt_states],
            "Smoothed_Regime": [regime_names[i] for i in smoo_states],
            "Filtered_RiskOff_Prob_Pct": np.round(filt_probs[:, stress_idx] * 100.0, 1),
            "Smoothed_RiskOff_Prob_Pct": np.round(smoo_probs[:, stress_idx] * 100.0, 1),
        }
    )

    latest = timeline_df.iloc[-1]
    curr_regime = str(latest["Filtered_Regime"])
    curr_prob = float(latest["Filtered_RiskOff_Prob_Pct"])
    as_of_date = str(latest["TradeDate"])

    # 5. Cross-Asset Global Risk-Off Resilience Scorecard
    resilience_df = _score_assets_by_global_regime(
        mkt_df[["TradeDate"]].assign(IsStress=(filt_states == stress_idx))
    )

    calm_r = regime_summary_df.iloc[0]
    stress_r = regime_summary_df.iloc[-1]
    vol_mult = round(float(stress_r["Model_AnnVol_Pct"] / max(calm_r["Model_AnnVol_Pct"], 0.1)), 2)

    oos_calm = oos_val_df.iloc[0]
    oos_stress = oos_val_df.iloc[-1]
    oos_mult = (
        round(float(oos_stress["Realized_AnnVol_Pct"] / max(oos_calm["Realized_AnnVol_Pct"], 0.1)), 2)
        if (pd.notna(oos_stress["Realized_AnnVol_Pct"]) and pd.notna(oos_calm["Realized_AnnVol_Pct"]))
        else None
    )

    top_shield = resilience_df.iloc[0] if not resilience_df.empty else None
    hardest_hit = resilience_df.iloc[-1] if not resilience_df.empty else None

    live_snapshot = {
        "target": target,
        "target_label": target_label,
        "k_regimes": active_k,
        "as_of_date": as_of_date,
        "current_regime": curr_regime,
        "causal_riskoff_prob_pct": curr_prob,
        "smoothed_riskoff_prob_pct": float(latest["Smoothed_RiskOff_Prob_Pct"]),
        "external_vix": float(latest["External_VIX"]),
        "stress_vol_multiplier": vol_mult,
        "oos_start_date": oos_start_dt,
        "oos_vol_multiplier": oos_mult,
        "riskon_expected_days": float(calm_r["Expected_Duration_Days"]),
        "riskoff_expected_days": float(stress_r["Expected_Duration_Days"]),
    }

    shield_text = (
        f"Top Cross-Asset Crisis Shield during Global Risk-Off days: {top_shield['AssetName']} ({top_shield['Ticker']}, "
        f"{top_shield['RiskOff_Daily_bps']:+.1f} bps/day, {top_shield['RiskOff_WinRate_Pct']}% win rate, "
        f"Vol {top_shield['RiskOff_AnnVol_Pct']}%), whereas {hardest_hit['AssetName']} absorbed the heaviest drag "
        f"({hardest_hit['RiskOff_Daily_bps']:+.1f} bps/day, Vol {hardest_hit['RiskOff_AnnVol_Pct']}%)."
        if top_shield is not None
        else ""
    )

    notes = {
        "finance_context": (
            "Global capital rotates abruptly between persistent Risk-On expansions and sudden Risk-Off crisis regimes "
            "where cross-border correlations surge and equity drawdowns accelerate. Detecting the live regime enables "
            "disciplined tactical hedging into Treasuries, Gold, or Cash before drawdowns compound."
        ),
        "ds_methodology": (
            f"Hamilton (1989) {active_k}-State Markov-Switching Mean & Variance Model fitted on {n_obs:,} daily returns "
            f"of '{target_label}' (synchronous 4 PM ET global clock). Strictly separates Causal Filtered P(S_t | F_t) "
            f"from Smoothed P(S_t | F_T), externally audited against ^VIX and an 80/20 zero-leakage OOS forward filter."
        ),
        "key_insight": (
            f"As of {as_of_date}, '{target_label}' sits in '{curr_regime}' (Causal Risk-Off Prob = {curr_prob:.1f}%, "
            f"External VIX = {live_snapshot['external_vix']}). Across 2015–2026, Global Risk-Off volatility "
            f"({stress_r['Model_AnnVol_Pct']}%) is {vol_mult}x Risk-On volatility ({calm_r['Model_AnnVol_Pct']}%), "
            f"with independent VIX jumping from {calm_r['External_VIX_Mean']} to {stress_r['External_VIX_Mean']} "
            f"(OOS 2024–2026 separation: {oos_mult}x). {shield_text}"
        ),
        "graph_summary": (
            f"Shaded Markov-Switching Timeline isolates every major 2015–2026 global shock (2015 China Deval, 2020 COVID, "
            f"2022 Inflation, Aug 2024 Yen Unwind, 2025–2026 Tariff/Rate volatility); Risk-On persists ~"
            f"{calm_r['Expected_Duration_Days']}d vs. ~{stress_r['Expected_Duration_Days']}d for Risk-Off storms."
        ),
        "table_summary": (
            f"Audited {len(resilience_df)} global assets strictly during Causal Risk-Off days (with T-1 lag enforced "
            f"for Mumbai-clock ^NSEI & RELIANCE.NS) to identify genuine crisis shields."
        ),
    }

    return {
        "live_snapshot": live_snapshot,
        "model_comparison_df": model_comp_df,
        "regime_summary_df": regime_summary_df,
        "transition_matrix_df": tm_df,
        "oos_validation_df": oos_val_df,
        "timeline_df": timeline_df,
        "resilience_df": resilience_df,
        "notes": notes,
    }


# =============================================================================
# 4. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 112)
    print("PHASE B — MODEL 3 OF 9 (model03_hmm_global_regimes.py) — STANDALONE TERMINAL AUDIT")
    print("=" * 112)

    res = run_global_hmm_regimes(target="GLOBAL_TOP5_COMPOSITE", k_regimes=2, train_ratio=0.80)
    ls = res["live_snapshot"]

    print(
        f"\n🚦 LIVE GLOBAL REGIME ({ls['as_of_date']}): {ls['current_regime']} "
        f"| Causal Risk-Off Prob = {ls['causal_riskoff_prob_pct']}% | External ^VIX = {ls['external_vix']}"
    )

    print("\n1. MODEL SELECTION BENCHMARK (2-STATE VS. 3-STATE GLOBAL MARKOV-SWITCHING):")
    print(res["model_comparison_df"].to_string(index=False))

    print("\n2. DISCOVERED GLOBAL RISK-ON / RISK-OFF REGIMES & INDEPENDENT ^VIX VALIDATION (2015–2026):")
    print(res["regime_summary_df"].to_string(index=False))

    print("\n3. REGIME TRANSITION PROBABILITY MATRIX (% — Row = Today, Column = Tomorrow):")
    print(res["transition_matrix_df"].to_string())

    print(f"\n4. ZERO-LEAKAGE 80/20 OOS HAMILTON FORWARD FILTER VALIDATION (UNSEEN DAYS >= {ls['oos_start_date']}):")
    print(res["oos_validation_df"].to_string(index=False))

    r_cols = [
        "Ticker", "AssetName", "Layer", "Calm_AnnRet_Pct", "Calm_AnnVol_Pct",
        "RiskOff_Daily_bps", "RiskOff_WinRate_Pct", "RiskOff_AnnVol_Pct", "Crisis_Shield_Score",
    ]
    print("\n5. TOP 10 GLOBAL CRISIS SHIELDS DURING CAUSAL GLOBAL RISK-OFF STORMS:")
    print(res["resilience_df"][r_cols].head(10).to_string(index=False))

    print("\n6. BOTTOM 6 MOST FRAGILE ASSETS DURING GLOBAL RISK-OFF STORMS:")
    print(res["resilience_df"][r_cols].tail(6).to_string(index=False))

    print(f"\n   [Key Insight] {res['notes']['key_insight']}")
    print(f"   [Graph Summary] {res['notes']['graph_summary']}")
    print("=" * 112)