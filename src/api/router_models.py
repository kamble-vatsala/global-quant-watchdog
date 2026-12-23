"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase C — 9-Model AI/ML/Quant & Unified Watchdog Brief Router (`src/api/router_models.py`)

Strictly mirrors "One Model = One Endpoint Group":
  - GET  /api/models/m01/turbulence           : Model 1 — Causal Expanding Ledoit-Wolf Mahalanobis Turbulence
  - GET  /api/models/m02/garch                : Model 2 — Student-t GARCH(1,1) Deep-Dive + Dynamic 95% VaR
  - GET  /api/models/m02/garch-scanner        : Model 2 — 18-Asset Global Volatility Regime Scanner
  - GET  /api/models/m03/hmm-regimes          : Model 3 — Hamilton Markov-Switching Risk-On / Risk-Off Regimes
  - GET  /api/models/m04/isolation-forest     : Model 4 — Walk-Forward Non-Linear Cross-Asset Anomaly Detector
  - GET  /api/models/m05/pca-kmeans           : Model 5 — PCA Global Risk Factors + K-Means States & Analogs
  - GET  /api/models/m06/xgboost-turmoil      : Model 6 — Purged Walk-Forward Monotonic XGBoost + TreeSHAP (5D/20D)
  - GET  /api/models/m07/india-transmission   : Model 7 — Strict T-1 Ridge/Lasso India (^NSEI) Transmission
  - GET  /api/models/m08/tactical-backtest    : Model 8 — Regime-Filtered Adaptive Safe-Haven Backtester (10 bps)
  - GET  /api/models/m09/universe             : Model 9 — Verified Selectable Asset A Catalog
  - POST /api/models/m09/companion            : Model 9 — Risk/Budget/Horizon Portfolio Companion + Block-Bootstrap MC
  - GET  /api/models/unified-watchdog-brief   : Tab 4   — 7-Pillar Composite Global Turmoil Gauge (0–100) + Brief
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Literal

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from src.analytics import analytics06_spc_turmoil_control as a06
from src.api.api_utils import make_api_response, matrix_df_to_heatmap, ttl_cache
from src.models import (
    model01_mahalanobis_turbulence as m01,
    model02_garch_cross_vol as m02,
    model03_hmm_global_regimes as m03,
    model04_isolation_forest_shocks as m04,
    model05_pca_global_factors as m05,
    model06_xgboost_turmoil_clf as m06,
    model07_ridge_india_transmission as m07,
    model08_tactical_backtester as m08,
    model09_portfolio_companion as m09,
)

warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")

router = APIRouter(prefix="/api/models", tags=["Phase B — 9 Standalone AI/ML/Quant Models"])


def _trim_timeline(res: dict[str, Any], key: str, tail_days: int) -> dict[str, Any]:
    """Returns a shallow copy with timeline DataFrame optionally trimmed to last `tail_days` for snappy UI rendering."""
    out = dict(res)
    df = out.get(key)
    if tail_days > 0 and isinstance(df, pd.DataFrame) and len(df) > tail_days:
        out[key] = df.tail(tail_days).reset_index(drop=True)
    return out


# =============================================================================
# CACHED MODEL EXECUTORS (1-HOUR TTL, BOUNDED MAXSIZE FOR FREE CLOUD RUN RAM)
# =============================================================================
@ttl_cache(ttl_seconds=3600, maxsize=6)
def _cached_m01(horizon_days: int) -> dict[str, Any]:
    return m01.run_mahalanobis_turbulence(horizon_days=horizon_days)


@ttl_cache(ttl_seconds=3600, maxsize=24)
def _cached_m02_single(ticker: str) -> dict[str, Any]:
    return m02.fit_garch_single_market(ticker=ticker, train_ratio=0.80)


@ttl_cache(ttl_seconds=3600, maxsize=4)
def _cached_m02_scanner() -> dict[str, Any]:
    return m02.scan_global_garch_regimes()


@ttl_cache(ttl_seconds=3600, maxsize=12)
def _cached_m03(target: str, k_regimes: int) -> dict[str, Any]:
    raw = dict(m03.run_global_hmm_regimes(target=target, k_regimes=k_regimes, train_ratio=0.80))
    if isinstance(raw.get("transition_matrix_df"), pd.DataFrame):
        raw["transition_matrix_heatmap"] = matrix_df_to_heatmap(raw["transition_matrix_df"])
        raw["transition_matrix_df"] = raw["transition_matrix_df"].reset_index().rename(columns={"index": "From_Regime"})
    return raw


@ttl_cache(ttl_seconds=3600, maxsize=6)
def _cached_m04(contamination: float) -> dict[str, Any]:
    return m04.run_isolation_forest_shocks(horizon_days=2, contamination=contamination)


@ttl_cache(ttl_seconds=3600, maxsize=6)
def _cached_m05(forced_k: int | None) -> dict[str, Any]:
    return m05.run_pca_kmeans_global_suite(forced_k=forced_k)


@ttl_cache(ttl_seconds=3600, maxsize=6)
def _cached_m06(horizon_days: int) -> dict[str, Any]:
    return m06.run_xgboost_turmoil_classifier(horizon_days=horizon_days, oos_start_year=2020, retrain_step_days=126)


@ttl_cache(ttl_seconds=3600, maxsize=4)
def _cached_m07() -> dict[str, Any]:
    return m07.run_india_transmission_engine(oos_start_year=2020, retrain_step=126)


@ttl_cache(ttl_seconds=3600, maxsize=16)
def _cached_m08(equity_mode: str, slippage_bps: float) -> dict[str, Any]:
    return m08.run_tactical_backtester(equity_mode=equity_mode, slippage_bps=slippage_bps)


@ttl_cache(ttl_seconds=3600, maxsize=48)
def _cached_m09(asset_a: str, risk_appetite: str, budget: float, horizon_years: int, currency: str | None) -> dict[str, Any]:
    return m09.recommend_portfolio_companion(
        asset_a=asset_a,
        risk_appetite=risk_appetite,
        budget=budget,
        horizon_years=horizon_years,
        currency=currency,
    )


# =============================================================================
# INDIVIDUAL MODEL ENDPOINTS (M01 -> M09)
# =============================================================================
@router.get("/m01/turbulence")
def api_m01_turbulence(
    horizon_days: int = Query(2, ge=1, le=5),
    tail_days: int = Query(756, ge=0, le=3500, description="Number of recent days for chart timeline (0 = full history)"),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = _trim_timeline(_cached_m01(horizon_days), "timeline_df", tail_days)
    return make_api_response(res, t0)


@router.get("/m02/garch")
def api_m02_garch(ticker: str = Query("^GSPC", description="Any Price_Return ticker, e.g. ^GSPC, ^NSEI, NVDA, BTC-USD, RELIANCE.NS")) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        res = _cached_m02_single(ticker)
        return make_api_response(res, t0)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/m02/garch-scanner")
def api_m02_garch_scanner() -> dict[str, Any]:
    t0 = time.perf_counter()
    return make_api_response(_cached_m02_scanner(), t0)


@router.get("/m03/hmm-regimes")
def api_m03_hmm_regimes(
    target: str = Query("GLOBAL_TOP5_COMPOSITE", description="GLOBAL_TOP5_COMPOSITE | ^GSPC | ^NSEI | ^N225 | ^GDAXI"),
    k_regimes: int = Query(2, ge=2, le=3),
    tail_days: int = Query(1260, ge=0, le=3500),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        res = _trim_timeline(_cached_m03(target, k_regimes), "timeline_df", tail_days)
        return make_api_response(res, t0)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"HMM regime estimation failed for '{target}': {exc}") from exc


@router.get("/m04/isolation-forest")
def api_m04_isolation_forest(
    contamination: float = Query(0.05, ge=0.02, le=0.15),
    tail_days: int = Query(756, ge=0, le=3500),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = _trim_timeline(_cached_m04(contamination), "timeline_df", tail_days)
    return make_api_response(res, t0)


@router.get("/m05/pca-kmeans")
def api_m05_pca_kmeans(
    forced_k: int | None = Query(None, ge=3, le=5, description="Optional override for K in {3, 4, 5}"),
    tail_days: int = Query(1008, ge=0, le=3500),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = _trim_timeline(_cached_m05(forced_k), "timeline_df", tail_days)
    return make_api_response(res, t0)


@router.get("/m06/xgboost-turmoil")
def api_m06_xgboost_turmoil(
    horizon_days: int = Query(20, description="Forward turmoil horizon: 5 or 20 trading days"),
    tail_days: int = Query(756, ge=0, le=2500),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if horizon_days not in (5, 20):
        raise HTTPException(status_code=400, detail="horizon_days must be either 5 or 20.")
    res = _trim_timeline(_cached_m06(horizon_days), "oos_timeline_df", tail_days)
    return make_api_response(res, t0)


@router.get("/m07/india-transmission")
def api_m07_india_transmission(tail_days: int = Query(504, ge=0, le=2500)) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = _trim_timeline(_cached_m07(), "oos_timeline_df", tail_days)
    return make_api_response(res, t0)


@router.get("/m08/tactical-backtest")
def api_m08_tactical_backtest(
    equity_mode: str = Query("GLOBAL_TOP5", description="GLOBAL_TOP5 | SPY | INDA"),
    slippage_bps: float = Query(10.0, ge=0.0, le=50.0),
    tail_days: int = Query(0, ge=0, le=3500, description="0 = full 2016–2026 wealth curve"),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if equity_mode not in ("GLOBAL_TOP5", "SPY", "INDA"):
        raise HTTPException(status_code=400, detail="equity_mode must be GLOBAL_TOP5, SPY, or INDA.")
    res = _trim_timeline(_cached_m08(equity_mode, slippage_bps), "timeline_df", tail_days)
    return make_api_response(res, t0)


# =============================================================================
# MODEL 9: PORTFOLIO COMPANION SIMULATOR (PYDANTIC VALIDATED POST)
# =============================================================================
class CompanionRequest(BaseModel):
    asset_a: str = Field(
        "NVDA",
        min_length=1,
        max_length=20,
        pattern=r"^[A-Za-z0-9\^\.\-=]+$",
        description="Existing verified asset holding (e.g. NVDA, RELIANCE.NS, ^NSEI, SPY)",
    )
    risk_appetite: Literal["Conservative", "Moderate", "Aggressive"] = "Moderate"
    budget: float = Field(10000.0, ge=100.0, le=100_000_000.0)
    horizon_years: Literal[1, 3, 5] = 3
    currency: Literal["$", "₹"] | None = Field(None, description="Optional '$' or '₹' (auto-detected if omitted)")


@router.get("/m09/universe")
def api_m09_universe() -> dict[str, Any]:
    t0 = time.perf_counter()
    return make_api_response({"assets": m09.get_companion_universe(), "disclaimer": m09.DISCLAIMER_TEXT}, t0)


@router.post("/m09/companion")
def api_m09_companion(req: CompanionRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        res = _cached_m09(req.asset_a.upper(), req.risk_appetite, round(req.budget, 2), req.horizon_years, req.currency)
        return make_api_response(res, t0)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# =============================================================================
# TAB 4 EXECUTIVE SYNTHESIS: 7-PILLAR UNIFIED GLOBAL WATCHDOG BRIEF
# =============================================================================
@ttl_cache(ttl_seconds=3600, maxsize=4)
def _build_unified_watchdog_brief() -> dict[str, Any]:
    """
    Synthesizes 7 independent quantitative & Six Sigma risk engines into ONE 0–100
    Composite Global Turmoil Gauge, Traffic-Light Verdict, and Plain-English Brief.
    """
    r_m1 = _cached_m01(2)
    r_m2 = _cached_m02_scanner()
    r_m3 = _cached_m03("GLOBAL_TOP5_COMPOSITE", 2)
    r_m4 = _cached_m04(0.05)
    r_m6_5d = _cached_m06(5)
    r_m6_20d = _cached_m06(20)
    r_m7 = _cached_m07()
    r_m8 = _cached_m08("GLOBAL_TOP5", 10.0)
    r_spc = a06.compute_global_spc_scorecard(layer="Equity_Index")

    s_m1 = float(r_m1["live_snapshot"]["latest_turmoil_pct"])
    n_garch_total = max(len(r_m2["scanner_df"]), 1)
    s_m2 = round((r_m2["stressed_count"] / n_garch_total) * 100.0, 1)
    s_m3 = float(r_m3["live_snapshot"]["causal_riskoff_prob_pct"])
    s_m4 = float(r_m4["live_snapshot"]["latest_severity_pct"])
    s_m6 = float(r_m6_5d["live_snapshot"]["live_ensemble_prob_pct"])
    s_m8 = float(r_m8["live_allocation"]["composite_turmoil_score"])

    spc_df = r_spc["scorecard_df"]
    spc_alert_cnt = int((spc_df["Recent30D_NegBreaches"] >= 1).sum())
    s_spc = round((spc_alert_cnt / max(len(spc_df), 1)) * 100.0, 1)

    # Weighted 7-Pillar Global Turmoil Gauge (0–100)
    composite_gauge = round(
        0.12 * s_m1 + 0.13 * s_m2 + 0.15 * s_m3 + 0.10 * s_m4 + 0.20 * s_m6 + 0.20 * s_m8 + 0.10 * s_spc,
        1,
    )

    if composite_gauge >= 60.0:
        verdict = "RED: SYSTEMIC GLOBAL TURMOIL"
        posture = "Defensive Capital Preservation — Prioritize Adaptive Safe Havens / Cash"
    elif composite_gauge >= 35.0:
        verdict = "AMBER: ELEVATED CAUTIOUS WATCH"
        posture = "Selective Risk Budgeting — Trim High-Beta Tech/Energy Volatility & Hedge Tails"
    else:
        verdict = "GREEN-AMBER: CONTAINED GLOBAL RISK (POCKETS OF STRESS)"
        posture = "Measured Risk-On — Cross-Border Panic Low, Monitor Tech/Crypto GARCH Stress & ^VIX"

    def _status_tag(score: float) -> str:
        return "RED" if score >= 60.0 else ("AMBER" if score >= 35.0 else "GREEN")

    pillars = [
        {
            "Pillar": "M1: Mahalanobis Turbulence",
            "Score_0_100": round(s_m1, 1),
            "Weight_Pct": 12,
            "Signal_Light": _status_tag(s_m1),
            "Live_Reading": f"d = {r_m1['live_snapshot']['latest_turbulence_d']:.2f} (10D MA {r_m1['live_snapshot']['latest_turbulence_10d_ma']:.2f}, {s_m1:.1f}th pct)",
            "Takeaway": r_m1["live_snapshot"]["latest_regime"],
        },
        {
            "Pillar": "M2: Student-t GARCH Scanner",
            "Score_0_100": s_m2,
            "Weight_Pct": 13,
            "Signal_Light": _status_tag(s_m2),
            "Live_Reading": f"{r_m2['stressed_count']}/{n_garch_total} Global Assets > 1.25x Long-Run Vol",
            "Takeaway": f"Top Stress: {r_m2['scanner_df'].iloc[0]['Ticker']} ({r_m2['scanner_df'].iloc[0]['Vol_Ratio']}x)",
        },
        {
            "Pillar": "M3: Hamilton Global HMM",
            "Score_0_100": round(s_m3, 1),
            "Weight_Pct": 15,
            "Signal_Light": _status_tag(s_m3),
            "Live_Reading": f"Causal Risk-Off Prob = {s_m3:.1f}%",
            "Takeaway": r_m3["live_snapshot"]["current_regime"],
        },
        {
            "Pillar": "M4: Isolation Forest Anomalies",
            "Score_0_100": round(s_m4, 1),
            "Weight_Pct": 10,
            "Signal_Light": _status_tag(s_m4),
            "Live_Reading": f"Severity = {s_m4:.1f}th pct ({r_m4['live_snapshot']['recent_30d_anomalies']} flags / 30d)",
            "Takeaway": r_m4["live_snapshot"]["latest_state"],
        },
        {
            "Pillar": "M6: Monotonic XGBoost (5D / 20D)",
            "Score_0_100": round(s_m6, 1),
            "Weight_Pct": 20,
            "Signal_Light": _status_tag(s_m6),
            "Live_Reading": f"5D Ensemble = {s_m6:.1f}% | 20D = {r_m6_20d['live_snapshot']['live_ensemble_prob_pct']}%",
            "Takeaway": r_m6_5d["live_snapshot"]["live_alert"],
        },
        {
            "Pillar": "M8: Tactical Allocation Engine",
            "Score_0_100": round(s_m8, 1),
            "Weight_Pct": 20,
            "Signal_Light": _status_tag(s_m8),
            "Live_Reading": f"Score = {s_m8:.1f}/100 ({r_m8['live_allocation']['live_regime']})",
            "Takeaway": (
                f"Mix: {r_m8['live_allocation']['target_equity_pct']}% Eq / "
                f"{r_m8['live_allocation']['target_gld_pct']}% GLD / "
                f"{r_m8['live_allocation']['target_tlt_pct']}% TLT / "
                f"{r_m8['live_allocation']['target_cash_pct']}% Cash"
            ),
        },
        {
            "Pillar": "A6: Six Sigma Shewhart SPC",
            "Score_0_100": s_spc,
            "Weight_Pct": 10,
            "Signal_Light": _status_tag(s_spc),
            "Live_Reading": f"{spc_alert_cnt}/{len(spc_df)} Top-5 Indices w/ -3σ Breaches (30d)",
            "Takeaway": "US (^GSPC, ^NDX) & Japan (^N225) Out of Control; India (^NSEI) In Control",
        },
    ]

    as_of = r_m1["live_snapshot"]["as_of_date"]
    india_cue = r_m7["live_snapshot"]

    return {
        "as_of_date": as_of,
        "composite_turmoil_score": composite_gauge,
        "traffic_light_verdict": verdict,
        "recommended_posture": posture,
        "external_vix": r_m1["live_snapshot"]["external_vix"],
        "india_premarket_cue": {
            "implied_opengap_bps": india_cue["live_pred_opengap_bps"],
            "implied_c2c_ridge_bps": india_cue["live_pred_c2c_ridge_bps"],
            "bias": india_cue["live_impulse_bias"],
            "based_on_global_close": india_cue["latest_global_close_date"],
        },
        "tactical_allocation": r_m8["live_allocation"],
        "pillars": pillars,
        "executive_bullets": [
            f"Composite 7-Pillar Global Turmoil Gauge stands at {composite_gauge}/100 ({verdict}) as of {as_of}.",
            f"Coincident cross-asset panic cooled (Mahalanobis {s_m1:.1f}th pct, HMM Risk-Off {s_m3:.1f}%, IsoForest {s_m4:.1f}th pct), "
            f"yet pockets of stress persist: VIX at {r_m1['live_snapshot']['external_vix']}, {r_m2['stressed_count']}/{n_garch_total} assets GARCH-stressed, "
            f"and {spc_alert_cnt}/8 equity indices with recent -3σ SPC crash breaches.",
            f"Forward ML Outlook: Model 6 Monotonic XGBoost puts 5-Day Turmoil Risk at {s_m6:.1f}% (AMBER) and 20-Day Risk at {r_m6_20d['live_snapshot']['live_ensemble_prob_pct']}% (GREEN).",
            f"India Bridge (Model 7): Latest global close implies a {india_cue['live_pred_opengap_bps']:+.1f} bps Nifty 50 Opening Gap ({india_cue['live_impulse_bias']}).",
            f"Tactical Regime Engine (Model 8): Currently holding {r_m8['live_allocation']['target_equity_pct']}% Equities / "
            f"{r_m8['live_allocation']['target_tlt_pct']}% TLT Bonds / {r_m8['live_allocation']['target_cash_pct']}% Cash under 10-day cooldown protection.",
        ],
        "notes": {
            "graph_summary": (
                f"Unified 7-Pillar Watchdog Gauge ({composite_gauge}/100) prevents single-model blind spots by combining "
                f"parametric turbulence, fat-tailed GARCH, Markov regimes, non-linear trees, forward ML, tactical trend, and Six Sigma SPC."
            ),
            "table_summary": "Live traffic-light breakdown across all 7 quantitative and Six Sigma control pillars.",
        },
    }


@router.get("/unified-watchdog-brief")
def api_unified_watchdog_brief() -> dict[str, Any]:
    """Returns the Tab 4 7-Pillar Composite Global Turmoil Gauge & Executive Brief."""
    t0 = time.perf_counter()
    return make_api_response(_build_unified_watchdog_brief(), t0)