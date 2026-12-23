"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase C — Analytics Router (`src/api/router_analytics.py`)

Exposes all 7 Standalone Phase A Analytics Modules cleanly via cached REST endpoints:
  - A01: /api/analytics/a01/scorecard, /race, /bubble-animation, /us-23x5
  - A02: /api/analytics/a02/macro-stress, /safe-havens, /shock-sensitivity, /btc-weekend
  - A03: /api/analytics/a03/contagion, /rolling-absorption, /india-profile
  - A04: /api/analytics/a04/granger-spillover, /india-overnight-drivers
  - A05: /api/analytics/a05/crisis-catalog, /crisis-replay, /cross-crisis-matrix
  - A06: /api/analytics/a06/spc-scorecard, /spc-trace, /whipsaw-copq
  - A07: /api/analytics/a07/bellwethers, /live-news
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from src.analytics import (
    analytics01_market_pulse as a01,
    analytics02_macro_drivers as a02,
    analytics03_correlation_contagion as a03,
    analytics04_granger_spillover as a04,
    analytics05_crisis_stress_test as a05,
    analytics06_spc_turmoil_control as a06,
    analytics07_bellwether_drilldown as a07,
)
from src.api.api_utils import make_api_response, matrix_df_to_heatmap, ttl_cache

warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")

router = APIRouter(prefix="/api/analytics", tags=["Phase A — 7 Standalone Analytics"])


def _format_payload_with_heatmaps(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Auto-detects square matrix DataFrames (where index labels == column labels, e.g.
    correlation or Granger spillover matrices) and converts them to Plotly-ready {x, y, z, rows}.
    All other DataFrames are automatically converted to list[dict] by make_api_response().
    """
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, pd.DataFrame) and len(v) > 1 and list(v.index) == list(v.columns):
            out[k] = matrix_df_to_heatmap(v)
        else:
            out[k] = v
    return out


def _parse_tickers_csv(tickers: str | None) -> tuple[str, ...] | None:
    if not tickers:
        return None
    cleaned = [t.strip() for t in tickers.split(",") if t.strip()]
    return tuple(cleaned) if cleaned else None


# =============================================================================
# MODULE 1: GLOBAL MARKET PULSE, NORMALIZED RACE & US 23x5 MICROSTRUCTURE
# =============================================================================
@ttl_cache(ttl_seconds=3600, maxsize=16)
def _cached_a01_scorecard(layer: str, rf_rate: float) -> dict[str, Any]:
    return a01.get_global_scorecard(layer=layer, rf_rate=rf_rate)


@ttl_cache(ttl_seconds=3600, maxsize=48)
def _cached_a01_race(
    tickers_tuple: tuple[str, ...] | None,
    window: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    tks = list(tickers_tuple) if tickers_tuple else None
    return a01.get_normalized_race_series(tickers=tks, window=window, start_date=start_date, end_date=end_date)


@ttl_cache(ttl_seconds=3600, maxsize=8)
def _cached_a01_animation(tickers_tuple: tuple[str, ...] | None) -> dict[str, Any]:
    tks = list(tickers_tuple) if tickers_tuple else None
    return a01.get_risk_return_animation(tickers=tks)


@ttl_cache(ttl_seconds=3600, maxsize=4)
def _cached_a01_23x5() -> dict[str, Any]:
    return a01.get_us_23x5_microstructure()


@router.get("/a01/scorecard")
def api_a01_scorecard(
    layer: str = Query("Equity_Index", description="Equity_Index | Equity_ETF | Macro_Gauge | Sector_ETF | Hedge_ETF | Bellwether | All"),
    rf_rate: float = Query(0.0, ge=0.0, le=0.15, description="Annualized risk-free hurdle (default 0.0 for multi-currency consistency)"),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    return make_api_response(_cached_a01_scorecard(layer, rf_rate), t0)


@router.get("/a01/race")
def api_a01_race(
    tickers: str | None = Query(None, description="Comma-separated tickers, e.g. ^GSPC,^NDX,^FTSE,^N225,^NSEI"),
    window: str = Query("1Y", description="5D | 10D | 1M | 3M | 6M | YTD | 1Y | 3Y | 5Y | ALL"),
    start_date: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="Optional custom EOD start date (YYYY-MM-DD)"),
    end_date: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="Optional custom EOD end date (YYYY-MM-DD)"),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    return make_api_response(_cached_a01_race(_parse_tickers_csv(tickers), window, start_date, end_date), t0)


@router.get("/a01/bubble-animation")
def api_a01_bubble_animation(tickers: str | None = Query(None)) -> dict[str, Any]:
    t0 = time.perf_counter()
    return make_api_response(_cached_a01_animation(_parse_tickers_csv(tickers)), t0)


@router.get("/a01/us-23x5")
def api_a01_us_23x5() -> dict[str, Any]:
    t0 = time.perf_counter()
    return make_api_response(_cached_a01_23x5(), t0)


# =============================================================================
# MODULE 2: 6 MACRO STRESS DRIVERS, SAFE HAVENS & BTC WEEKEND SHOCKS
# =============================================================================
@ttl_cache(ttl_seconds=3600, maxsize=12)
def _cached_a02_macro_bundle(lookback_days: int, shock_threshold: float) -> dict[str, Any]:
    return {
        "stress_dashboard": a02.get_macro_stress_dashboard(lookback_days=lookback_days),
        "safe_havens": a02.audit_safe_haven_effectiveness(),
        "shock_sensitivity": a02.compute_macro_shock_sensitivity(),
        "btc_weekend": a02.analyze_btc_weekend_transmission(shock_threshold=shock_threshold),
    }


@router.get("/a02/macro-bundle")
def api_a02_macro_bundle(
    lookback_days: int = Query(365, ge=60, le=3000),
    shock_threshold: float = Query(0.05, ge=0.01, le=0.15),
) -> dict[str, Any]:
    """Returns all 4 Macro Stress, Safe-Haven Crash Shield, Macro Sensitivity & BTC Weekend modules."""
    t0 = time.perf_counter()
    return make_api_response(_cached_a02_macro_bundle(lookback_days, shock_threshold), t0)


# =============================================================================
# MODULE 3: CORRELATION CONTAGION & KRITZMAN-LI ABSORPTION RATIO
# =============================================================================
@ttl_cache(ttl_seconds=3600, maxsize=16)
def _cached_a03_contagion_bundle(mode: str, vix_threshold: float, window_days: int) -> dict[str, Any]:
    c_reg = _format_payload_with_heatmaps(a03.compute_regime_correlation_contagion(mode=mode, vix_threshold=vix_threshold))
    c_roll = a03.compute_rolling_contagion_and_absorption(window_days=window_days, n_factors=2, mode=mode)
    c_ind = a03.compute_india_contagion_profile(vix_threshold=vix_threshold)
    return {
        "regime_contagion": c_reg,
        "rolling_absorption": c_roll,
        "india_contagion_profile": c_ind,
    }


@router.get("/a03/contagion-bundle")
def api_a03_contagion_bundle(
    mode: str = Query("indices_2d", description="indices_2d | etfs_sync | sectors_hedges"),
    vix_threshold: float = Query(20.0, ge=12.0, le=35.0),
    window_days: int = Query(60, ge=20, le=180),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    return make_api_response(_cached_a03_contagion_bundle(mode, vix_threshold, window_days), t0)


# =============================================================================
# MODULE 4: CLOCK-ALIGNED GRANGER CAUSALITY & GLOBAL SPILLOVER
# =============================================================================
@ttl_cache(ttl_seconds=3600, maxsize=8)
def _cached_a04_spillover_bundle(max_lag: int) -> dict[str, Any]:
    adf_df = a04.audit_stationarity_adf()
    clk = _format_payload_with_heatmaps(a04.compute_clock_aligned_transmission())
    gr = _format_payload_with_heatmaps(a04.compute_granger_spillover_matrix(max_lag=max_lag))
    ind = a04.compute_india_overnight_drivers()
    return {
        "adf_stationarity": adf_df,
        "clock_aligned": clk,
        "granger_multilag": gr,
        "india_overnight_drivers": ind,
    }


@router.get("/a04/spillover-bundle")
def api_a04_spillover_bundle(max_lag: int = Query(3, ge=1, le=5)) -> dict[str, Any]:
    t0 = time.perf_counter()
    return make_api_response(_cached_a04_spillover_bundle(max_lag), t0)


# =============================================================================
# MODULE 5: HISTORICAL GLOBAL CRISIS STRESS-TEST REPLAY (5 SHOCKS)
# =============================================================================
@ttl_cache(ttl_seconds=3600, maxsize=24)
def _cached_a05_replay(crisis_key: str, group: str) -> dict[str, Any]:
    return a05.replay_crisis_event(crisis_key=crisis_key, group=group)


@ttl_cache(ttl_seconds=3600, maxsize=4)
def _cached_a05_matrix() -> dict[str, Any]:
    return {
        "catalog": a05.get_crisis_catalog(),
        "cross_crisis_matrix": a05.build_cross_crisis_matrix(),
    }


@router.get("/a05/crisis-replay")
def api_a05_crisis_replay(
    crisis_key: str = Query("COVID_2020", description="CHINA_DEVAL_2015 | COVID_2020 | RATES_2022 | YEN_UNWIND_2024 | MACRO_SHOCK_2025_26"),
    group: str = Query("Core_Global", description="Core_Global | Sectors | Bellwethers"),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    return make_api_response(_cached_a05_replay(crisis_key, group), t0)


@router.get("/a05/cross-crisis-matrix")
def api_a05_cross_crisis_matrix() -> dict[str, Any]:
    t0 = time.perf_counter()
    return make_api_response(_cached_a05_matrix(), t0)


# =============================================================================
# MODULE 6: SIX SIGMA SHEWHART I-MR (±3σ) SPC & WHIPSAW COPQ AUDIT
# =============================================================================
@ttl_cache(ttl_seconds=3600, maxsize=12)
def _cached_a06_spc_bundle(layer: str, slippage_bps: float) -> dict[str, Any]:
    return {
        "spc_scorecard": a06.compute_global_spc_scorecard(layer=layer),
        "synchronized_breaches": a06.detect_synchronized_spc_breaches(min_markets=3),
        "whipsaw_copq": a06.audit_whipsaw_dpmo_and_copq(slippage_bps=slippage_bps),
    }


@ttl_cache(ttl_seconds=3600, maxsize=32)
def _cached_a06_trace(ticker: str, lookback_days: int) -> dict[str, Any]:
    return a06.get_market_spc_trace(ticker=ticker, lookback_days=lookback_days)


@router.get("/a06/spc-bundle")
def api_a06_spc_bundle(
    layer: str = Query("Equity_Index", description="Equity_Index | Bellwether | Sector_ETF | All"),
    slippage_bps: float = Query(10.0, ge=0.0, le=50.0),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    return make_api_response(_cached_a06_spc_bundle(layer, slippage_bps), t0)


@router.get("/a06/spc-trace")
def api_a06_spc_trace(
    ticker: str = Query("^GSPC"),
    lookback_days: int = Query(252, ge=60, le=1000),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = _cached_a06_trace(ticker, lookback_days)
    if not res.get("limits"):
        raise HTTPException(status_code=404, detail=f"No SPC trace found for ticker '{ticker}'.")
    return make_api_response(res, t0)


# =============================================================================
# MODULE 7: 6-STOCK SYSTEMIC BELLWETHER DRILL-DOWN & LIVE VADER NEWS
# =============================================================================
@ttl_cache(ttl_seconds=3600, maxsize=8)
def _cached_a07_bellwethers(lookback_days: int) -> dict[str, Any]:
    return {
        "scorecard": a07.get_bellwether_scorecard(),
        "macro_betas": a07.compute_bellwether_macro_betas(),
        "race_curves": a07.get_bellwether_race_curves(lookback_days=lookback_days),
    }


@router.get("/a07/bellwethers")
def api_a07_bellwethers(lookback_days: int = Query(365, ge=60, le=3000)) -> dict[str, Any]:
    t0 = time.perf_counter()
    return make_api_response(_cached_a07_bellwethers(lookback_days), t0)


@router.get("/a07/live-news")
def api_a07_live_news(
    tickers: str | None = Query(None, description="Optional comma-separated bellwethers (default: all 6)"),
    max_per_ticker: int = Query(4, ge=1, le=8),
    force_refresh: bool = Query(False),
) -> dict[str, Any]:
    """Uses analytics07's internal 30-minute TTL cache so live headlines stay fresh & < 10 ms warm."""
    t0 = time.perf_counter()
    tk_list = list(_parse_tickers_csv(tickers)) if tickers else None
    res = a07.fetch_bellwether_live_news(tickers=tk_list, max_per_ticker=max_per_ticker, force_refresh=force_refresh)
    return make_api_response(res, t0)