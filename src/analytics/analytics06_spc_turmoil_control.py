"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase A — Analytics Module 6 of 7 (One Analytics = One File) [SR 11-7 Round-2 Closure]:
Six Sigma Shewhart I-MR (±3σ) Global Shock Control, Process Capability & Whipsaw DPMO / COPQ Audit

Reads strictly from data/global_quant_lakehouse.duckdb (read-only):
  1. compute_global_spc_scorecard()     : Shewhart I-MR (±3σ LCL/UCL via MR/1.128), Cp/Cpk (±2.0% spec),
                                          Downside Shock DPMO, Six Sigma Level & Live 30D Control Status
  2. detect_synchronized_spc_breaches() : Flags systemic global panic clusters where >= 3 Top-5 markets
                                          breach their own exact -3σ LCL within a 2-day timezone window
                                          (Mean_Global_Ret_Pct excludes non-trading holiday zeros!)
  3. audit_whipsaw_dpmo_and_copq()      : Compares Uncontrolled (10/50 SMA) vs 200D SMA vs Six Sigma
                                          Regime-Filtered (+10D Cooldown) across 7 US-listed Global ETFs
                                          anchored on the INDEPENDENT authoritative NYSE calendar
                                          (`IsExpectedSession`, exact 252d/yr), using rf=0% Arithmetic
                                          Sharpe, All-N Downside-Deviation Sortino, $1-anchored MaxDD,
                                          and a non-tautological <= 20D whipsaw window.
  4. get_market_spc_trace()             : Trailing 252-day Shewhart I-MR chart payload using exact LCL/UCL
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

# =============================================================================
# 1. CONSTANTS & SIX SIGMA PARAMETERS (SR 11-7 ALIGNED WITH MODEL 8)
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

SHEWHART_D2 = 1.128          # Shewhart unbiased constant for Moving Range (n = 2)
SPEC_LIMIT_PCT = 2.0         # Institutional daily return stability corridor: [-2.0%, +2.0%]
SLIPPAGE_BPS = 10.0          # Realistic 10 bps (0.10%) execution slippage per one-way trade
RISK_FREE_ANNUAL = 0.0       # Consistent with 0.0% Cash floor (Option 1 excess-return Sharpe & Sortino)
WHIPSAW_MAX_HOLD_DAYS = 20   # Non-tautological <= 20 trading-day losing round-trip test vs 10D cooldown

CORE_INDICES = ["^GSPC", "^NDX", "^FTSE", "^GDAXI", "^N225", "^HSI", "000001.SS", "^NSEI"]
TRADABLE_GLOBAL_ETFS = ["SPY", "QQQ", "EWU", "VGK", "EWJ", "FXI", "INDA"]


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def _dpmo_to_sigma_level(dpmo: float) -> float:
    """Standard Six Sigma conversion with 1.5σ long-term process shift (capped at 6.00σ)."""
    if dpmo <= 0.0:
        return 6.00
    p_defect = min(max(dpmo / 1_000_000.0, 1e-9), 0.999999)
    sigma = float(stats.norm.isf(p_defect) + 1.5)
    return round(min(max(sigma, 0.0), 6.00), 2)


# =============================================================================
# 2. SHEWHART I-MR (±3σ) GLOBAL CAPABILITY & SHOCK DPMO SCORECARD
# =============================================================================
def compute_global_spc_scorecard(layer: str = "Equity_Index") -> dict[str, Any]:
    """
    Computes descriptive Shewhart I-MR (±3σ) control limits, Process Capability (Cp, Cpk vs ±2.0% lane),
    Downside -3σ Shock DPMO, Sigma Level, and Live 30-Day Control Status strictly on native trading days.
    """
    con = _get_conn()
    try:
        where_clause = "WHERE Layer IN ('Equity_Index', 'Bellwether', 'Sector_ETF')" if layer == "All" else "WHERE Layer = ?"
        params = [] if layer == "All" else [layer]
        df = con.execute(
            f"""
            SELECT Ticker, AssetName, Layer, Region, TradeDate, DailyReturn
            FROM silver_market_daily
            {where_clause}
            ORDER BY Ticker, TradeDate
            """,
            params,
        ).fetchdf()
    finally:
        con.close()

    if df.empty:
        return {"layer": layer, "scorecard_df": pd.DataFrame(), "exact_lcl_map": {}, "notes": {}}

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    rows: list[dict[str, Any]] = []
    exact_lcl_map: dict[str, float] = {}

    for ticker, grp in df.groupby("Ticker", sort=False):
        g = grp.sort_values("TradeDate").dropna(subset=["DailyReturn"]).reset_index(drop=True)
        if len(g) < 60:
            continue

        r_pct = g["DailyReturn"].to_numpy(dtype=np.float64) * 100.0
        n_obs = len(r_pct)

        # Shewhart I-MR estimator: sigma_hat = mean(|r_t - r_{t-1}|) / 1.128
        cl = float(np.mean(r_pct))
        mr = np.abs(np.diff(r_pct))
        mr_bar = float(np.mean(mr))
        sigma_mr = max(mr_bar / SHEWHART_D2, 1e-6)

        lcl = cl - 3.0 * sigma_mr
        ucl = cl + 3.0 * sigma_mr
        exact_lcl_map[str(ticker)] = lcl

        # Process Capability against ±2.0% daily stability corridor (note: Cpk ≈ Cp since daily mean ≈ 0)
        cp = (2.0 * SPEC_LIMIT_PCT) / (6.0 * sigma_mr)
        cpk = min((SPEC_LIMIT_PCT - cl) / (3.0 * sigma_mr), (cl - (-SPEC_LIMIT_PCT)) / (3.0 * sigma_mr))

        # Special-cause 3-sigma breaches using exact unrounded control limits
        neg_breaches = int(np.sum(r_pct < lcl))
        pos_breaches = int(np.sum(r_pct > ucl))
        shock_dpmo = (neg_breaches / n_obs) * 1_000_000.0
        sigma_lvl = _dpmo_to_sigma_level(shock_dpmo)

        # Live 30-day control check
        r_30 = r_pct[-30:]
        recent_neg_30 = int(np.sum(r_30 < lcl))
        latest_ret = float(r_pct[-1])
        latest_z = (latest_ret - cl) / sigma_mr

        if recent_neg_30 >= 2:
            status = f"OUT OF CONTROL ({recent_neg_30} crash breaches/30d)"
        elif recent_neg_30 == 1:
            status = "WATCH (1 crash breach/30d)"
        elif cpk >= 0.90:
            status = "IN CONTROL (High Capability)"
        else:
            status = "IN CONTROL (Elevated Volatility)"

        rows.append(
            {
                "Ticker": ticker,
                "AssetName": str(g["AssetName"].iloc[0]),
                "Region": str(g["Region"].iloc[0]),
                "TradingDays": n_obs,
                "CenterLine_Pct": round(cl, 3),
                "LCL_3Sigma_Pct": round(lcl, 2),
                "UCL_3Sigma_Pct": round(ucl, 2),
                "Cp_2PctLane": round(cp, 2),
                "Cpk_2PctLane": round(cpk, 2),
                "Neg_3Sigma_Shocks": neg_breaches,
                "Pos_3Sigma_Spikes": pos_breaches,
                "Downside_Shock_DPMO": round(shock_dpmo, 1),
                "Sigma_Level": sigma_lvl,
                "Latest_ZScore": round(latest_z, 2),
                "Recent30D_NegBreaches": recent_neg_30,
                "ControlStatus_30D": status,
            }
        )

    sc_df = pd.DataFrame(rows).sort_values(["Cpk_2PctLane", "Downside_Shock_DPMO"], ascending=[False, True]).reset_index(drop=True)
    most_capable = sc_df.iloc[0]
    most_turbulent = sc_df.iloc[-1]
    med_cpk = round(float(sc_df["Cpk_2PctLane"].median()), 2)
    med_dpmo = round(float(sc_df["Downside_Shock_DPMO"].median()), 1)
    alert_cnt = int((sc_df["Recent30D_NegBreaches"] >= 1).sum())

    notes = {
        "finance_context": (
            "Risk committees need an objective boundary separating normal daily market noise from special-cause tail "
            "shocks. Descriptive Shewhart ±3σ control charts flag extreme downside breaks, while Cpk ranks which global "
            "markets stay most consistently inside a ±2.0% daily stability corridor."
        ),
        "ds_methodology": (
            "Uses Shewhart Individuals & Moving Range (I-MR: σ_hat = mean(|r_t - r_{t-1}|) / 1.128) on native exchange trading days. "
            "Disclosure: Control limits are in-sample descriptive historical baselines (not forward causal trading signals). "
            "Because equity returns have fat tails, ±3σ limits trigger more often than under Gaussian manufacturing assumptions, and Cpk ≈ Cp since daily means are near zero."
        ),
        "key_insight": (
            f"Across {len(sc_df)} assets in '{layer}': Median Cpk = {med_cpk} and Median Downside-Shock DPMO = {med_dpmo:,.1f}. "
            f"Most statistically stable market: {most_capable['AssetName']} ({most_capable['Ticker']}, Cpk {most_capable['Cpk_2PctLane']}, "
            f"LCL {most_capable['LCL_3Sigma_Pct']}%, {most_capable['Sigma_Level']}σ). Most turbulent: {most_turbulent['AssetName']} "
            f"(Cpk {most_turbulent['Cpk_2PctLane']}, LCL {most_turbulent['LCL_3Sigma_Pct']}%). Live 30-day alert count: {alert_cnt}/{len(sc_df)}."
        ),
        "table_summary": (
            f"Ranked {len(sc_df)} markets by descriptive Process Capability (Cpk vs ±2.0% daily spec) and Downside -3σ "
            f"Shock DPMO across native trading days (2015–Latest)."
        ),
    }

    return {"layer": layer, "scorecard_df": sc_df, "exact_lcl_map": exact_lcl_map, "notes": notes}


# =============================================================================
# 3. SYNCHRONIZED GLOBAL -3σ CONTAGION BREACH DETECTOR (2-DAY TIMEZONE CLUSTER)
# =============================================================================
def detect_synchronized_spc_breaches(min_markets: int = 3) -> dict[str, Any]:
    """
    Flags systemic global turmoil days where >= min_markets of the 8 Core Global Equity Indices
    breach their exact Shewhart -3σ LCL within a rolling 2-weekday window.
    Mean_Global_Ret_Pct averages strictly across actively trading markets (excludes holiday zeros).
    """
    spc = compute_global_spc_scorecard(layer="Equity_Index")
    lcl_map = spc["exact_lcl_map"]

    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(CORE_INDICES))
        df = con.execute(
            f"""
            SELECT TradeDate, Ticker, DailyReturn_Aligned, IsTradingDay
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({placeholders})
            ORDER BY TradeDate
            """,
            CORE_INDICES,
        ).fetchdf()
    finally:
        con.close()

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    piv_ret = df.pivot(index="TradeDate", columns="Ticker", values="DailyReturn_Aligned").sort_index()[CORE_INDICES] * 100.0
    piv_trd = df.pivot(index="TradeDate", columns="Ticker", values="IsTradingDay").sort_index()[CORE_INDICES].fillna(False).astype(bool)

    breach_mat = pd.DataFrame(False, index=piv_ret.index, columns=CORE_INDICES)
    for tk in CORE_INDICES:
        breach_mat[tk] = piv_trd[tk] & (piv_ret[tk] < lcl_map[tk])

    breach_2d = breach_mat | breach_mat.shift(1, fill_value=False)
    daily_count = breach_mat.sum(axis=1)
    cluster_count = breach_2d.sum(axis=1)

    # Average strictly over actively trading markets (never average in holiday zeros!)
    active_mean_ret = piv_ret.where(piv_trd).mean(axis=1).round(2)

    events = pd.DataFrame(
        {
            "TradeDate": piv_ret.index,
            "SameDay_Breaches": daily_count.values,
            "Sync2D_MarketsBreached": cluster_count.values,
            "Mean_Global_Ret_Pct": active_mean_ret.values,
        }
    )

    breached_lists: list[str] = []
    for dt in piv_ret.index:
        row_b = breach_2d.loc[dt]
        tks = [tk for tk in CORE_INDICES if bool(row_b[tk])]
        breached_lists.append(", ".join(tks))
    events["Markets_In_Breach"] = breached_lists

    sys_days = events[events["Sync2D_MarketsBreached"] >= min_markets].copy()
    sys_days["TradeDate"] = sys_days["TradeDate"].dt.strftime("%Y-%m-%d")

    total_sync_days = int(len(sys_days))
    recent_30_sync = int((events.tail(30)["Sync2D_MarketsBreached"] >= min_markets).sum())
    worst_sync = sys_days.sort_values(["Sync2D_MarketsBreached", "Mean_Global_Ret_Pct"], ascending=[False, True]).head(8).reset_index(drop=True)

    notes = {
        "table_summary": (
            f"Detected {total_sync_days} systemic synchronized global panic days (day-count, not unique event-count) "
            f"where >= {min_markets}/8 Core Global Indices breached their exact Shewhart -3σ LCL within a 2-day "
            f"timezone window (Last 30 weekdays: {recent_30_sync} days; mean return excludes holiday zeros)."
        )
    }

    return {
        "min_markets": min_markets,
        "total_sync_panic_days": total_sync_days,
        "recent_30d_sync_days": recent_30_sync,
        "top_sync_events_df": worst_sync,
        "daily_sync_series_df": events.assign(TradeDate=events["TradeDate"].dt.strftime("%Y-%m-%d")),
        "notes": notes,
    }


# =============================================================================
# 4. TRADING SIGNAL WHIPSAW DPMO & 10 BPS SLIPPAGE COPQ AUDIT
# =============================================================================
def _simulate_causal_signal_audit(
    closes: pd.Series,
    rets: pd.Series,
    vix: pd.Series,
    strategy_name: str,
    slippage_bps: float = SLIPPAGE_BPS,
) -> dict[str, Any]:
    """
    Runs a strictly causal (position_t = raw_signal_{t-1}, Day-0 = Cash) long/cash ETF simulation
    on independent NYSE trading sessions (252d/yr) at 0 bps (gross) AND 10 bps (net) slippage to
    measure non-tautological <= 20D Whipsaw Defects, Round-Trip Whipsaw Rate %, Whipsaw DPMO,
    Arithmetic Sharpe, All-N Downside-Deviation Sortino (rf=0%), and Slippage CAGR Drag (COPQ).
    """
    sma10 = closes.rolling(10, min_periods=10).mean()
    sma50 = closes.rolling(50, min_periods=50).mean()
    sma200 = closes.rolling(200, min_periods=200).mean()

    valid_idx = sma200.dropna().index
    c = closes.loc[valid_idx]
    r = rets.loc[valid_idx].to_numpy(dtype=np.float64)
    v = vix.loc[valid_idx].ffill().to_numpy(dtype=np.float64)
    s10 = sma10.loc[valid_idx].to_numpy(dtype=np.float64)
    s50 = sma50.loc[valid_idx].to_numpy(dtype=np.float64)
    s200 = sma200.loc[valid_idx].to_numpy(dtype=np.float64)
    c_arr = c.to_numpy(dtype=np.float64)
    n = len(r)

    if strategy_name == "1. Uncontrolled Fast SMA (10/50)":
        raw_sig = (s10 > s50).astype(int)
    elif strategy_name == "2. Standard Trend (Price > 200D SMA)":
        raw_sig = (c_arr > s200).astype(int)
    else:
        # 3. Six Sigma Regime-Filtered: 50D>200D trend + VIX Panic Shield (<28) + 10-Day Cooldown Hysteresis
        raw_sig = np.zeros(n, dtype=int)
        state = 1 if (s50[0] > s200[0] and v[0] < 28.0) else 0
        days_in_state = 10
        for i in range(n):
            desired = 1 if (s50[i] > s200[i] and v[i] < 28.0) else 0
            if v[i] >= 32.0:
                desired = 0
                if state != 0:
                    state = 0
                    days_in_state = 0
            elif desired != state and days_in_state >= 10:
                state = desired
                days_in_state = 0
            else:
                days_in_state += 1
            raw_sig[i] = state

    # STRICT ANTI-LEAKAGE: today's return r[t] is earned using position decided at close of t-1 (Day 0 = Cash)
    pos = np.roll(raw_sig, 1)
    pos[0] = 0

    trades = np.abs(np.diff(pos, prepend=0))  # 1 on entry or exit
    cost_rate = slippage_bps / 10000.0

    gross_r = pos * r
    net_r = gross_r - (trades * cost_rate)

    gross_eq = np.cumprod(1.0 + gross_r)
    net_eq = np.cumprod(1.0 + net_r)
    bh_eq = np.cumprod(1.0 + r)

    # Exact NYSE trading-day annualization (exclude Day-0 cash warmup from return stats)
    eval_net = net_r[1:]
    n_eval = len(eval_net)
    years = n_eval / 252.0

    gross_cagr = ((gross_eq[-1] ** (1.0 / years)) - 1.0) * 100.0
    net_cagr = ((net_eq[-1] ** (1.0 / years)) - 1.0) * 100.0
    bh_cagr = ((bh_eq[-1] ** (1.0 / years)) - 1.0) * 100.0

    # Anchor MaxDD at initial 1.0 capital
    net_peak = np.maximum.accumulate(np.concatenate(([1.0], net_eq)))[1:]
    bh_peak = np.maximum.accumulate(np.concatenate(([1.0], bh_eq)))[1:]
    net_dd = float(np.min((net_eq / net_peak) - 1.0) * 100.0)
    bh_dd = float(np.min((bh_eq / bh_peak) - 1.0) * 100.0)

    # SR 11-7 CAPA-02 Parity: Textbook Arithmetic Sharpe & All-N Downside-Deviation Sortino (rf = 0.0%)
    rf_daily = RISK_FREE_ANNUAL / 252.0
    ex_r = eval_net - rf_daily
    ann_arith_excess = float(np.mean(ex_r) * 252.0)
    net_vol = float(np.std(eval_net, ddof=1) * np.sqrt(252.0))
    net_sharpe = ann_arith_excess / max(net_vol, 1e-6)

    downside_diff = np.minimum(ex_r, 0.0)
    down_dev = float(np.sqrt(np.mean(downside_diff ** 2)) * np.sqrt(252.0))
    net_sortino = ann_arith_excess / down_dev if (np.isfinite(down_dev) and down_dev > 1e-6) else 0.0

    # Count exact Round-Trips and Non-Tautological Whipsaw Defects (losing round-trip lasting <= 20 trading days)
    round_trips = 0
    whipsaws = 0
    in_trade = False
    entry_idx = 0
    cum_trade_ret = 1.0

    for i in range(n):
        if pos[i] == 1 and not in_trade:
            in_trade = True
            entry_idx = i
            cum_trade_ret = 1.0 + net_r[i]
        elif pos[i] == 1 and in_trade:
            cum_trade_ret *= (1.0 + net_r[i])
        elif pos[i] == 0 and in_trade:
            cum_trade_ret *= (1.0 + net_r[i])
            hold_days = i - entry_idx
            round_trips += 1
            if hold_days <= WHIPSAW_MAX_HOLD_DAYS and cum_trade_ret < 1.0:
                whipsaws += 1
            in_trade = False

    whipsaw_rt_pct = (whipsaws / round_trips) * 100.0 if round_trips > 0 else 0.0
    whipsaw_dpmo = (whipsaws / max(n_eval, 1)) * 1_000_000.0  # Whipsaws per million evaluated trading days
    copq_cagr_drag_bps = (gross_cagr - net_cagr) * 100.0      # Annualized CAGR drag (bps/yr)
    copq_wealth_drag_pct = (gross_eq[-1] - net_eq[-1]) * 100.0  # Lost % of initial $100 invested

    return {
        "Strategy": strategy_name,
        "Days_Evaluated": n_eval,
        "OneWay_Trades": int(np.sum(trades)),
        "RoundTrips": round_trips,
        "Whipsaw_Defects": whipsaws,
        "Whipsaw_RoundTrip_Pct": round(whipsaw_rt_pct, 1),
        "Whipsaw_DPMO": round(whipsaw_dpmo, 1),
        "Whipsaw_Sigma": _dpmo_to_sigma_level(whipsaw_dpmo),
        "Gross_CAGR_Pct": round(gross_cagr, 2),
        "Net_CAGR_10bps_Pct": round(net_cagr, 2),
        "BuyHold_CAGR_Pct": round(bh_cagr, 2),
        "Slippage_COPQ_bps_yr": round(copq_cagr_drag_bps, 1),
        "Slippage_COPQ_WealthPct": round(copq_wealth_drag_pct, 1),
        "Net_MaxDD_Pct": round(net_dd, 2),
        "BuyHold_MaxDD_Pct": round(bh_dd, 2),
        "Net_Sharpe": round(net_sharpe, 2),
        "Net_Sortino": round(net_sortino, 2),
    }


def audit_whipsaw_dpmo_and_copq(slippage_bps: float = SLIPPAGE_BPS) -> dict[str, Any]:
    """
    Audits Whipsaw Rates and 10 bps Slippage CAGR Drag (COPQ) across all 7 US-listed global ETFs
    (SPY, QQQ, EWU, VGK, EWJ, FXI, INDA) anchored on the INDEPENDENT authoritative NYSE calendar
    (`IsExpectedSession`, exact 252 trading days/yr).
    """
    tickers = TRADABLE_GLOBAL_ETFS + ["^VIX"]
    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(tickers))
        df = con.execute(
            f"""
            SELECT TradeDate, Ticker, Close_FFill, DailyReturn_Aligned, IsTradingDay, IsExpectedSession
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({placeholders})
            ORDER BY TradeDate
            """,
            tickers,
        ).fetchdf()
    finally:
        con.close()

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    piv_cls = df.pivot(index="TradeDate", columns="Ticker", values="Close_FFill").sort_index()
    piv_ret = df.pivot(index="TradeDate", columns="Ticker", values="DailyReturn_Aligned").sort_index()
    piv_trd = df.pivot(index="TradeDate", columns="Ticker", values="IsTradingDay").sort_index().fillna(False).astype(bool)
    piv_exp = df.pivot(index="TradeDate", columns="Ticker", values="IsExpectedSession").sort_index().fillna(False).astype(bool)

    # SR 11-7 CAPA-05 / R-01 Fix: Anchor strictly on INDEPENDENT expected NYSE sessions (not Close.notna()!)
    expected_nyse_idx = piv_exp["SPY"][piv_exp["SPY"]].index
    if len(expected_nyse_idx) == 0:
        raise ValueError("No independent expected NYSE sessions found for SPY in silver_aligned_weekday_panel.")

    piv_cls = piv_cls.loc[expected_nyse_idx]
    piv_ret = piv_ret.loc[expected_nyse_idx]
    piv_trd = piv_trd.loc[expected_nyse_idx]

    for tk in TRADABLE_GLOBAL_ETFS:
        if tk not in piv_ret.columns:
            raise ValueError(f"Missing required ETF '{tk}' for Whipsaw/COPQ audit.")
        cov = float(piv_trd[tk].mean())
        if cov < 0.98:
            raise ValueError(f"Insufficient independent NYSE session coverage for {tk}: {cov:.2%} (< 98%).")

    valid_idx = piv_ret[TRADABLE_GLOBAL_ETFS].dropna(how="any").index
    piv_cls = piv_cls.loc[valid_idx]
    piv_ret = piv_ret.loc[valid_idx]
    vix = piv_cls["^VIX"]

    strategies = [
        "1. Uncontrolled Fast SMA (10/50)",
        "2. Standard Trend (Price > 200D SMA)",
        "3. Six Sigma Regime Filter (50/200 + VIX<28 + 10D Hold)",
    ]

    detail_rows: list[dict[str, Any]] = []
    for tk in TRADABLE_GLOBAL_ETFS:
        for strat in strategies:
            res = _simulate_causal_signal_audit(piv_cls[tk], piv_ret[tk], vix, strat, slippage_bps=slippage_bps)
            res["Ticker"] = tk
            detail_rows.append(res)

    detail_df = pd.DataFrame(detail_rows)

    # Aggregate 7-ETF Portfolio Summary per Strategy
    agg_df = (
        detail_df.groupby("Strategy", as_index=False)
        .agg(
            Total_OneWay_Trades=("OneWay_Trades", "sum"),
            Total_RoundTrips=("RoundTrips", "sum"),
            Total_Whipsaw_Defects=("Whipsaw_Defects", "sum"),
            Avg_Whipsaw_RoundTrip_Pct=("Whipsaw_RoundTrip_Pct", "mean"),
            Avg_Whipsaw_DPMO=("Whipsaw_DPMO", "mean"),
            Avg_Slippage_COPQ_bps_yr=("Slippage_COPQ_bps_yr", "mean"),
            Avg_Net_CAGR_Pct=("Net_CAGR_10bps_Pct", "mean"),
            Avg_BuyHold_CAGR_Pct=("BuyHold_CAGR_Pct", "mean"),
            Avg_Net_MaxDD_Pct=("Net_MaxDD_Pct", "mean"),
            Avg_BuyHold_MaxDD_Pct=("BuyHold_MaxDD_Pct", "mean"),
            Avg_Net_Sharpe=("Net_Sharpe", "mean"),
            Avg_Net_Sortino=("Net_Sortino", "mean"),
        )
    )
    agg_df["Avg_Whipsaw_RoundTrip_Pct"] = agg_df["Avg_Whipsaw_RoundTrip_Pct"].round(1)
    agg_df["Avg_Whipsaw_DPMO"] = agg_df["Avg_Whipsaw_DPMO"].round(1)
    agg_df["Whipsaw_Sigma"] = agg_df["Avg_Whipsaw_DPMO"].apply(_dpmo_to_sigma_level)
    agg_df["Avg_Slippage_COPQ_bps_yr"] = agg_df["Avg_Slippage_COPQ_bps_yr"].round(1)
    agg_df["Avg_Net_CAGR_Pct"] = agg_df["Avg_Net_CAGR_Pct"].round(2)
    agg_df["Avg_BuyHold_CAGR_Pct"] = agg_df["Avg_BuyHold_CAGR_Pct"].round(2)
    agg_df["Avg_Net_MaxDD_Pct"] = agg_df["Avg_Net_MaxDD_Pct"].round(2)
    agg_df["Avg_BuyHold_MaxDD_Pct"] = agg_df["Avg_BuyHold_MaxDD_Pct"].round(2)
    agg_df["Avg_Net_Sharpe"] = agg_df["Avg_Net_Sharpe"].round(2)
    agg_df["Avg_Net_Sortino"] = agg_df["Avg_Net_Sortino"].round(2)

    # Explicit strategy lookup by name (no fragile positional assumption)
    base_row = agg_df[agg_df["Strategy"].str.contains("Standard Trend", case=False)].iloc[0]
    fast_row = agg_df[agg_df["Strategy"].str.contains("Fast SMA", case=False)].iloc[0]
    imp_row = agg_df[agg_df["Strategy"].str.contains("Six Sigma Regime", case=False)].iloc[0]

    copq_cut_bps = round(float(base_row["Avg_Slippage_COPQ_bps_yr"] - imp_row["Avg_Slippage_COPQ_bps_yr"]), 1)
    copq_cut_pct = (copq_cut_bps / max(float(base_row["Avg_Slippage_COPQ_bps_yr"]), 0.1)) * 100.0
    dpmo_cut_pct = (
        ((base_row["Avg_Whipsaw_DPMO"] - imp_row["Avg_Whipsaw_DPMO"]) / max(base_row["Avg_Whipsaw_DPMO"], 1.0)) * 100.0
    )

    notes = {
        "graph_summary": (
            f"Six Sigma Whipsaw & COPQ Proof across 7 US-Listed Global ETFs (independent NYSE 252d/yr calendar, 10 bps "
            f"slippage, non-tautological <= {WHIPSAW_MAX_HOLD_DAYS}D whipsaw test): Upgrading from Standard 200D SMA "
            f"Trend ({base_row['Total_Whipsaw_Defects']}/{base_row['Total_RoundTrips']} whipsaw round-trips, "
            f"{base_row['Avg_Slippage_COPQ_bps_yr']} bps/yr COPQ drag) to Six Sigma Regime Filter cuts Slippage CAGR "
            f"Drag by {copq_cut_pct:.1f}% (-{copq_cut_bps} bps/yr -> {imp_row['Avg_Slippage_COPQ_bps_yr']} bps/yr), "
            f"reduces <= {WHIPSAW_MAX_HOLD_DAYS}D Whipsaw DPMO (per 1M days) by {dpmo_cut_pct:.1f}% "
            f"(vs. Fast 10/50 SMA {fast_row['Avg_Whipsaw_DPMO']:,.1f}), lifts All-N Sortino to {imp_row['Avg_Net_Sortino']}, "
            f"and shrinks Avg MaxDD from {imp_row['Avg_BuyHold_MaxDD_Pct']}% (Buy & Hold) to {imp_row['Avg_Net_MaxDD_Pct']}%."
        ),
        "table_summary": (
            f"Strictly causal (T-1 signal) simulation on independent NYSE trading sessions (rf=0% Arithmetic Sharpe & "
            f"All-N Sortino, $1-anchored MaxDD, {slippage_bps:.0f} bps one-way slippage). Disclosure: Filter thresholds "
            f"(50/200, VIX 28/32, 10D hold) are development-era parameters across 7 correlated ETFs; COPQ is CAGR drag (bps/yr)."
        ),
    }

    return {"summary_df": agg_df, "detail_df": detail_df, "notes": notes}


# =============================================================================
# 5. SINGLE-MARKET SHEWHART I-MR CHART TRACE (FOR TAB 4 PLOTLY DARK CHART)
# =============================================================================
def get_market_spc_trace(ticker: str = "^GSPC", lookback_days: int = 252) -> dict[str, Any]:
    """Returns trailing Shewhart I-MR control chart time-series using exact unrounded breach limits."""
    con = _get_conn()
    try:
        df = con.execute(
            """
            SELECT TradeDate, Ticker, AssetName, DailyReturn
            FROM silver_market_daily
            WHERE Ticker = ? AND DailyReturn IS NOT NULL
            ORDER BY TradeDate
            """,
            [ticker],
        ).fetchdf()
    finally:
        con.close()

    if df.empty or len(df) < 30:
        return {"trace_df": pd.DataFrame(), "limits": {}, "notes": {}}

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    r_pct = df["DailyReturn"].to_numpy(dtype=np.float64) * 100.0
    cl = float(np.mean(r_pct))
    mr = np.abs(np.diff(r_pct, prepend=r_pct[0]))
    sigma_mr = max(float(np.mean(mr[1:])) / SHEWHART_D2, 1e-6)

    # Compare against exact unrounded limits so breach counts match compute_global_spc_scorecard 100%
    lcl_exact = cl - 3.0 * sigma_mr
    ucl_exact = cl + 3.0 * sigma_mr
    lcl = round(lcl_exact, 2)
    ucl = round(ucl_exact, 2)
    cl_r = round(cl, 3)

    df["DailyRet_Pct"] = np.round(r_pct, 2)
    df["MovingRange_Pct"] = np.round(mr, 2)
    df["CL_Pct"] = cl_r
    df["LCL_3Sigma_Pct"] = lcl
    df["UCL_3Sigma_Pct"] = ucl
    df["BreachType"] = np.where(
        r_pct < lcl_exact,
        "Neg_3Sigma_Crash",
        np.where(r_pct > ucl_exact, "Pos_3Sigma_Spike", "In_Control"),
    )

    tail = df.tail(lookback_days).copy()
    tail["TradeDate"] = tail["TradeDate"].dt.strftime("%Y-%m-%d")

    neg_cnt = int((tail["BreachType"] == "Neg_3Sigma_Crash").sum())
    pos_cnt = int((tail["BreachType"] == "Pos_3Sigma_Spike").sum())
    asset_name = str(df["AssetName"].iloc[0])

    limits = {
        "Ticker": ticker,
        "AssetName": asset_name,
        "CL_Pct": cl_r,
        "LCL_3Sigma_Pct": lcl,
        "UCL_3Sigma_Pct": ucl,
        "Lookback_NegBreaches": neg_cnt,
        "Lookback_PosBreaches": pos_cnt,
    }

    notes = {
        "graph_summary": (
            f"Shewhart I-MR Control Chart for {asset_name} ({ticker}) sets descriptive ±3σ limits at [{lcl}%, +{ucl}%] "
            f"(CL = {cl_r:+.3f}%). Over the last {len(tail)} native trading days, the market logged {neg_cnt} special-cause "
            f"downside crash breaches (< LCL) and {pos_cnt} upside volatility spikes (> UCL)."
        )
    }

    out_cols = ["TradeDate", "DailyRet_Pct", "MovingRange_Pct", "CL_Pct", "LCL_3Sigma_Pct", "UCL_3Sigma_Pct", "BreachType"]
    return {"trace_df": tail[out_cols].reset_index(drop=True), "limits": limits, "notes": notes}


# =============================================================================
# 6. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 126)
    print("ANALYTICS MODULE 6 OF 7 (analytics06_spc_turmoil_control.py) [SR 11-7 ROUND-2 CLOSURE] — STANDALONE TERMINAL AUDIT")
    print("=" * 126)

    spc = compute_global_spc_scorecard(layer="Equity_Index")
    cols_s = [
        "Ticker", "Region", "LCL_3Sigma_Pct", "UCL_3Sigma_Pct", "Cp_2PctLane", "Cpk_2PctLane",
        "Neg_3Sigma_Shocks", "Downside_Shock_DPMO", "Sigma_Level", "ControlStatus_30D",
    ]
    print("\n1. TOP-5 GLOBAL EQUITY INDICES — SHEWHART I-MR (±3σ) CAPABILITY & SHOCK DPMO SCORECARD:")
    print(spc["scorecard_df"][cols_s].to_string(index=False))

    whip = audit_whipsaw_dpmo_and_copq(slippage_bps=10.0)
    print("\n2. SIX SIGMA TRADING WHIPSAW (<= 20D) & 10 BPS SLIPPAGE COPQ AUDIT (INDEPENDENT NYSE 252D/YR | ARITH SHARPE & ALL-N SORTINO):")
    w_cols = [
        "Strategy", "Total_OneWay_Trades", "Total_RoundTrips", "Total_Whipsaw_Defects",
        "Avg_Whipsaw_RoundTrip_Pct", "Avg_Whipsaw_DPMO", "Avg_Slippage_COPQ_bps_yr",
        "Avg_Net_CAGR_Pct", "Avg_Net_MaxDD_Pct", "Avg_Net_Sharpe", "Avg_Net_Sortino",
    ]
    print(whip["summary_df"][w_cols].to_string(index=False))
    print(f"\n   [Graph Summary] {whip['notes']['graph_summary']}")
    print("=" * 126)