"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase B — Model 8 of 9 (One Model = One File) [SR 11-7 Remediated]:
Regime-Filtered Global Tactical Allocation & Adaptive Safe-Haven Backtester (Net of 10 bps Slippage)

Reads strictly from data/global_quant_lakehouse.duckdb (read-only):
  - Tradable Synchronous 4:00 PM ET ETF Universe (Zero Untradable Spot Indices):
      * Risk-On Global Top-5 Basket (20% daily equal-weight) : SPY (US), VGK (Europe), EWJ (Japan), FXI (China), INDA (India)
      * Adaptive Safe-Haven Shield Candidates                : GLD (Gold ETF), TLT (20Y+ US Treasury ETF), Cash (0.0% floor)
      * Also supports single-market backtesting via `equity_mode` in {'GLOBAL_TOP5', 'SPY', 'INDA'}.
  - SR 11-7 Remediated Accounting & Causality Controls:
      * Expanding Ledoit-Wolf Mahalanobis Turbulence (refit quarterly strictly on history < t, zero leading zero-fill)
      * Strict Day-0 Cash Initialization: applied_weights[0] = [0, 0, 0, 1] (no .bfill() boundary look-ahead);
        Day t >= 1 executes target_weights[t - 1] with realistic initial entry slippage on Day 1.
      * Exact One-Way ETF Slippage: 10 bps charged on every traded ETF buy/sell notional leg (Cash leg = 0 bps).
      * Textbook Arithmetic Sharpe & All-N Downside-Deviation Sortino using rf = 0.0% (consistent with 0.0% Cash floor).
      * Initial-Capital-Anchored Drawdown (includes $100 start peak in full & sub-period slices).
      * Non-Tautological Whipsaw Audit: 10-day cooldown tested against <= 20-day losing reversals, reporting both
        Whipsaw Cycle Rate (%) per defensive round-trip and Whipsaws per Million Evaluated Trading Days.
      * Calendar-Month Safe-Haven Trend Refresh (eliminates i % 21 start-date path dependence).
      * Transparent Disclosure: Rule thresholds reflect development-era research (not an untouched post-2026 holdout).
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
# 1. CONSTANTS & TRADABLE UNIVERSE
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

GLOBAL_TOP5_ETFS = ["SPY", "VGK", "EWJ", "FXI", "INDA"]
HAVEN_ETFS = ["GLD", "TLT"]
CORE_TURB_ASSETS = [
    "^GSPC", "^NDX", "^FTSE", "^GDAXI", "^N225", "^HSI", "000001.SS", "^NSEI",
    "DX-Y.NYB", "GC=F", "BZ=F", "^TNX", "BTC-USD",
]
ALL_NEEDED = list(dict.fromkeys(GLOBAL_TOP5_ETFS + HAVEN_ETFS + CORE_TURB_ASSETS + ["^VIX"]))

# Option 1 (SR 11-7 Accounting Consistency): Cash earns 0.0% floor inside simulation, so rf = 0.0%
# (pure excess return over Cash; avoids distorting 2016–2021 zero-rate history with a static 4.25% rate).
RISK_FREE_ANNUAL = 0.0
DEFAULT_SLIPPAGE_BPS = 10.0

# Non-tautological whipsaw yardstick: 10-day cooldown is genuinely stress-tested against <= 20D (~1 month) losing reversals
WHIPSAW_MAX_HOLD_DAYS = 20

# Dynamic end date (None = runs cleanly through the latest live close in the lakehouse)
CRISIS_WINDOWS: list[tuple[str, str, str | None]] = [
    ("2020 COVID Crash", "2020-02-19", "2020-05-31"),
    ("2022 Inflation & Rates", "2022-01-03", "2022-10-31"),
    ("Aug 2024 Yen Unwind", "2024-07-10", "2024-09-15"),
    ("2025–2026 Macro Regime", "2025-01-02", None),
]


def _get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse not found at {DB_PATH}. Run build_quant_lakehouse.py first.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def _dpmo_to_sigma(dpmo: float) -> float:
    if dpmo <= 0.0:
        return 6.00
    p = min(max(dpmo / 1_000_000.0, 1e-9), 0.999999)
    return round(min(max(float(stats.norm.isf(p) + 1.5), 0.0), 6.00), 2)


# =============================================================================
# 2. STRICTLY CAUSAL SIGNAL ENGINE (ZERO LOOK-AHEAD LEAKAGE)
# =============================================================================
def _assert_etf_session_coverage(
    piv_trd_expected: pd.DataFrame,
    tradable_etfs: list[str],
    min_coverage: float = 0.98,
) -> None:
    """
    SR 11-7 CAPA-04 / R-01 Guard:
    Verifies every tradable ETF has >= min_coverage observed closes across INDEPENDENT
    expected NYSE sessions (not Close.notna()-filtered rows).
    """
    missing_etfs = [tk for tk in tradable_etfs if tk not in piv_trd_expected.columns]
    if missing_etfs:
        raise ValueError(f"Missing required tradable ETFs in DuckDB panel: {missing_etfs}")

    for tk in tradable_etfs:
        cov = float(piv_trd_expected[tk].mean())
        if cov < min_coverage:
            raise ValueError(
                f"Insufficient independent NYSE session coverage for {tk}: {cov:.2%} (< {min_coverage:.0%})"
            )
        
def _build_causal_market_and_signals(
    equity_mode: str = "GLOBAL_TOP5",
    warmup_days: int = 252,
    lw_refit_step: int = 63,
) -> pd.DataFrame:
    """
    Loads active US trading days (synchronous 4:00 PM ET clock) with strict ETF feed coverage
    guards and engineers strictly causal day-t market returns & composite global turmoil scores.
    """
    con = _get_conn()
    try:
        placeholders = ", ".join(["?"] * len(ALL_NEEDED))
        df = con.execute(
            f"""
            SELECT TradeDate, Ticker, Close_FFill, DailyReturn_Aligned, IsTradingDay, IsExpectedSession
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({placeholders})
            ORDER BY TradeDate
            """,
            ALL_NEEDED,
        ).fetchdf()
    finally:
        con.close()

    df["TradeDate"] = pd.to_datetime(df["TradeDate"])
    piv_cls = df.pivot(index="TradeDate", columns="Ticker", values="Close_FFill").sort_index()
    piv_ret = df.pivot(index="TradeDate", columns="Ticker", values="DailyReturn_Aligned").sort_index()
    piv_trd = df.pivot(index="TradeDate", columns="Ticker", values="IsTradingDay").sort_index().fillna(False).astype(bool)
    piv_exp = df.pivot(index="TradeDate", columns="Ticker", values="IsExpectedSession").sort_index().fillna(False).astype(bool)

    # SR 11-7 CAPA-04 / R-01 Fix: Anchor strictly on INDEPENDENT expected NYSE sessions (not Close.notna()!)
    expected_nyse_idx = piv_exp["SPY"][piv_exp["SPY"]].index
    if len(expected_nyse_idx) == 0:
        raise ValueError("No independent expected NYSE sessions found for SPY in silver_aligned_weekday_panel.")

    piv_cls = piv_cls.loc[expected_nyse_idx]
    piv_ret = piv_ret.loc[expected_nyse_idx]
    piv_trd = piv_trd.loc[expected_nyse_idx]

    # Verify >= 98% observed coverage across all 7 tradable ETFs against the independent NYSE calendar
    tradable_etfs = GLOBAL_TOP5_ETFS + HAVEN_ETFS
    _assert_etf_session_coverage(piv_trd, tradable_etfs, min_coverage=0.98)

    # Enforce complete non-null return matrix across all tradable ETFs (no silent missing-feed zero-filling)
    etf_ret_df = piv_ret[tradable_etfs].dropna(how="any")
    valid_etf_idx = etf_ret_df.index
    piv_cls = piv_cls.loc[valid_etf_idx]
    piv_ret = piv_ret.loc[valid_etf_idx]


    # Risk-On Equity Return Series (Daily Equal-Weight Tradable ETF Basket; disclosed in notes)
    if equity_mode == "SPY":
        eq_ret = piv_ret["SPY"]
    elif equity_mode == "INDA":
        eq_ret = piv_ret["INDA"]
    else:
        eq_ret = piv_ret[GLOBAL_TOP5_ETFS].mean(axis=1)

    eq_idx = 100.0 * (1.0 + eq_ret).cumprod()
    spy_ret = piv_ret["SPY"]
    gld_ret = piv_ret["GLD"]
    tlt_ret = piv_ret["TLT"]

    # Safe-Haven Trend Gates (Strictly Causal 100-day SMA -> avoids holding falling bonds during rate shocks)
    gld_sma100 = piv_cls["GLD"].rolling(100, min_periods=80).mean()
    tlt_sma100 = piv_cls["TLT"].rolling(100, min_periods=80).mean()
    gld_uptrend = (piv_cls["GLD"] > gld_sma100).fillna(False).astype(bool)
    tlt_uptrend = (piv_cls["TLT"] > tlt_sma100).fillna(False).astype(bool)

    # Pillar A: Strictly Causal Expanding Ledoit-Wolf Mahalanobis Turbulence (2D moves, refit quarterly on < t)
    turb_feat = pd.DataFrame(index=valid_etf_idx)
    for tk in CORE_TURB_ASSETS:
        if tk == "^TNX":
            turb_feat[tk] = piv_cls[tk] - piv_cls[tk].shift(2)
        else:
            turb_feat[tk] = (piv_cls[tk] / piv_cls[tk].shift(2)) - 1.0

    # Drop leading/incomplete rows instead of silently zero-filling covariance inputs
    valid_turb_mask = turb_feat.notna().all(axis=1).to_numpy(dtype=bool)
    X_t = turb_feat.to_numpy(dtype=np.float64)
    n_all, n_dim = X_t.shape

    d_raw = np.full(n_all, np.nan)
    mu_h = np.zeros(n_dim)
    sd_h = np.ones(n_dim)
    r_inv = np.eye(n_dim)
    has_fit = False

    for i in range(warmup_days, n_all):
        if (not has_fit) or ((i - warmup_days) % lw_refit_step == 0):
            hist_mask = valid_turb_mask[:i]
            hist = X_t[:i][hist_mask]  # strictly < i and strictly finite
            if len(hist) >= 120:
                mu_h = np.mean(hist, axis=0)
                sd_h = np.std(hist, axis=0, ddof=1)
                sd_h = np.where(sd_h < 1e-10, 1.0, sd_h)
                z_h = (hist - mu_h) / sd_h
                r_lw = LedoitWolf(assume_centered=True).fit(z_h).covariance_
                r_inv = np.linalg.pinv(r_lw)
                has_fit = True

        if has_fit and valid_turb_mask[i]:
            z_i = (X_t[i] - mu_h) / sd_h
            d_raw[i] = max(float(z_i @ r_inv @ z_i) / n_dim, 0.0)

    # Causal expanding percentile of 5-day smoothed turbulence (data <= t only)
    d_ma5 = pd.Series(d_raw, index=valid_etf_idx).rolling(5, min_periods=2).mean().to_numpy(dtype=np.float64)
    turb_pct = np.full(n_all, np.nan)
    for i in range(warmup_days + 20, n_all):
        prev_valid = d_ma5[warmup_days:i]
        prev_valid = prev_valid[np.isfinite(prev_valid)]
        if len(prev_valid) >= 20 and np.isfinite(d_ma5[i]):
            turb_pct[i] = float(np.mean(prev_valid <= d_ma5[i]) * 100.0)

    # Pillar B: US VIX Stress Score (0–100, strictly causal)
    vix = piv_cls["^VIX"]
    vix_z252 = (vix - vix.rolling(252, min_periods=120).mean()) / vix.rolling(252, min_periods=120).std(ddof=1).replace(0.0, np.nan)
    vix_score = np.clip(((vix - 14.0) / 18.0) * 100.0, 0.0, 100.0)
    vix_z_score = np.clip((vix_z252 + 0.5) * 35.0, 0.0, 100.0)
    vix_pillar = 0.65 * vix_score + 0.35 * vix_z_score

    # Pillar C: Global Equity Trend & Volatility Stress Score (0–100, strictly causal)
    eq_sma50 = eq_idx.rolling(50, min_periods=40).mean()
    eq_sma200 = eq_idx.rolling(200, min_periods=150).mean()
    eq_vol20 = eq_ret.rolling(20, min_periods=15).std(ddof=1) * np.sqrt(252.0) * 100.0
    below_200 = (eq_idx < eq_sma200).astype(float) * 55.0
    below_50 = (eq_idx < eq_sma50).astype(float) * 20.0
    vol_stress = np.clip(((eq_vol20 - 13.0) / 17.0) * 25.0, 0.0, 25.0)
    trend_pillar = np.clip(below_200 + below_50 + vol_stress, 0.0, 100.0)

    # Composite Global Turmoil Risk Score (0–100, strictly causal at Close of Day t)
    turb_s = pd.Series(turb_pct, index=valid_etf_idx)
    composite_score = (0.35 * turb_s + 0.35 * vix_pillar + 0.30 * trend_pillar).clip(0.0, 100.0)

    panel = pd.DataFrame(
        {
            "TradeDate": valid_etf_idx,
            "Eq_Ret": eq_ret.to_numpy(dtype=np.float64),
            "SPY_Ret": spy_ret.to_numpy(dtype=np.float64),
            "GLD_Ret": gld_ret.to_numpy(dtype=np.float64),
            "TLT_Ret": tlt_ret.to_numpy(dtype=np.float64),
            "VIX": vix.to_numpy(dtype=np.float64),
            "Turb_Pct": turb_s.to_numpy(dtype=np.float64),
            "Trend_Stress": trend_pillar.to_numpy(dtype=np.float64),
            "Composite_Turmoil_Score": composite_score.to_numpy(dtype=np.float64),
            "GLD_Uptrend": gld_uptrend.to_numpy(dtype=bool),
            "TLT_Uptrend": tlt_uptrend.to_numpy(dtype=bool),
        }
    ).dropna(subset=["Composite_Turmoil_Score", "VIX", "Turb_Pct"]).reset_index(drop=True)

    return panel


# =============================================================================
# 3. PORTFOLIO ALLOCATION GENERATORS & EXACT ONE-WAY SLIPPAGE SIMULATOR
# =============================================================================
def _generate_strategy_target_weights(panel: pd.DataFrame) -> dict[str, Any]:
    """
    Generates strictly causal end-of-day target weights [w_Eq, w_GLD, w_TLT, w_Cash]
    for all benchmark & tactical strategies (summing to 1.00 every day).
    Strict T-1 execution lag + Day-0 Cash initialization are enforced in `_simulate_portfolio()`.
    """
    n = len(panel)
    dates = pd.to_datetime(panel["TradeDate"])
    months = dates.dt.month.to_numpy()
    vix = panel["VIX"].to_numpy(dtype=np.float64)
    turb = panel["Turb_Pct"].to_numpy(dtype=np.float64)
    comp = panel["Composite_Turmoil_Score"].to_numpy(dtype=np.float64)
    gld_up = panel["GLD_Uptrend"].to_numpy(dtype=bool)
    tlt_up = panel["TLT_Uptrend"].to_numpy(dtype=bool)

    def _df_w(arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(arr, columns=["w_Eq", "w_GLD", "w_TLT", "w_Cash"])

    # 1. Buy & Hold Global Top-5 Equities (100% Eq)
    w_bh_eq = np.zeros((n, 4))
    w_bh_eq[:, 0] = 1.0

    # 2. Static 60/40 Portfolio (60% Global Top-5 + 40% TLT Bonds, rebalanced first trading day of month)
    w_6040 = np.zeros((n, 4))
    w_6040[:, 0] = 0.60
    w_6040[:, 2] = 0.40

    # 3. Naive Uncontrolled VIX > 20 -> Cash Switch (Zero Cooldown — exposes Whipsaw COPQ)
    w_naive = np.zeros((n, 4))
    for i in range(n):
        if vix[i] < 20.0:
            w_naive[i, 0] = 1.0
        else:
            w_naive[i, 3] = 1.0

    # Shared Six Sigma Regime State Machine with 10-Day Cooldown Hysteresis + Emergency Crash Override
    # State 0 = GREEN (100% Eq), State 1 = AMBER (50% Eq / 50% Shield), State 2 = RED (0% Eq / 100% Shield)
    states = np.zeros(n, dtype=int)
    curr_state = 0 if comp[0] < 52.0 else (1 if comp[0] < 72.0 else 2)
    days_held = 10

    for i in range(n):
        c_val = comp[i]
        # Asymmetric Schmitt-trigger thresholds prevent noisy hovering around a single boundary
        if curr_state == 0:
            desired = 2 if (c_val >= 72.0 or vix[i] >= 30.0) else (1 if c_val >= 54.0 else 0)
        elif curr_state == 1:
            desired = 2 if (c_val >= 72.0 or vix[i] >= 30.0) else (0 if c_val <= 44.0 else 1)
        else:
            desired = 0 if c_val <= 42.0 else (1 if c_val <= 60.0 else 2)

        emergency_crash = (vix[i] >= 32.0) or (turb[i] >= 97.0)
        if emergency_crash and curr_state != 2:
            curr_state = 2
            days_held = 0
        elif desired != curr_state and days_held >= 10:
            curr_state = desired
            days_held = 0
        else:
            days_held += 1
        states[i] = curr_state

    # 4. Regime-Filtered + 10D Cooldown -> Pure Cash Shield
    w_cash_shield = np.zeros((n, 4))
    for i in range(n):
        eq_alloc = 1.0 if states[i] == 0 else (0.50 if states[i] == 1 else 0.0)
        w_cash_shield[i, 0] = eq_alloc
        w_cash_shield[i, 3] = 1.0 - eq_alloc

    # 5. Flagship: Regime-Filtered + 10D Cooldown -> Adaptive Trend-Gated Safe Havens (GLD / TLT / Cash)
    #    Refreshes safe-haven trend split strictly on regime change OR calendar month change (zero start-date path dependence).
    w_adaptive = np.zeros((n, 4))
    prev_def_split = (0.0, 0.0, 1.0)
    for i in range(n):
        st = states[i]
        eq_alloc = 1.0 if st == 0 else (0.50 if st == 1 else 0.0)
        def_alloc = 1.0 - eq_alloc

        if def_alloc <= 0.0:
            w_adaptive[i, 0] = 1.0
        else:
            regime_changed = (i == 0) or (states[i] != states[i - 1])
            month_changed = (i > 0) and (months[i] != months[i - 1])
            if regime_changed or month_changed:
                if gld_up[i] and tlt_up[i]:
                    prev_def_split = (0.50, 0.50, 0.00)  # Deflation panic (both Gold & Bonds rallying)
                elif gld_up[i] and not tlt_up[i]:
                    prev_def_split = (0.60, 0.00, 0.40)  # Inflation / rate-hike shock (avoid falling TLT)
                elif (not gld_up[i]) and tlt_up[i]:
                    prev_def_split = (0.00, 0.60, 0.40)  # Disinflation bond bid
                else:
                    prev_def_split = (0.00, 0.00, 1.00)  # Cash-is-king liquidity squeeze

            w_adaptive[i, 0] = eq_alloc
            w_adaptive[i, 1] = def_alloc * prev_def_split[0]
            w_adaptive[i, 2] = def_alloc * prev_def_split[1]
            w_adaptive[i, 3] = def_alloc * prev_def_split[2]

    return {
        "weights_map": {
            "1. Buy & Hold: Global Top-5 Equities": (_df_w(w_bh_eq), False),
            "2. Static 60/40 (Global Top-5 / TLT Bonds)": (_df_w(w_6040), True),
            "3. Naive VIX>20 -> Cash (Uncontrolled)": (_df_w(w_naive), False),
            "4. Six Sigma Regime + Cooldown -> Cash": (_df_w(w_cash_shield), False),
            "5. Flagship: Regime + Adaptive Safe Havens (GLD/TLT/Cash)": (_df_w(w_adaptive), False),
        },
        "regime_states": states,
        "dates": dates,
    }


def _simulate_portfolio(
    panel: pd.DataFrame,
    target_w_df: pd.DataFrame,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    monthly_rebal_only: bool = False,
    use_spy_only: bool = False,
) -> dict[str, Any]:
    """
    Executes exact daily portfolio simulation with:
      - STRICT Day-0 Cash initialization (NO .bfill() boundary look-ahead!)
      - STRICT T-1 execution lag on all days t >= 1 (applied_w[t] decided at close of t-1)
      - Realistic initial entry slippage on Day 1 + exact one-way ETF notional slippage on every trade
      - Textbook Arithmetic Sharpe, All-N Downside-Deviation Sortino (rf = 0.0%), and $100-anchored MaxDD
      - Non-tautological <= 20-day Whipsaw Audit (both cycle rate % and per-million-days DPMO)
    """
    n = len(panel)
    eq_r = panel["SPY_Ret"].to_numpy(dtype=np.float64) if use_spy_only else panel["Eq_Ret"].to_numpy(dtype=np.float64)
    gld_r = panel["GLD_Ret"].to_numpy(dtype=np.float64)
    tlt_r = panel["TLT_Ret"].to_numpy(dtype=np.float64)
    cash_r = np.zeros(n, dtype=np.float64)
    R = np.column_stack([eq_r, gld_r, tlt_r, cash_r])

    # STRICT ANTI-LEAKAGE: Day 0 starts in 100% Cash (zero look-ahead!); Day t >= 1 uses target_w[t - 1]
    W_tgt = target_w_df.shift(1).to_numpy(dtype=np.float64, copy=True)
    W_tgt[0] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    dates = pd.to_datetime(panel["TradeDate"])
    months = dates.dt.month.to_numpy()

    cost_rate = slippage_bps / 10000.0
    gross_rets = np.zeros(n, dtype=np.float64)
    net_rets = np.zeros(n, dtype=np.float64)
    etf_traded_notional = np.zeros(n, dtype=np.float64)  # Sum of |delta w| on ETF legs (0,1,2) for slippage
    one_way_turnover = np.zeros(n, dtype=np.float64)     # Conventional one-way portfolio turnover = 0.5 * sum(|delta w|)
    eq_weight_hist = np.zeros(n, dtype=np.float64)

    curr_w = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    rebal_events = 0

    for i in range(n):
        des_w = W_tgt[i]
        should_rebal = False
        if i == 0:
            should_rebal = False  # Day 0 sits cleanly in Cash until Day 0 close signal is observed
        elif i == 1:
            should_rebal = True   # Deploy initial capital on Day 1 using Day 0 close signal (pays initial entry cost)
        elif monthly_rebal_only:
            should_rebal = months[i] != months[i - 1]
        else:
            prev_des = W_tgt[i - 1]
            if np.max(np.abs(des_w - prev_des)) > 0.01:
                should_rebal = True

        traded_etf = 0.0
        ow_turn = 0.0
        if should_rebal:
            # Exact one-way slippage charged ONLY on traded ETF legs (Eq, GLD, TLT; Cash leg = 0 bps)
            traded_etf = float(np.sum(np.abs(des_w[:3] - curr_w[:3])))
            ow_turn = 0.5 * float(np.sum(np.abs(des_w - curr_w)))
            curr_w = des_w.copy()
            if traded_etf > 0.02:
                rebal_events += 1

        eq_weight_hist[i] = curr_w[0]
        etf_traded_notional[i] = traded_etf
        one_way_turnover[i] = ow_turn

        g_r = float(np.dot(curr_w, R[i]))
        tx_cost = traded_etf * cost_rate
        n_r = g_r - tx_cost

        gross_rets[i] = g_r
        net_rets[i] = n_r

        # Update drifted end-of-day weights accurately
        grown = curr_w * (1.0 + R[i])
        tot = float(np.sum(grown))
        curr_w = grown / tot if tot > 1e-10 else des_w.copy()

    gross_curve = 100.0 * np.cumprod(1.0 + gross_rets)
    net_curve = 100.0 * np.cumprod(1.0 + net_rets)

    # SR 11-7 Fix: Anchor running peak at initial $100.0 capital so Day-1 losses are never masked
    wealth_with_start = np.concatenate(([100.0], net_curve))
    running_peak_full = np.maximum.accumulate(wealth_with_start)
    dd_curve = ((net_curve / running_peak_full[1:]) - 1.0) * 100.0

    # Non-Tautological Whipsaw Audit (<= 20 trading days vs 10-day cooldown)
    # Counts defensive de-risking cycles where re-entering within <= 20 trading days underperformed holding Equity
    defensive_cycles = 0
    whipsaws = 0
    in_defensive = False
    exit_idx = 0
    for i in range(2, n):  # Start at i=2 to ignore initial Day-1 cash-to-equity deployment
        if (eq_weight_hist[i] < eq_weight_hist[i - 1] - 0.10) and not in_defensive:
            in_defensive = True
            exit_idx = i
        elif (eq_weight_hist[i] > eq_weight_hist[i - 1] + 0.10) and in_defensive:
            defensive_cycles += 1
            hold_len = i - exit_idx
            strat_seg = float(np.prod(1.0 + net_rets[exit_idx : i + 1]) - 1.0)
            eq_seg = float(np.prod(1.0 + eq_r[exit_idx : i + 1]) - 1.0)
            if hold_len <= WHIPSAW_MAX_HOLD_DAYS and strat_seg < eq_seg:
                whipsaws += 1
            in_defensive = False

    # Evaluate active performance over invested days (exclude Day-0 cash warmup from return stats)
    eval_gross = gross_rets[1:]
    eval_net = net_rets[1:]
    n_eval = len(eval_net)
    years = n_eval / 252.0

    gross_cagr = ((gross_curve[-1] / 100.0) ** (1.0 / years) - 1.0) * 100.0
    net_cagr = ((net_curve[-1] / 100.0) ** (1.0 / years) - 1.0) * 100.0

    # Textbook Arithmetic Sharpe (excess daily return over rf_daily = 0.0)
    rf_daily = RISK_FREE_ANNUAL / 252.0
    ex_r = eval_net - rf_daily
    ann_arith_excess = float(np.mean(ex_r) * 252.0)
    ann_vol_dec = float(np.std(eval_net, ddof=1) * np.sqrt(252.0))
    ann_vol = ann_vol_dec * 100.0
    sharpe = ann_arith_excess / max(ann_vol_dec, 1e-6)

    # Textbook All-N Downside-Deviation Sortino (MAR = rf_daily = 0.0 across ALL N days)
    downside_diff = np.minimum(ex_r, 0.0)
    down_dev = float(np.sqrt(np.mean(downside_diff ** 2)) * np.sqrt(252.0))
    sortino = ann_arith_excess / down_dev if (np.isfinite(down_dev) and down_dev > 1e-6) else 0.0

    max_dd = float(np.min(dd_curve))
    calmar = net_cagr / abs(max_dd) if max_dd < -0.5 else 0.0
    whipsaw_dpmo = (whipsaws / max(n_eval, 1)) * 1_000_000.0
    whipsaw_cycle_pct = (whipsaws / defensive_cycles) * 100.0 if defensive_cycles > 0 else 0.0
    copq_bps_yr = (gross_cagr - net_cagr) * 100.0  # Annualized CAGR drag in bps/yr
    ann_turnover_pct = (float(np.sum(one_way_turnover[1:])) / years) * 100.0

    metrics = {
        "Gross_CAGR_Pct": round(gross_cagr, 2),
        "Net_CAGR_Pct": round(net_cagr, 2),
        "Slippage_COPQ_bps_yr": round(copq_bps_yr, 1),
        "AnnVol_Pct": round(ann_vol, 2),
        "Net_Sharpe": round(sharpe, 2),
        "Net_Sortino": round(sortino, 2),
        "MaxDD_Pct": round(max_dd, 2),
        "Calmar": round(calmar, 2),
        "Rebal_Trades": rebal_events,
        "Ann_Turnover_Pct": round(ann_turnover_pct, 1),
        "Defensive_Cycles": defensive_cycles,
        "Whipsaw_Defects": whipsaws,
        "Whipsaw_Cycle_Pct": round(whipsaw_cycle_pct, 1),
        "Whipsaw_DPMO": round(whipsaw_dpmo, 1),
        "Whipsaw_Sigma": _dpmo_to_sigma(whipsaw_dpmo),
        "Avg_Equity_Alloc_Pct": round(float(np.mean(eq_weight_hist[1:]) * 100.0), 1),
        "End_Wealth_100": round(float(net_curve[-1]), 1),
    }

    return {
        "metrics": metrics,
        "net_rets": net_rets,
        "net_curve": net_curve,
        "dd_curve": dd_curve,
        "eq_weight_hist": eq_weight_hist,
    }


def _slice_period_metrics(
    dates: pd.Series,
    net_rets: np.ndarray,
    start_str: str,
    end_str: str | None = None,
) -> dict[str, float]:
    """
    Computes Total Return, CAGR (only when >= 0.5 yrs), Arithmetic Sharpe (rf = 0%),
    Starting-Capital-Anchored MaxDD, and Calmar strictly inside [start_str, end_str].
    """
    mask = dates >= pd.Timestamp(start_str)
    if end_str is not None:
        mask = mask & (dates <= pd.Timestamp(end_str))
    r = net_rets[mask.to_numpy(dtype=bool)]
    if len(r) < 10:
        return {"Ret_Pct": np.nan, "CAGR_Pct": np.nan, "MaxDD_Pct": np.nan, "Sharpe": np.nan, "Calmar": np.nan}

    eq = np.cumprod(1.0 + r)
    tot_ret = (eq[-1] - 1.0) * 100.0
    yrs = len(r) / 252.0
    cagr = ((eq[-1] ** (1.0 / yrs)) - 1.0) * 100.0 if yrs >= 0.5 else np.nan

    # Anchor running peak at initial 1.0 sub-period capital
    eq_with_start = np.concatenate(([1.0], eq))
    running_peak = np.maximum.accumulate(eq_with_start)
    dd = float(np.min((eq / running_peak[1:]) - 1.0) * 100.0)

    rf_daily = RISK_FREE_ANNUAL / 252.0
    ex_r = r - rf_daily
    ann_arith_excess = float(np.mean(ex_r) * 252.0)
    vol = float(np.std(r, ddof=1) * np.sqrt(252.0))
    sharpe = ann_arith_excess / max(vol, 1e-6)
    calmar = (cagr / abs(dd)) if (np.isfinite(cagr) and dd < -0.5) else np.nan

    return {
        "Ret_Pct": round(tot_ret, 2),
        "CAGR_Pct": round(cagr, 2) if np.isfinite(cagr) else np.nan,
        "MaxDD_Pct": round(dd, 2),
        "Sharpe": round(sharpe, 2),
        "Calmar": round(calmar, 2) if np.isfinite(calmar) else np.nan,
    }


# =============================================================================
# 4. MASTER MODEL 8 TACTICAL BACKTESTER RUNNER
# =============================================================================
def run_tactical_backtester(
    equity_mode: str = "GLOBAL_TOP5",
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
) -> dict[str, Any]:
    """
    Executes full 6-Strategy Global Tactical Allocation Backtest net of `slippage_bps`
    across 2016–Latest + Recent High-Rate Regime (2022–Latest), Slippage Stress-Test (0–50 bps),
    4-Crisis Survival Audit, and Live Target Allocation Weights.
    """
    panel = _build_causal_market_and_signals(equity_mode=equity_mode)
    gen = _generate_strategy_target_weights(panel)
    w_map = gen["weights_map"]
    states = gen["regime_states"]
    dates = panel["TradeDate"]

    # Add US SPY Buy & Hold reference alongside the 5 strategies
    spy_w = pd.DataFrame(
        np.column_stack([np.ones(len(panel)), np.zeros((len(panel), 3))]),
        columns=["w_Eq", "w_GLD", "w_TLT", "w_Cash"],
    )

    run_specs: list[tuple[str, pd.DataFrame, bool, bool]] = []
    for name, (w_df, m_only) in w_map.items():
        run_specs.append((name, w_df, m_only, False))
    run_specs.insert(1, ("1B. Reference: US S&P 500 Buy & Hold (SPY)", spy_w, False, True))

    full_rows: list[dict[str, Any]] = []
    oos22_rows: list[dict[str, Any]] = []
    crisis_rows: list[dict[str, Any]] = []
    sim_cache: dict[str, dict[str, Any]] = {}

    for name, w_df, m_only, is_spy_ref in run_specs:
        sim = _simulate_portfolio(
            panel,
            w_df,
            slippage_bps=slippage_bps,
            monthly_rebal_only=m_only,
            use_spy_only=is_spy_ref,
        )
        sim_cache[name] = sim

        r_full = {"Strategy": name, **sim["metrics"]}
        full_rows.append(r_full)

        # Recent High-Rate / Multi-Shock Sub-Period (2022–Latest; dev-era backtest sub-period)
        m22 = _slice_period_metrics(dates, sim["net_rets"], "2022-01-03", None)
        oos22_rows.append(
            {
                "Strategy": name,
                "CAGR_2022_26_Pct": m22["CAGR_Pct"],
                "MaxDD_2022_26_Pct": m22["MaxDD_Pct"],
                "Sharpe_2022_26": m22["Sharpe"],
                "Calmar_2022_26": m22["Calmar"],
            }
        )

        # Crisis-by-Crisis Peak-to-Trough Drawdown Survival Audit
        c_row: dict[str, Any] = {"Strategy": name}
        for c_lbl, c_s, c_e in CRISIS_WINDOWS:
            cm = _slice_period_metrics(dates, sim["net_rets"], c_s, c_e)
            c_row[f"{c_lbl}_DD"] = cm["MaxDD_Pct"]
        crisis_rows.append(c_row)

    leaderboard_df = pd.DataFrame(full_rows)
    recent_oos_df = pd.DataFrame(oos22_rows)
    crisis_survival_df = pd.DataFrame(crisis_rows)

    # Execution Slippage Stress-Test on Flagship Strategy (0, 10, 25, 50 bps)
    flagship_name = "5. Flagship: Regime + Adaptive Safe Havens (GLD/TLT/Cash)"
    flagship_w_df, _ = w_map[flagship_name]
    slip_rows: list[dict[str, Any]] = []
    for bps_lvl in (0.0, 10.0, 25.0, 50.0):
        s_res = _simulate_portfolio(panel, flagship_w_df, slippage_bps=bps_lvl, monthly_rebal_only=False)
        m = s_res["metrics"]
        slip_rows.append(
            {
                "OneWay_Slippage_bps": bps_lvl,
                "Net_CAGR_Pct": m["Net_CAGR_Pct"],
                "Slippage_COPQ_bps_yr": m["Slippage_COPQ_bps_yr"],
                "Net_Sharpe": m["Net_Sharpe"],
                "Net_Sortino": m["Net_Sortino"],
                "MaxDD_Pct": m["MaxDD_Pct"],
                "Calmar": m["Calmar"],
                "End_Wealth_100": m["End_Wealth_100"],
            }
        )
    slippage_stress_df = pd.DataFrame(slip_rows)

    # Equity Curve & Drawdown Timeline for Tab 3 Plotly Chart
    bh_name = "1. Buy & Hold: Global Top-5 Equities"
    s6040_name = "2. Static 60/40 (Global Top-5 / TLT Bonds)"
    naive_name = "3. Naive VIX>20 -> Cash (Uncontrolled)"
    cash_name = "4. Six Sigma Regime + Cooldown -> Cash"

    state_labels = np.where(
        states == 0,
        "GREEN: Risk-On (100% Eq)",
        np.where(states == 1, "AMBER: Caution (50/50)", "RED: Turmoil (100% Haven)"),
    )

    timeline_df = pd.DataFrame(
        {
            "TradeDate": dates.dt.strftime("%Y-%m-%d"),
            "Composite_Turmoil_Score": np.round(panel["Composite_Turmoil_Score"].to_numpy(), 1),
            "Regime_Label": state_labels,
            "BuyHold_GlobalTop5_Wealth": np.round(sim_cache[bh_name]["net_curve"], 2),
            "Static_60_40_Wealth": np.round(sim_cache[s6040_name]["net_curve"], 2),
            "Naive_VIX20_Wealth": np.round(sim_cache[naive_name]["net_curve"], 2),
            "CashShield_Wealth": np.round(sim_cache[cash_name]["net_curve"], 2),
            "Flagship_Adaptive_Wealth": np.round(sim_cache[flagship_name]["net_curve"], 2),
            "BuyHold_DD_Pct": np.round(sim_cache[bh_name]["dd_curve"], 2),
            "Flagship_DD_Pct": np.round(sim_cache[flagship_name]["dd_curve"], 2),
            "Flagship_Eq_Weight_Pct": np.round(sim_cache[flagship_name]["eq_weight_hist"] * 100.0, 1),
        }
    )

    # Live Today's Tactical Allocation Weights (Decided from Latest Close -> Applied Next Session)
    latest_w = flagship_w_df.iloc[-1]
    latest_row = panel.iloc[-1]
    live_state_lbl = str(state_labels[-1])

    live_allocation = {
        "as_of_date": pd.Timestamp(latest_row["TradeDate"]).strftime("%Y-%m-%d"),
        "equity_mode": equity_mode,
        "slippage_bps": slippage_bps,
        "composite_turmoil_score": round(float(latest_row["Composite_Turmoil_Score"]), 1),
        "live_vix": round(float(latest_row["VIX"]), 2),
        "live_turb_pct": round(float(latest_row["Turb_Pct"]), 1),
        "live_regime": live_state_lbl,
        "gld_above_sma100": bool(latest_row["GLD_Uptrend"]),
        "tlt_above_sma100": bool(latest_row["TLT_Uptrend"]),
        "target_equity_pct": round(float(latest_w["w_Eq"] * 100.0), 1),
        "target_gld_pct": round(float(latest_w["w_GLD"] * 100.0), 1),
        "target_tlt_pct": round(float(latest_w["w_TLT"] * 100.0), 1),
        "target_cash_pct": round(float(latest_w["w_Cash"] * 100.0), 1),
    }

    # Dynamic Plain-English Recruiter Notes (SR 11-7 Transparent Disclosures)
    m_bh = sim_cache[bh_name]["metrics"]
    m_6040 = sim_cache[s6040_name]["metrics"]
    m_naive = sim_cache[naive_name]["metrics"]
    m_flag = sim_cache[flagship_name]["metrics"]

    dd_reduction = round(abs(m_bh["MaxDD_Pct"]) - abs(m_flag["MaxDD_Pct"]), 2)
    dpmo_cut = round(((m_naive["Whipsaw_DPMO"] - m_flag["Whipsaw_DPMO"]) / max(m_naive["Whipsaw_DPMO"], 1.0)) * 100.0, 1)
    copq_saved = round(m_naive["Slippage_COPQ_bps_yr"] - m_flag["Slippage_COPQ_bps_yr"], 1)

    notes = {
        "finance_context": (
            "Risk-detection engines only earn institutional credibility when tested on tradable ETFs net of explicit "
            "transaction costs. Adaptive trend-gated safe-haven rotation (GLD / TLT / Cash) addresses the classic 60/40 "
            "vulnerability where long bonds fall alongside equities during inflation-driven rate shocks."
        ),
        "ds_methodology": (
            f"Causal close-to-close research backtest ({len(panel) - 1:,} active NYSE trading days, "
            f"{dates.iloc[1].strftime('%Y-%m-%d')} -> {dates.iloc[-1].strftime('%Y-%m-%d')}) enforcing Day-0 Cash "
            f"initialization, T-1 weight lag (applied_w[t] = target_w[t-1]), expanding Ledoit-Wolf turbulence (< t), "
            f"0.0% Cash floor (rf = 0.0% for consistent excess Arithmetic Sharpe & all-N Sortino), $100-anchored MaxDD, "
            f"exact {slippage_bps:.0f} bps one-way ETF leg slippage, and <= {WHIPSAW_MAX_HOLD_DAYS}D non-tautological "
            f"whipsaw testing. Disclosure: Rule thresholds and SMA100 safe-haven gates reflect development-era research "
            f"(not an untouched future holdout), and Global Top-5 uses daily equal-weight ETF returns."
        ),
        "key_insight": (
            f"Flagship Adaptive Safe-Haven Strategy (Net of {slippage_bps:.0f} bps, rf=0%): Net CAGR = {m_flag['Net_CAGR_Pct']}% "
            f"(vs. Global Top-5 Buy & Hold {m_bh['Net_CAGR_Pct']}%, Static 60/40 {m_6040['Net_CAGR_Pct']}%), cutting "
            f"Max Drawdown by {dd_reduction:+.2f} pts from {m_bh['MaxDD_Pct']}% to {m_flag['MaxDD_Pct']}% "
            f"(Arithmetic Sharpe {m_flag['Net_Sharpe']} vs {m_bh['Net_Sharpe']}; All-N Sortino {m_flag['Net_Sortino']} vs "
            f"{m_bh['Net_Sortino']}; Calmar {m_flag['Calmar']} vs {m_bh['Calmar']}). Non-Tautological <= {WHIPSAW_MAX_HOLD_DAYS}D "
            f"Whipsaw Audit: Cuts Whipsaw DPMO (per 1M days) by {dpmo_cut}% vs. Naive VIX>20 ({m_naive['Whipsaw_DPMO']:,.1f} -> "
            f"{m_flag['Whipsaw_DPMO']:,.1f}; Cycle Whipsaw Rate {m_flag['Whipsaw_Cycle_Pct']}% across {m_flag['Defensive_Cycles']} cycles) "
            f"and saves {copq_saved} bps/yr in Slippage CAGR Drag (COPQ). Live Posture ({live_allocation['as_of_date']}): "
            f"{live_state_lbl} -> {live_allocation['target_equity_pct']}% Eq / {live_allocation['target_gld_pct']}% GLD / "
            f"{live_allocation['target_tlt_pct']}% TLT / {live_allocation['target_cash_pct']}% Cash."
        ),
        "graph_summary": (
            f"Cumulative Net Wealth ($100 start, net of {slippage_bps:.0f} bps): Flagship Adaptive finishes at "
            f"${m_flag['End_Wealth_100']} (MaxDD {m_flag['MaxDD_Pct']}%) vs. Global Top-5 Buy & Hold at "
            f"${m_bh['End_Wealth_100']} (MaxDD {m_bh['MaxDD_Pct']}%) and Static 60/40 at ${m_6040['End_Wealth_100']}."
        ),
        "table_summary": (
            f"Compares all 6 strategies on Net CAGR, Arithmetic Sharpe, All-N Sortino (rf=0%), Calmar, $100-Anchored MaxDD, "
            f"<= {WHIPSAW_MAX_HOLD_DAYS}D Whipsaw Rate & DPMO, and Slippage CAGR Drag (COPQ), plus a 0–50 bps fee stress-test."
        ),
    }

    return {
        "live_allocation": live_allocation,
        "leaderboard_df": leaderboard_df,
        "recent_oos_df": recent_oos_df,
        "slippage_stress_df": slippage_stress_df,
        "crisis_survival_df": crisis_survival_df,
        "timeline_df": timeline_df,
        "notes": notes,
    }


# =============================================================================
# 5. STANDALONE TERMINAL VERIFICATION BLOCK
# =============================================================================
if __name__ == "__main__":
    print("=" * 124)
    print("PHASE B — MODEL 8 OF 9 (model08_tactical_backtester.py) [SR 11-7 REMEDIATED] — STANDALONE TERMINAL AUDIT")
    print("=" * 124)

    res = run_tactical_backtester(equity_mode="GLOBAL_TOP5", slippage_bps=10.0)
    la = res["live_allocation"]

    print(
        f"\nLIVE TACTICAL ALLOCATION POSTURE ({la['as_of_date']} | Composite Turmoil Score = {la['composite_turmoil_score']}/100):"
    )
    print(
        f"   * Live Regime : [{la['live_regime']}] | VIX = {la['live_vix']} | Causal Turb Pct = {la['live_turb_pct']}%"
    )
    print(
        f"   * Target Mix  : Equities = {la['target_equity_pct']}% | Gold (GLD) = {la['target_gld_pct']}% (Up100={la['gld_above_sma100']}) "
        f"| Bonds (TLT) = {la['target_tlt_pct']}% (Up100={la['tlt_above_sma100']}) | Cash = {la['target_cash_pct']}%"
    )

    print("\n1. FULL-PERIOD 6-STRATEGY LEADERBOARD (2016–LATEST | DAY-0 CASH | RF=0% ARITH SHARPE & ALL-N SORTINO | 10 BPS):")
    lb_cols = [
        "Strategy", "Net_CAGR_Pct", "AnnVol_Pct", "Net_Sharpe", "Net_Sortino", "MaxDD_Pct",
        "Calmar", "Rebal_Trades", "Ann_Turnover_Pct", "Defensive_Cycles", "Whipsaw_Defects",
        "Whipsaw_Cycle_Pct", "Whipsaw_DPMO", "Slippage_COPQ_bps_yr", "End_Wealth_100",
    ]
    print(res["leaderboard_df"][lb_cols].to_string(index=False))

    print("\n2. RECENT HIGH-RATE / MULTI-SHOCK REGIME (2022–LATEST, DEV-ERA BACKTEST SUB-PERIOD):")
    print(res["recent_oos_df"].to_string(index=False))

    print("\n3. CRISIS-BY-CRISIS PEAK-TO-TROUGH DRAWDOWN SURVIVAL AUDIT (%, $100-ANCHORED):")
    print(res["crisis_survival_df"].to_string(index=False))

    print("\n4. EXECUTION SLIPPAGE STRESS-TEST ON FLAGSHIP ADAPTIVE STRATEGY (0 BPS -> 50 BPS ONE-WAY):")
    print(res["slippage_stress_df"].to_string(index=False))

    print(f"\n   [Key Insight] {res['notes']['key_insight']}")
    print("=" * 124)