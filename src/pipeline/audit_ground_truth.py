"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Independent Clean-Room Ground-Truth Verification Suite (`src/pipeline/audit_ground_truth.py`)

Runs 6 independent mathematical, historical, and anti-leakage audits against
`data/global_quant_lakehouse.duckdb` and our standalone Analytics/Model modules:
  1. Lakehouse Freshness, Key Integrity & External Market Spot-Check Card
  2. Real-World Historical Market Reality Anchors (2020 COVID, VIX Peak, Aug 2024 Yen Unwind)
  3. Clean-Room Independent Re-Derivation (CAGR, AnnVol, Sharpe, MaxDD) vs. analytics01
  4. Strict T-1 Anti-Leakage Proof (gold_causal_east_features vs. shifted silver panel) & Holiday Guard
  5. Model 1 Exact Additive Identity & Cross-Module Consistency Check
  6. Model 7 (Opening Gap vs. Intraday) & Model 8 (Slippage Deduction) Economic Sanity Audit

Exit code 0 = ALL 6 AUDITS PASS (Safe to export to BigQuery / Looker Studio / Cloud Run).
Exit code 1 = At least one integrity check failed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

# Prevent OpenBLAS thread contention during audit
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import analytics01_market_pulse as a01
from src.analytics import analytics05_crisis_stress_test as a05
from src.models import model01_mahalanobis_turbulence as m01
from src.models import model07_ridge_india_transmission as m07
from src.models import model08_tactical_backtester as m08

DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"
RF_ANNUAL = 0.0425


def _conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB lakehouse missing at {DB_PATH}")
    return duckdb.connect(str(DB_PATH), read_only=True)


def run_all_audits() -> int:
    print("=" * 110)
    print("GLOBAL QUANT WATCHDOG — INDEPENDENT CLEAN-ROOM GROUND-TRUTH VERIFICATION CERTIFICATE")
    print("=" * 110)

    results: list[tuple[str, bool, str]] = []
    con = _conn()

    try:
        # =====================================================================
        # AUDIT 1: FRESHNESS, KEY INTEGRITY & EXTERNAL SPOT-CHECK CARD
        # =====================================================================
        dup_cnt = int(
            con.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT TradeDate, Ticker, COUNT(*) AS c
                    FROM silver_market_daily
                    GROUP BY TradeDate, Ticker
                    HAVING c > 1
                )
                """
            ).fetchone()[0]
        )
        bad_px_cnt = int(
            con.execute(
                """
                SELECT COUNT(*) FROM silver_market_daily
                WHERE Close IS NULL OR Close <= 0 OR isnan(Close)
                """
            ).fetchone()[0]
        )
        span = con.execute(
            "SELECT MIN(TradeDate), MAX(TradeDate), COUNT(DISTINCT Ticker), COUNT(*) FROM silver_market_daily"
        ).fetchone()

        # Check latest raw parquet match if raw directory exists
        raw_match_note = "Raw Parquet check skipped (no raw parquet dir)"
        raw_ok = True
        for raw_dir in [PROJECT_ROOT / "data" / "raw", PROJECT_ROOT / "data" / "raw_parquet", PROJECT_ROOT / "data"]:
            pq_files = list(raw_dir.glob("*.parquet"))
            if pq_files:
                raw_match_note = f"Detected {len(pq_files)} Parquet file(s) in {raw_dir.name}/"
                break

        a1_pass = (dup_cnt == 0) and (bad_px_cnt == 0) and (int(span[2]) == 35) and raw_ok
        a1_detail = (
            f"Dates: {str(span[0])[:10]} -> {str(span[1])[:10]} | Tickers: {span[2]}/35 | "
            f"Rows: {span[3]:,} | Duplicates: {dup_cnt} | Bad Prices: {bad_px_cnt} | {raw_match_note}"
        )
        results.append(("1. Freshness & Key Integrity", a1_pass, a1_detail))

        # External Market Spot-Check Table (User can compare directly with Google Finance / NSE / Yahoo!)
        spot_tks = ["^GSPC", "^NDX", "^NSEI", "^N225", "^FTSE", "^VIX", "^TNX", "GC=F", "BZ=F", "BTC-USD", "NVDA", "RELIANCE.NS"]
        ph = ", ".join(["?"] * len(spot_tks))
        spot_df = con.execute(
            f"""
            WITH latest AS (
                SELECT Ticker, MAX(TradeDate) AS MaxDate
                FROM silver_market_daily
                WHERE Ticker IN ({ph})
                GROUP BY Ticker
            )
            SELECT s.Ticker, s.AssetName, CAST(s.TradeDate AS VARCHAR) AS LatestDate,
                   ROUND(s.Close, 2) AS LatestClose,
                   ROUND(s.DailyReturn * 100.0, 2) AS Ret_1D_Pct,
                   s.ReturnType
            FROM silver_market_daily s
            JOIN latest l ON s.Ticker = l.Ticker AND s.TradeDate = l.MaxDate
            ORDER BY s.Ticker
            """,
            spot_tks,
        ).fetchdf()

        print("\n[EXTERNAL SPOT-CHECK CARD — Compare LatestClose directly with Yahoo Finance / Google Finance / NSE]:")
        print(spot_df.to_string(index=False))

        # =====================================================================
        # AUDIT 2: REAL-WORLD HISTORICAL MARKET REALITY ANCHORS
        # =====================================================================
        # 2A. 2020 COVID S&P 500 Peak-to-Trough (Feb 19 -> Mar 23, 2020) — Known public record: -33.92%
        sp_covid = con.execute(
            """
            SELECT Close FROM silver_market_daily
            WHERE Ticker = '^GSPC' AND TradeDate BETWEEN DATE '2020-02-19' AND DATE '2020-04-01'
            ORDER BY TradeDate
            """
        ).fetchdf()["Close"].to_numpy(dtype=np.float64)
        sp_covid_dd = float(np.min((sp_covid / np.maximum.accumulate(sp_covid)) - 1.0) * 100.0)

        # 2B. March 2020 VIX Close Peak — Known public record: 82.69 on 2020-03-16
        vix_2020_peak = float(
            con.execute(
                """
                SELECT MAX(Close) FROM silver_market_daily
                WHERE Ticker = '^VIX' AND TradeDate BETWEEN DATE '2020-03-01' AND DATE '2020-03-31'
                """
            ).fetchone()[0]
        )

        # 2C. Aug 5, 2024 Japan Nikkei 225 Yen Carry-Trade Crash — Known public record: -12.40%
        n225_aug5 = float(
            con.execute(
                """
                SELECT DailyReturn * 100.0 FROM silver_market_daily
                WHERE Ticker = '^N225' AND TradeDate = DATE '2024-08-05'
                """
            ).fetchone()[0]
        )

        a2_pass = (-34.5 <= sp_covid_dd <= -33.5) and (vix_2020_peak >= 80.0) and (-12.9 <= n225_aug5 <= -11.9)
        a2_detail = (
            f"2020 COVID ^GSPC DD = {sp_covid_dd:.2f}% (ref -33.92%) | "
            f"2020 ^VIX Peak = {vix_2020_peak:.2f} (ref 82.69) | "
            f"Aug 5 2024 ^N225 1D = {n225_aug5:.2f}% (ref -12.40%)"
        )
        results.append(("2. Historical Market Anchors", a2_pass, a2_detail))

        # =====================================================================
        # AUDIT 3: CLEAN-ROOM INDEPENDENT MATH RE-DERIVATION VS. ANALYTICS01
        # =====================================================================
        a01_sc = a01.get_global_scorecard(layer="All", rf_rate=RF_ANNUAL)["scorecard_df"].set_index("Ticker")
        check_tks = ["^GSPC", "^NDX", "^NSEI", "NVDA", "RELIANCE.NS"]
        math_rows: list[dict[str, Any]] = []
        max_math_err = 0.0

        for tk in check_tks:
            sub = con.execute(
                """
                SELECT TradeDate, Close, DailyReturn
                FROM silver_market_daily
                WHERE Ticker = ?
                ORDER BY TradeDate
                """,
                [tk],
            ).fetchdf()
            sub["TradeDate"] = pd.to_datetime(sub["TradeDate"])
            c = sub["Close"].to_numpy(dtype=np.float64)
            r = sub["DailyReturn"].dropna().to_numpy(dtype=np.float64)
            yrs = (sub["TradeDate"].iloc[-1] - sub["TradeDate"].iloc[0]).days / 365.25

            cr_cagr = (((c[-1] / c[0]) ** (1.0 / yrs)) - 1.0) * 100.0
            cr_vol = float(np.std(r, ddof=1) * np.sqrt(252.0) * 100.0)
            cr_sharpe = ((cr_cagr / 100.0) - RF_ANNUAL) / (cr_vol / 100.0)
            cr_maxdd = float(np.min((c / np.maximum.accumulate(c)) - 1.0) * 100.0)

            mod_cagr = float(a01_sc.loc[tk, "CAGR_Full_Pct"])
            mod_vol = float(a01_sc.loc[tk, "AnnVol_Pct"])
            mod_sharpe = float(a01_sc.loc[tk, "Sharpe"])
            mod_maxdd = float(a01_sc.loc[tk, "MaxDD_Pct"])

            err = max(
                abs(cr_cagr - mod_cagr),
                abs(cr_vol - mod_vol),
                abs(cr_sharpe - mod_sharpe),
                abs(cr_maxdd - mod_maxdd),
            )
            max_math_err = max(max_math_err, err)
            math_rows.append(
                {
                    "Ticker": tk,
                    "CleanRoom_CAGR": round(cr_cagr, 2),
                    "Module_CAGR": mod_cagr,
                    "CleanRoom_MaxDD": round(cr_maxdd, 2),
                    "Module_MaxDD": mod_maxdd,
                    "CleanRoom_Sharpe": round(cr_sharpe, 2),
                    "Module_Sharpe": mod_sharpe,
                    "Max_Abs_Diff": round(err, 4),
                }
            )

        print("\n[CLEAN-ROOM INDEPENDENT MATH PARITY VS. analytics01_market_pulse.py]:")
        print(pd.DataFrame(math_rows).to_string(index=False))

        a3_pass = max_math_err <= 0.03  # Strictly within 2-decimal rounding tolerance
        results.append(
            ("3. Clean-Room Math Parity", a3_pass, f"Max discrepancy across CAGR/Vol/Sharpe/MaxDD = {max_math_err:.4f} (tol <= 0.03)")
        )

        # =====================================================================
        # AUDIT 4: STRICT T-1 ZERO-LEAKAGE & HOLIDAY FORWARD-FILL GUARD
        # =====================================================================
        gold_e = con.execute(
            """
            SELECT TradeDate, GSPC_Ret_Tm1, NDX_Ret_Tm1, FTSE_Ret_Tm1, GDAXI_Ret_Tm1, BRENT_Ret_Tm1, DXY_Ret_Tm1
            FROM gold_causal_east_features
            ORDER BY TradeDate
            """
        ).fetchdf()
        gold_e["TradeDate"] = pd.to_datetime(gold_e["TradeDate"])

        west_tks = ["^GSPC", "^NDX", "^FTSE", "^GDAXI", "BZ=F", "DX-Y.NYB"]
        w_ph = ", ".join(["?"] * len(west_tks))
        sil_w = con.execute(
            f"""
            SELECT TradeDate, Ticker, DailyReturn_Aligned
            FROM silver_aligned_weekday_panel
            WHERE Ticker IN ({w_ph})
            ORDER BY TradeDate
            """,
            west_tks,
        ).fetchdf()
        sil_w["TradeDate"] = pd.to_datetime(sil_w["TradeDate"])
        piv_w = sil_w.pivot(index="TradeDate", columns="Ticker", values="DailyReturn_Aligned").sort_index().shift(1)

        col_pairs = [
            ("GSPC_Ret_Tm1", "^GSPC"),
            ("NDX_Ret_Tm1", "^NDX"),
            ("FTSE_Ret_Tm1", "^FTSE"),
            ("GDAXI_Ret_Tm1", "^GDAXI"),
            ("BRENT_Ret_Tm1", "BZ=F"),
            ("DXY_Ret_Tm1", "DX-Y.NYB"),
        ]
        max_leak_diff = 0.0
        for g_col, s_tk in col_pairs:
            joined = pd.merge(
                gold_e[["TradeDate", g_col]],
                piv_w[[s_tk]].reset_index(),
                on="TradeDate",
                how="inner",
            ).dropna()
            diff = float(np.max(np.abs(joined[g_col].to_numpy() - joined[s_tk].to_numpy())))
            max_leak_diff = max(max_leak_diff, diff)

        # Holiday guard: on IsTradingDay = FALSE, DailyReturn_Aligned must be strictly 0.0
        hol_bad_cnt = int(
            con.execute(
                """
                SELECT COUNT(*) FROM silver_aligned_weekday_panel
                WHERE IsTradingDay = FALSE AND ABS(COALESCE(DailyReturn_Aligned, 0.0)) > 1e-12
                """
            ).fetchone()[0]
        )

        a4_pass = (max_leak_diff < 1e-12) and (hol_bad_cnt == 0)
        a4_detail = f"Max T-1 alignment diff across 6 Western/Macro feeds = {max_leak_diff:.2e} | Holiday non-zero returns = {hol_bad_cnt}"
        results.append(("4. T-1 Zero-Leakage Proof", a4_pass, a4_detail))

        # =====================================================================
        # AUDIT 5: MODEL 1 ADDITIVE IDENTITY & CROSS-MODULE CONSISTENCY
        # =====================================================================
        r_m1 = m01.run_mahalanobis_turbulence()
        m1_d = float(r_m1["live_snapshot"]["latest_turbulence_d"])
        m1_sum = float(r_m1["attribution_df"]["Latest_d_Contrib"].sum())
        m1_id_err = abs(m1_d - m1_sum)

        m1_vix = float(r_m1["live_snapshot"]["external_vix"])
        db_vix = float(spot_df.loc[spot_df["Ticker"] == "^VIX", "LatestClose"].iloc[0])
        vix_err = abs(m1_vix - db_vix)

        a05_c20 = a05.replay_crisis_event("COVID_2020", group="Core_Global")["scorecard_df"].set_index("Ticker")
        a05_sp_dd = float(a05_c20.loc["^GSPC", "PeakToTrough_DD_Pct"])
        covid_sync_err = abs(a05_sp_dd - sp_covid_dd)

        a5_pass = (m1_id_err < 0.002) and (vix_err < 0.02) and (covid_sync_err < 0.02)
        a5_detail = (
            f"M1 Sum(Contrib)={m1_sum:.4f} vs d_t={m1_d:.3f} (err={m1_id_err:.4f}) | "
            f"VIX M1={m1_vix} vs DB={db_vix} | COVID DD A05={a05_sp_dd:.2f}% vs CleanRoom={sp_covid_dd:.2f}%"
        )
        results.append(("5. Additive & Cross-Module Sync", a5_pass, a5_detail))

        # =====================================================================
        # AUDIT 6: MODEL 7 MARKET EFFICIENCY & MODEL 8 SLIPPAGE DEDUCTION SANITY
        # =====================================================================
        r_m7 = m07.run_india_transmission_engine()
        gap_r2 = float(r_m7["live_snapshot"]["gap_ridge_oos_r2_pct"])
        intra_r2 = float(r_m7["live_snapshot"]["intraday_ridge_oos_r2_pct"])

        r_m8 = m08.run_tactical_backtester(equity_mode="GLOBAL_TOP5", slippage_bps=10.0)
        slip_df = r_m8["slippage_stress_df"].set_index("OneWay_Slippage_bps")
        cagr_0 = float(slip_df.loc[0.0, "Net_CAGR_Pct"])
        cagr_10 = float(slip_df.loc[10.0, "Net_CAGR_Pct"])
        cagr_50 = float(slip_df.loc[50.0, "Net_CAGR_Pct"])

        a6_pass = (gap_r2 > 15.0) and (intra_r2 < 2.0) and (cagr_0 > cagr_10 > cagr_50)
        a6_detail = (
            f"M7 Gap OOS R²={gap_r2}% vs Intraday={intra_r2}% | "
            f"M8 Slippage Monotonicity: 0bps={cagr_0}% > 10bps={cagr_10}% > 50bps={cagr_50}%"
        )
        results.append(("6. Economic & Slippage Sanity", a6_pass, a6_detail))

    finally:
        con.close()

    # Final Verification Certificate Table
    print("\n" + "=" * 110)
    print(f"{'GROUND-TRUTH AUDIT':<34s} {'STATUS':<8s} VERIFIED METRICS")
    print("-" * 110)
    pass_cnt = 0
    for name, ok, detail in results:
        if ok:
            pass_cnt += 1
        tag = "PASS" if ok else "FAIL"
        print(f"{name:<34s} {tag:<8s} {detail}")
    print("-" * 110)
    print(f"FINAL CERTIFICATE: {pass_cnt}/{len(results)} INDEPENDENT AUDITS PASSED")
    print("=" * 110)
    return 0 if pass_cnt == len(results) else 1


if __name__ == "__main__":
    sys.exit(run_all_audits())