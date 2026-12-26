"""
SR 11-7 Automated Output Verification & Cross-Layer Reconciliation Gate [Round-2 Closure]
=========================================================================================
Independently validates all 6 Gold BI Marts (mathematical invariants, SR 11-7 regression
checks, exact strategy-name COPQ & All-N Sortino parity with analytics06, independent
NYSE calendar completeness in DuckDB, automated Poka-Yoke negative-injection tests, and
optional live BigQuery exact ordered schema + row + KPI parity).

Usage:
  1. Fast audit of freshly exported CSVs in data/bi_exports/ (recommended right after export & in CI/CD):
       python src/pipeline/verify_all_outputs.py --from-csv
  2. Full local rebuild + audit:
       python src/pipeline/verify_all_outputs.py
  3. CI/CD full 10/10 round-trip audit against live BigQuery Sandbox:
       python src/pipeline/verify_all_outputs.py --from-csv --check-bq --bq-project global-quant-watchdog --bq-dataset global_quant_watchdog
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import analytics06_spc_turmoil_control as a06
from src.models import model06_xgboost_turmoil_clf as m06
from src.models import model08_tactical_backtester as m08
from src.pipeline import build_quant_lakehouse as bql
from src.pipeline.export_bi_marts import (
    EXPORT_DIR,
    _build_explicit_bq_schema,
    build_all_bi_marts,
    save_marts_to_csv,
)

EXPECTED_MARTS = [
    "bi_mart_01_watchdog_pillars",
    "bi_mart_02_global_scorecard",
    "bi_mart_03_turmoil_timeline",
    "bi_mart_04_crisis_matrix",
    "bi_mart_05_ml_and_shap",
    "bi_mart_06_six_sigma_spc",
]


def _load_marts(from_csv: bool) -> dict[str, pd.DataFrame]:
    if from_csv:
        marts: dict[str, pd.DataFrame] = {}
        for name in EXPECTED_MARTS:
            path = EXPORT_DIR / f"{name}.csv"
            if not path.exists():
                raise FileNotFoundError(f"Expected exported CSV not found: {path}")
            marts[name] = pd.read_csv(path)
        return marts

    marts, model_dates = build_all_bi_marts()
    save_marts_to_csv(marts, model_dates)
    return marts


def _assert_finite(series: pd.Series, label: str, allow_na: bool = False) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if not allow_na and s.isna().any():
        raise AssertionError(f"{label} contains NaN/non-numeric values ({int(s.isna().sum())} rows).")
    clean = s.dropna()
    if len(clean) == 0:
        raise AssertionError(f"{label} has zero valid numeric values.")
    if not np.isfinite(clean.to_numpy(dtype=float)).all():
        raise AssertionError(f"{label} contains +/-Inf values.")
    return clean


def _canonical_bq_type(field_type: str) -> str:
    """Normalizes BigQuery SQL type aliases to BigQuery REST API canonical type names."""
    t = str(field_type).strip().upper()
    return {"FLOAT64": "FLOAT", "INT64": "INTEGER", "BOOL": "BOOLEAN"}.get(t, t)


def gate_1_cross_mart_sync(marts: dict[str, pd.DataFrame]) -> str:
    as_of_dates: dict[str, str] = {}
    for name in EXPECTED_MARTS:
        if name not in marts or len(marts[name]) == 0:
            raise AssertionError(f"Mart '{name}' is missing or empty.")
        df = marts[name]
        if "AsOfDate" in df.columns:
            uniq = sorted(df["AsOfDate"].astype(str).dropna().unique().tolist())
            if len(uniq) != 1:
                raise AssertionError(f"Mart '{name}' has multiple AsOfDates: {uniq}")
            as_of_dates[name] = uniq[0]

    unique_as_of = sorted(set(as_of_dates.values()))
    if len(unique_as_of) != 1:
        raise AssertionError(f"Cross-mart AsOfDate mismatch detected: {as_of_dates}")
    return f"6/6 marts non-empty & synchronized on AsOfDate={unique_as_of[0]}"


def gate_2_mart1_pillars(m1: pd.DataFrame) -> str:
    if len(m1) != 7:
        raise AssertionError(f"Mart 1 expected 7 pillars, found {len(m1)}.")
    scores = _assert_finite(m1["Pillar_Score_0_100"], "Mart1.Pillar_Score_0_100")
    if (scores < 0.0).any() or (scores > 100.0).any():
        raise AssertionError(f"Mart 1 pillar scores out of [0, 100]: min={scores.min()}, max={scores.max()}")

    comp = _assert_finite(m1["Composite_Turmoil_Score"], "Mart1.Composite_Turmoil_Score")
    if (comp < 0.0).any() or (comp > 100.0).any():
        raise AssertionError(f"Mart 1 Composite_Turmoil_Score out of [0, 100]: {comp.iloc[0]}")
    if float(comp.std(ddof=0)) > 1e-5:
        raise AssertionError("Mart 1 Composite_Turmoil_Score is not uniform across all 7 rows.")
    return f"7 pillars valid | Composite_Turmoil_Score={comp.iloc[0]:.2f} (in [0, 100])"


def gate_3_mart2_scorecard(m2: pd.DataFrame) -> str:
    if len(m2) != 35 or m2["Ticker"].nunique() != 35:
        raise AssertionError(f"Mart 2 expected 35 unique tickers, found rows={len(m2)}, unique={m2['Ticker'].nunique()}.")
    closes = _assert_finite(m2["LatestClose"], "Mart2.LatestClose")
    if (closes <= 0.0).any():
        raise AssertionError("Mart 2 contains non-positive LatestClose values.")

    allowed_non_price = {"^VIX", "^TNX", "^IRX", "^FVX", "^TYX"}
    dd_num = pd.to_numeric(m2["MaxDD_Pct"], errors="coerce")
    nan_tickers = set(m2.loc[dd_num.isna(), "Ticker"].astype(str))
    unexpected_nans = nan_tickers - allowed_non_price
    if unexpected_nans:
        raise AssertionError(f"Mart 2 investable assets have NaN MaxDD_Pct: {sorted(unexpected_nans)}")

    investable_dd = dd_num.dropna()
    if len(investable_dd) < 30 or not np.isfinite(investable_dd.to_numpy(dtype=float)).all():
        raise AssertionError(f"Mart 2 investable MaxDD_Pct invalid (count={len(investable_dd)}).")
    if (investable_dd > 0.0).any() or (investable_dd < -100.0).any():
        raise AssertionError(f"Mart 2 MaxDD_Pct out of [-100, 0]: min={investable_dd.min()}, max={investable_dd.max()}")

    required_garch = [
        "Current_GARCH_Vol_Pct",
        "LongRun_Vol_Pct",
        "Vol_Ratio",
        "ShockHalfLife_Days",
        "Dynamic_95VaR_1D_Pct",
        "Vol_Regime",
    ]
    missing_garch = [c for c in required_garch if c not in m2.columns]
    if missing_garch:
        raise AssertionError(f"Mart 2 missing restored GARCH columns: {missing_garch}")

    vol_ratio = _assert_finite(m2["Vol_Ratio"], "Mart2.Vol_Ratio", allow_na=True)
    curr_garch = _assert_finite(m2["Current_GARCH_Vol_Pct"], "Mart2.Current_GARCH_Vol_Pct", allow_na=True)
    if len(vol_ratio) < 15 or (vol_ratio <= 0.0).any() or len(curr_garch) < 15:
        raise AssertionError(f"Mart 2 GARCH scanner coverage invalid: vol_ratio={len(vol_ratio)}, curr={len(curr_garch)}")

    core = {"^GSPC", "^NSEI", "GC=F", "NVDA"}
    missing = core - set(m2["Ticker"].astype(str))
    if missing:
        raise AssertionError(f"Mart 2 missing core bellwethers: {sorted(missing)}")
    return (
        f"35/35 unique tickers valid ({len(investable_dd)} investable MaxDD, "
        f"{len(nan_tickers)} macro exempted: {sorted(nan_tickers)}) | 6/6 GARCH cols ok ({len(vol_ratio)} assets)"
    )


def gate_4_mart3_timeline(m3: pd.DataFrame) -> str:
    if len(m3) < 1500:
        raise AssertionError(f"Mart 3 expected >= 1500 daily rows, found {len(m3)}.")
    dates = pd.to_datetime(m3["TradeDate"], errors="coerce")
    if dates.isna().any() or not dates.is_monotonic_increasing or dates.duplicated().any():
        raise AssertionError("Mart 3 TradeDate must be valid, unique, and strictly chronological.")

    required_cols = [
        "Turmoil_Pct",
        "HMM_Causal_Regime",
        "XGB_5D_Turmoil_Prob_Pct",
        "Ensemble_5D_Turmoil_Prob_Pct",
        "XGB_20D_Turmoil_Prob_Pct",
        "Ensemble_20D_Turmoil_Prob_Pct",
    ]
    missing_cols = [c for c in required_cols if c not in m3.columns]
    if missing_cols:
        raise AssertionError(f"Mart 3 missing required SR 11-7 columns: {missing_cols}")

    prob_cols = [
        "Composite_Turmoil_Score",
        "Turmoil_Pct",
        "Filtered_RiskOff_Prob_Pct",
        "XGB_5D_Turmoil_Prob_Pct",
        "Ensemble_5D_Turmoil_Prob_Pct",
        "XGB_20D_Turmoil_Prob_Pct",
        "Ensemble_20D_Turmoil_Prob_Pct",
        "IsoForest_Severity_Pct",
    ]
    for col in prob_cols:
        vals = _assert_finite(m3[col], f"Mart3.{col}", allow_na=True)
        if (vals < -0.1).any() or (vals > 100.1).any():
            raise AssertionError(f"Mart 3 {col} out of [0, 100]: min={vals.min()}, max={vals.max()}")

    pair = m3[["XGB_5D_Turmoil_Prob_Pct", "Ensemble_5D_Turmoil_Prob_Pct"]].dropna()
    if len(pair) < 500 or float((pair["XGB_5D_Turmoil_Prob_Pct"] - pair["Ensemble_5D_Turmoil_Prob_Pct"]).abs().max()) < 0.5:
        raise AssertionError("Mart 3 XGB_5D_Turmoil_Prob_Pct appears aliased to Ensemble_5D_Turmoil_Prob_Pct.")

    wealth_cols = [
        "Flagship_Adaptive_Wealth",
        "BuyHold_GlobalTop5_Wealth",
        "Static_60_40_Wealth",
        "Naive_VIX20_Wealth",
    ]
    for col in wealth_cols:
        if col not in m3.columns:
            raise AssertionError(f"Mart 3 missing required wealth column: {col}")
        w = _assert_finite(m3[col], f"Mart3.{col}", allow_na=True)
        if (w <= 0.0).any():
            raise AssertionError(f"Mart 3 {col} dropped <= 0 (min={w.min()}).")

    last_flagship = float(pd.to_numeric(m3["Flagship_Adaptive_Wealth"], errors="coerce").dropna().iloc[-1])
    last_naive = float(pd.to_numeric(m3["Naive_VIX20_Wealth"], errors="coerce").dropna().iloc[-1])
    if last_flagship <= last_naive:
        raise AssertionError(f"Expected Flagship wealth ({last_flagship:.2f}) > Naive VIX>20 ({last_naive:.2f}).")

    return (
        f"{len(m3)} trading days ({dates.min().date()} -> {dates.max().date()}) | "
        f"XGB5D!=Ens5D ok | Flagship=${last_flagship:.2f} vs Naive=${last_naive:.2f}"
    )


def gate_5_mart4_crisis(m4: pd.DataFrame) -> str:
    if len(m4) < 10 or m4["Ticker"].duplicated().any():
        raise AssertionError(f"Mart 4 invalid row count or duplicate tickers: rows={len(m4)}.")
    dd_cols = [c for c in m4.columns if c.endswith("_DD") or (c.startswith("c_") and "DD" in c)]
    if len(dd_cols) < 4:
        raise AssertionError(f"Mart 4 expected >= 4 crisis drawdown columns, found: {dd_cols}")
    for col in dd_cols:
        vals = _assert_finite(m4[col], f"Mart4.{col}", allow_na=True)
        if (vals > 0.0).any() or (vals < -100.0).any():
            raise AssertionError(f"Mart 4 {col} out of [-100, 0]: min={vals.min()}, max={vals.max()}")

    if "Crises_Covered" not in m4.columns:
        raise AssertionError("Mart 4 missing Crises_Covered audit column.")
    covered = _assert_finite(m4["Crises_Covered"], "Mart4.Crises_Covered")
    if (covered < 1).any() or (covered > 5).any():
        raise AssertionError(f"Mart 4 Crises_Covered out of [1, 5]: min={covered.min()}, max={covered.max()}")

    for corr_col in ["Calm_Corr_Nifty", "Crisis_Corr_Nifty"]:
        if corr_col not in m4.columns:
            raise AssertionError(f"Mart 4 missing India contagion column: {corr_col}")
        cvals = _assert_finite(m4[corr_col], f"Mart4.{corr_col}", allow_na=True)
        if len(cvals) < 8 or (cvals < -1.001).any() or (cvals > 1.001).any():
            raise AssertionError(f"Mart 4 {corr_col} invalid or dropped.")
    return f"{len(m4)} crisis-tested assets | {len(dd_cols)} shock drawdowns, Crises_Covered & Nifty contagion valid"


def gate_6_mart5_ml_and_tactical(m5: pd.DataFrame) -> str:
    required_sections = {
        "M6_Live_TreeSHAP_5D",
        "M6_OOS_Benchmark_5D",
        "M6_OOS_Benchmark_20D",
        "M7_India_Market_Efficiency",
        "M8_Tactical_Backtest_10bps",
    }
    found = set(m5["Section"].astype(str).unique())
    missing = required_sections - found
    if missing:
        raise AssertionError(f"Mart 5 missing sections: {sorted(missing)}")

    meta_cols = ["Primary_Metric_Name", "Secondary_Metric_Name", "Tertiary_Metric_Name", "Metric_Unit"]
    for mc in meta_cols:
        if mc not in m5.columns or m5[mc].isna().any():
            raise AssertionError(f"Mart 5 metadata column '{mc}' missing or contains nulls.")

    shap_df = m5[m5["Section"] == "M6_Live_TreeSHAP_5D"]
    if len(shap_df) < 8:
        raise AssertionError(f"Mart 5 TreeSHAP expected >= 8 features, found {len(shap_df)}.")
    _assert_finite(shap_df["Primary_Metric"], "Mart5.TreeSHAP")

    for sec in ["M6_OOS_Benchmark_5D", "M6_OOS_Benchmark_20D"]:
        sub = m5[m5["Section"] == sec]
        roc = _assert_finite(sub["Primary_Metric"], f"{sec}.ROC_AUC")
        pr = _assert_finite(sub["Secondary_Metric"], f"{sec}.PR_AUC")
        brier = _assert_finite(sub["Tertiary_Metric"], f"{sec}.Brier")
        if (roc <= 0.55).any() or (roc >= 1.0).any():
            raise AssertionError(f"{sec} ROC-AUC out of (0.55, 1.0): {roc.tolist()}")
        if (pr <= 0.30).any() or (pr >= 1.0).any():
            raise AssertionError(f"{sec} PR-AUC out of (0.30, 1.0): {pr.tolist()}")
        if (brier <= 0.0).any() or (brier >= 0.30).any():
            raise AssertionError(f"{sec} Brier out of (0, 0.30): {brier.tolist()}")

        vix_row = sub[sub["Item_Name"].astype(str).str.contains("VIX-Only", case=False)]
        if len(vix_row) == 1:
            vix_pr = float(vix_row["Secondary_Metric"].iloc[0])
            vix_brier = float(vix_row["Tertiary_Metric"].iloc[0])
            if float(pr.max()) <= vix_pr or float(brier.min()) >= vix_brier:
                raise AssertionError(
                    f"{sec}: ML suite did not beat VIX-Only baseline on PR-AUC ({pr.max():.3f} vs {vix_pr:.3f}) "
                    f"and Brier ({brier.min():.3f} vs {vix_brier:.3f})."
                )

    m7 = m5[m5["Section"] == "M7_India_Market_Efficiency"]
    if len(m7) != 3:
        raise AssertionError(f"Mart 5 M7_India_Market_Efficiency expected 3 rows, found {len(m7)}.")
    gap_r2 = float(m7[m7["Item_Name"].str.contains("Opening Gap", case=False)]["Primary_Metric"].iloc[0])
    full_r2 = float(m7[m7["Item_Name"].str.contains("Full", case=False)]["Primary_Metric"].iloc[0])
    intra_r2 = float(m7[m7["Item_Name"].str.contains("Intraday", case=False)]["Primary_Metric"].iloc[0])
    if not (gap_r2 > full_r2 > intra_r2):
        raise AssertionError(f"M7 ordering violated: Gap={gap_r2}, Full={full_r2}, Intraday={intra_r2}")

    m8 = m5[m5["Section"] == "M8_Tactical_Backtest_10bps"]
    if len(m8) < 5:
        raise AssertionError(f"Mart 5 M8_Tactical_Backtest_10bps expected >= 5 strategies, found {len(m8)}.")
    dd = _assert_finite(m8["Secondary_Metric"], "M8.MaxDD")
    if (dd > 0.0).any():
        raise AssertionError("M8 MaxDD contains positive values.")
    flagship = m8[m8["Item_Name"].str.contains("Flagship", case=False)]
    naive = m8[m8["Item_Name"].str.contains("Naive", case=False)]
    if len(flagship) != 1 or len(naive) != 1:
        raise AssertionError("M8 missing Flagship or Naive VIX>20 rows.")

    flag_cagr = float(flagship["Primary_Metric"].iloc[0])
    naive_cagr = float(naive["Primary_Metric"].iloc[0])
    flag_dd = float(flagship["Secondary_Metric"].iloc[0])
    naive_dd = float(naive["Secondary_Metric"].iloc[0])
    flag_dpmo = float(flagship["Tertiary_Metric"].iloc[0])
    naive_dpmo = float(naive["Tertiary_Metric"].iloc[0])

    if flag_cagr <= naive_cagr:
        raise AssertionError(f"M8 Flagship CAGR ({flag_cagr:.2f}%) should beat Naive VIX>20 ({naive_cagr:.2f}%).")
    if flag_dd <= naive_dd:
        raise AssertionError(f"M8 Flagship MaxDD ({flag_dd:.2f}%) should be shallower than Naive VIX>20 ({naive_dd:.2f}%).")

    dpmo_cut_pct = ((naive_dpmo - flag_dpmo) / max(naive_dpmo, 1.0)) * 100.0
    if naive_dpmo < 1000.0 or flag_dpmo >= naive_dpmo or dpmo_cut_pct < 40.0:
        raise AssertionError(
            f"M8 non-tautological <=20D Whipsaw contrast failed: Naive={naive_dpmo:.1f}, "
            f"Flagship={flag_dpmo:.1f} (cut={dpmo_cut_pct:.1f}% < 40%)."
        )

    return (
        f"All 5 sections + metadata valid | India Gap R2={gap_r2:.2f}% > Full={full_r2:.2f}% > Intraday={intra_r2:.2f}% | "
        f"M8 <=20D Whipsaw cut -{dpmo_cut_pct:.1f}%"
    )


def gate_7_mart6_spc_and_copq_reconciliation(m6: pd.DataFrame) -> str:
    if len(m6) < 10 or m6["Ticker"].duplicated().any():
        raise AssertionError(f"Mart 6 invalid row count or duplicate tickers: rows={len(m6)}.")

    for strat_col in ["Baseline_Strategy_Name", "Controlled_Strategy_Name"]:
        if strat_col not in m6.columns or m6[strat_col].isna().any():
            raise AssertionError(f"Mart 6 missing explicit strategy identity column: {strat_col}")

    naive_series = _assert_finite(m6["Naive_Whipsaw_COPQ_bps_yr"], "Mart6.Naive_Whipsaw_COPQ_bps_yr")
    ctrl_series = _assert_finite(m6["Controlled_COPQ_bps_yr"], "Mart6.Controlled_COPQ_bps_yr")
    mart_naive = float(naive_series.iloc[0])
    mart_ctrl = float(ctrl_series.iloc[0])

    if mart_naive <= 0.0 or mart_ctrl <= 0.0 or mart_ctrl >= mart_naive:
        raise AssertionError(f"Mart 6 COPQ invalid: baseline={mart_naive}, controlled={mart_ctrl}")

    whip_out = a06.audit_whipsaw_dpmo_and_copq(slippage_bps=10.0)
    whip_df = whip_out["summary_df"]
    detail_df = whip_out["detail_df"]

    # SR 11-7 CAPA-02 Lock: Verify All-N Sortino is exposed & finite across summary and detail tables
    if "Avg_Net_Sortino" not in whip_df.columns or "Net_Sortino" not in detail_df.columns:
        raise AssertionError("analytics06 missing required All-N Sortino columns (Avg_Net_Sortino / Net_Sortino).")
    _assert_finite(whip_df["Avg_Net_Sortino"], "analytics06.Avg_Net_Sortino")
    _assert_finite(detail_df["Net_Sortino"], "analytics06.Net_Sortino")

    base_match = whip_df[whip_df["Strategy"].str.contains("Standard Trend", case=False, na=False)]
    ctrl_match = whip_df[whip_df["Strategy"].str.contains("Six Sigma Regime", case=False, na=False)]
    if len(base_match) != 1 or len(ctrl_match) != 1:
        raise AssertionError("Could not uniquely match Standard Trend & Six Sigma Regime in analytics06 summary_df.")

    live_naive = round(float(base_match["Avg_Slippage_COPQ_bps_yr"].iloc[0]), 2)
    live_ctrl = round(float(ctrl_match["Avg_Slippage_COPQ_bps_yr"].iloc[0]), 2)
    ctrl_sortino = float(ctrl_match["Avg_Net_Sortino"].iloc[0])
    if ctrl_sortino <= 0.0:
        raise AssertionError(f"analytics06 Six Sigma Regime Filter Avg_Net_Sortino invalid: {ctrl_sortino}")

    if abs(mart_naive - live_naive) > 0.01 or abs(mart_ctrl - live_ctrl) > 0.01:
        raise AssertionError(
            f"Strategy-matched COPQ parity mismatch! Mart6=({mart_naive}, {mart_ctrl}) vs analytics06=({live_naive}, {live_ctrl})"
        )

    cpk_col = next((c for c in m6.columns if "cpk" in c.lower()), None)
    if cpk_col:
        cpk = _assert_finite(m6[cpk_col], f"Mart6.{cpk_col}")
        if (cpk <= 0.0).any():
            raise AssertionError(f"Mart 6 {cpk_col} contains non-positive values.")

    savings_pct = (1.0 - mart_ctrl / mart_naive) * 100.0
    return (
        f"{len(m6)} SPC assets valid | Name-matched COPQ: StandardTrend={mart_naive:.2f} -> "
        f"SixSigmaFilter={mart_ctrl:.2f} bps/yr (-{savings_pct:.1f}%) | All-N Sortino={ctrl_sortino:.2f}"
    )


def gate_8_duckdb_health() -> str:
    db_files = sorted((PROJECT_ROOT / "data").glob("*.duckdb"))
    if not db_files:
        raise AssertionError("No .duckdb lakehouse file found in data/.")
    db_path = db_files[0]
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = con.execute("SHOW TABLES").fetchall()
        if len(tables) < 7:
            raise AssertionError(f"DuckDB {db_path.name} expected >= 7 tables, found {len(tables)}.")
        meta = con.execute(
            "SELECT TotalTickers, BronzeDPMO, T1_Lag_Assertion, NYSE_Calendar_Assertion, DateEnd "
            "FROM lakehouse_audit_summary"
        ).fetchdf().iloc[0]

        # Directly verify independent IsExpectedSession schema & zero missing SPY NYSE sessions
        spy_stats = con.execute(
            """
            SELECT
                SUM(CASE WHEN IsExpectedSession THEN 1 ELSE 0 END) AS exp_sessions,
                SUM(CASE WHEN IsExpectedSession AND NOT IsTradingDay THEN 1 ELSE 0 END) AS missing_sessions
            FROM silver_aligned_weekday_panel
            WHERE Ticker = 'SPY'
            """
        ).fetchdf().iloc[0]
    finally:
        con.close()

    total_tk = int(meta["TotalTickers"])
    bronze_dpmo = float(meta["BronzeDPMO"])
    t1_status = str(meta["T1_Lag_Assertion"])
    nyse_status = str(meta["NYSE_Calendar_Assertion"])
    spy_exp = int(spy_stats["exp_sessions"])
    spy_miss = int(spy_stats["missing_sessions"])

    if (
        total_tk != 35
        or not np.isfinite(bronze_dpmo)
        or bronze_dpmo >= 500.0
        or "PASS" not in t1_status
        or "PASS" not in nyse_status
        or spy_exp < 2500
        or spy_miss != 0
    ):
        raise AssertionError(
            f"DuckDB audit check failed: Tickers={total_tk}, BronzeDPMO={bronze_dpmo}, "
            f"T1='{t1_status}', NYSE='{nyse_status}', SPY_missing={spy_miss}/{spy_exp}"
        )
    return (
        f"DuckDB '{db_path.name}' healthy (7 tables | 35/35 tickers | Cell BronzeDPMO={bronze_dpmo:.2f} | "
        f"Independent NYSE SPY={spy_exp}/{spy_exp}, missing={spy_miss})"
    )


def gate_9_poka_yoke_negative_injection_and_parity() -> str:
    """
    SR 11-7 Round-2 Closure Regression Suite:
    Actively injects synthetic failure scenarios to prove every P0/P1 control trips loudly:
      1. R-02 (CAPA-09): Model 6 rejects stale latest feature row vs independent NYSE date
      2. R-01 (CAPA-04): Model 8 rejects 5% missing-session ETF outage (< 98% coverage)
      3. R-05 (CAPA-08): Lakehouse cell-level Bronze DPMO caps overlapping row defects at 4 cells/row
      4. R-03 (CAPA-02): analytics06 All-N Sortino matches exact closed-form textbook calculation
    """
    # 1. Negative Injection: Model 6 stale live date MUST raise ValueError
    stale_caught = False
    try:
        m06._assert_live_freshness(pd.Timestamp("2026-12-10"), pd.Timestamp("2026-12-11"))
    except ValueError:
        stale_caught = True
    if not stale_caught:
        raise AssertionError("R-02 Regression: model06._assert_live_freshness() failed to catch stale feature date!")

    # 2. Negative Injection: Model 8 missing NYSE session outage MUST raise ValueError
    outage_caught = False
    mock_trd = pd.DataFrame({"SPY": [True] * 100, "INDA": [True] * 95 + [False] * 5})
    try:
        m08._assert_etf_session_coverage(mock_trd, ["SPY", "INDA"], min_coverage=0.98)
    except ValueError:
        outage_caught = True
    if not outage_caught:
        raise AssertionError("R-01 Regression: model08._assert_etf_session_coverage() failed to catch 5% ETF outage!")

    # 3. Mutually Exclusive Cell Cap: 1 row with overlapping defects across all 4 OHLC cells -> exactly 4 defects
    bad_ohlc = pd.DataFrame([{"Open": np.nan, "High": -1.0, "Low": 10.0, "Close": 0.0}])
    dpmo_bad, defects_bad, opps_bad = bql._measure_bronze_dpmo(bad_ohlc)
    if opps_bad != 4 or defects_bad != 4 or abs(dpmo_bad - 1_000_000.0) > 1e-6:
        raise AssertionError(
            f"R-05 Regression: overlapping OHLC cell count broken (defects={defects_bad}, opps={opps_bad}, dpmo={dpmo_bad})."
        )

    # 4. Textbook All-N Sortino Numerical Parity inside analytics06._simulate_causal_signal_audit()
    #    Build a 260-day synthetic series staying strictly above its 200D SMA so pos[1:] == 1 with 0 bps cost
    syn_rets = np.concatenate([np.full(200, 0.003), np.tile([0.004, -0.002], 30)])
    syn_idx = pd.date_range("2025-01-01", periods=len(syn_rets), freq="B")
    syn_closes = pd.Series(100.0 * np.cumprod(1.0 + syn_rets), index=syn_idx)
    syn_ret_s = pd.Series(syn_rets, index=syn_idx)
    syn_vix = pd.Series(15.0, index=syn_idx)

    syn_out = a06._simulate_causal_signal_audit(
        syn_closes,
        syn_ret_s,
        syn_vix,
        "2. Standard Trend (Price > 200D SMA)",
        slippage_bps=0.0,
    )
    # valid_idx starts at index 199 (first valid SMA200); Day-0 warmup excluded -> eval window is syn_rets[200:]
    eval_r = syn_rets[200:]
    expected_ann_ex = float(np.mean(eval_r) * 252.0)
    expected_down_dev = float(np.sqrt(np.mean(np.minimum(eval_r, 0.0) ** 2)) * np.sqrt(252.0))
    expected_sortino = round(expected_ann_ex / expected_down_dev, 2)
    expected_sharpe = round(expected_ann_ex / float(np.std(eval_r, ddof=1) * np.sqrt(252.0)), 2)

    if abs(syn_out["Net_Sortino"] - expected_sortino) > 0.01 or abs(syn_out["Net_Sharpe"] - expected_sharpe) > 0.01:
        raise AssertionError(
            f"R-03 Regression: analytics06 Sortino/Sharpe parity failed! "
            f"Got (Sharpe={syn_out['Net_Sharpe']}, Sortino={syn_out['Net_Sortino']}) "
            f"vs Expected ({expected_sharpe}, {expected_sortino})"
        )

    # 5. v2.1 Poka-Yoke: Exact 0.00% 1Y Parity across all 8 Equity Indices + DAX ReturnBasis + rf=0.0%
    from src.analytics import analytics01_market_pulse as a01, analytics02_macro_drivers as a02
    from src.models import model07_ridge_india_transmission as m07, model09_portfolio_companion as m09

    sc_eq = a01.get_global_scorecard("Equity_Index")
    if abs(float(sc_eq["rf_rate_pct"]) - 0.0) > 1e-6:
        raise AssertionError(f"v2.1 Regression: Equity_Index rf_rate_pct must be 0.0%, got {sc_eq['rf_rate_pct']}.")
    race_1y = a01.get_normalized_race_series(window="1Y")["summary_df"]
    merged_1y = sc_eq["scorecard_df"][["Ticker", "ReturnBasis", "CAGR_1Y_Pct"]].merge(
        race_1y[["Ticker", "WindowReturn_Pct"]], on="Ticker", how="inner"
    )
    if len(merged_1y) != 8 or "000001.SS" not in set(merged_1y["Ticker"]):
        raise AssertionError(f"v2.1 Regression: Equity_Index Race must include all 8 indices incl. 000001.SS.")
    max_1y_diff = float((merged_1y["CAGR_1Y_Pct"] - merged_1y["WindowReturn_Pct"]).abs().max())
    if max_1y_diff > 0.01:
        raise AssertionError(f"v2.1 Regression: Chart 1 vs Table 2 1Y drift detected (max_diff={max_1y_diff:.2f}%).")
    dax_basis = str(merged_1y.loc[merged_1y["Ticker"] == "^GDAXI", "ReturnBasis"].iloc[0])
    ftse_basis = str(merged_1y.loc[merged_1y["Ticker"] == "^FTSE", "ReturnBasis"].iloc[0])
    if "Total Return" not in dax_basis or "Price Return" not in ftse_basis:
        raise AssertionError(f"v2.1 Regression: ReturnBasis broken (^GDAXI={dax_basis}, ^FTSE={ftse_basis}).")

    # 6. v2.1 Poka-Yoke: Safe-Haven Crash Beta (XLP Defensive Equity, BZ=F not labeled Equity)
    sh_df = a02.audit_safe_haven_effectiveness()["haven_df"]
    xlp_verdict = str(sh_df.loc[sh_df["Ticker"] == "XLP", "Verdict"].iloc[0])
    bz_verdict = str(sh_df.loc[sh_df["Ticker"] == "BZ=F", "Verdict"].iloc[0])
    if "Defensive Equity" not in xlp_verdict or "High-Beta" in xlp_verdict:
        raise AssertionError(f"v2.1 Regression: XLP misclassified as '{xlp_verdict}'.")
    if "Equity" in bz_verdict:
        raise AssertionError(f"v2.1 Regression: Commodity BZ=F mislabeled as Equity ('{bz_verdict}').")

    # 7. v2.1 Poka-Yoke: Zero-Drift M09 (no NVDA $40k hype) & zero blind '(Holiday)' tags in M07
    r9_nvda = m09.recommend_portfolio_companion("NVDA", "Moderate", 10000.0, 3, "$")
    nvda_p50 = float(r9_nvda["mc_summary"]["solo_a_p50"])
    if nvda_p50 > 12000.0:
        raise AssertionError(f"v2.1 Regression: M09 Zero-Drift failed (NVDA 3Y P50=${nvda_p50:,.0f} > $12,000).")
    r7_ind = m07.run_india_transmission_engine()
    for k_df, v_df in r7_ind.items():
        if isinstance(v_df, pd.DataFrame) and v_df.astype(str).apply(lambda c: c.str.contains(r"\(Holiday\)", regex=True)).any().any():
            raise AssertionError(f"v2.1 Regression: Blind '(Holiday)' tag found in M07.{k_df}.")

    # 8. v2.2 Poka-Yoke: Model 2 GARCH empirical baseline prevents near-IGARCH 31% blow-up on ^GSPC
    from src.analytics import analytics04_granger_spillover as a04
    from src.models import model02_garch_cross_vol as m02

    g_scan = m02.scan_global_garch_regimes()["scanner_df"]
    spx_lr = float(g_scan.loc[g_scan["Ticker"] == "^GSPC", "LongRun_Vol"].iloc[0])
    if spx_lr > 22.0 or spx_lr < 12.0:
        raise AssertionError(f"v2.2 Regression: ^GSPC GARCH LongRun_Vol={spx_lr}% diverged from empirical (~17.8%).")

    # 9. v2.2 Poka-Yoke: Strict T-1 Granger Leaderboard aligns with Heatmap (US S&P 500 > China Shanghai outbound)
    gr_lb = a04.compute_granger_spillover_matrix(max_lag=3)["granger_leaderboard_df"]
    spx_out = float(gr_lb.loc[gr_lb["Ticker"] == "^GSPC", "Outbound_DeltaR2_Sum"].iloc[0])
    sha_out = float(gr_lb.loc[gr_lb["Ticker"] == "000001.SS", "Outbound_DeltaR2_Sum"].iloc[0])
    if spx_out <= sha_out:
        raise AssertionError(f"v2.2 Regression: Strict T-1 Granger outbound broken (SPX={spx_out} <= SHA={sha_out}).")

    return (
        f"9/9 Poka-Yoke controls verified (M6 stale | M8 outage | OHLC=4/4 | "
        f"A06 Sortino={syn_out['Net_Sortino']:.2f} | 8/8 1Y={max_1y_diff:.2f}% | "
        f"XLP Def | M09 P50=${nvda_p50:,.0f} | GARCH SPX LR={spx_lr:.1f}% | Granger SPX>{sha_out:.1f})"
    )


def gate_10_bigquery_roundtrip_parity(
    marts: dict[str, pd.DataFrame], bq_project: str, bq_dataset: str
) -> str:
    """
    SR 11-7 R-04 Closure: Verifies live BigQuery row counts, EXACT ORDERED (name, type)
    schemas against _build_explicit_bq_schema(), and live KPI reconciliation.
    """
    from google.cloud import bigquery

    client = bigquery.Client(project=bq_project)
    total_fields_verified = 0

    for name in EXPECTED_MARTS:
        table_id = f"{bq_project}.{bq_dataset}.{name}"
        tbl = client.get_table(table_id)
        bq_rows = int(tbl.num_rows)
        local_rows = len(marts[name])
        if bq_rows != local_rows:
            raise AssertionError(f"BigQuery row mismatch on {name}: BQ={bq_rows} vs Local={local_rows}")

        expected_schema = [
            (f.name, _canonical_bq_type(f.field_type)) for f in _build_explicit_bq_schema(marts[name])
        ]
        actual_schema = [(f.name, _canonical_bq_type(f.field_type)) for f in tbl.schema]
        if actual_schema != expected_schema:
            raise AssertionError(
                f"BigQuery exact ordered schema mismatch on {name}: BQ={actual_schema} vs Expected={expected_schema}"
            )
        total_fields_verified += len(actual_schema)

    bq_comp = float(
        client.query(
            f"SELECT AVG(Composite_Turmoil_Score) AS v FROM `{bq_project}.{bq_dataset}.bi_mart_01_watchdog_pillars`"
        ).to_dataframe()["v"].iloc[0]
    )
    local_comp = float(marts["bi_mart_01_watchdog_pillars"]["Composite_Turmoil_Score"].mean())
    if abs(bq_comp - local_comp) > 0.01:
        raise AssertionError(f"BigQuery Mart 1 Composite mismatch: BQ={bq_comp:.2f} vs Local={local_comp:.2f}")

    bq_copq = client.query(
        f"SELECT AVG(Naive_Whipsaw_COPQ_bps_yr) AS n, AVG(Controlled_COPQ_bps_yr) AS c "
        f"FROM `{bq_project}.{bq_dataset}.bi_mart_06_six_sigma_spc`"
    ).to_dataframe().iloc[0]
    local_naive = float(marts["bi_mart_06_six_sigma_spc"]["Naive_Whipsaw_COPQ_bps_yr"].iloc[0])
    local_ctrl = float(marts["bi_mart_06_six_sigma_spc"]["Controlled_COPQ_bps_yr"].iloc[0])
    if abs(float(bq_copq["n"]) - local_naive) > 0.01 or abs(float(bq_copq["c"]) - local_ctrl) > 0.01:
        raise AssertionError(
            f"BigQuery Mart 6 COPQ mismatch! BQ=({bq_copq['n']:.2f}, {bq_copq['c']:.2f}) "
            f"vs Local=({local_naive:.2f}, {local_ctrl:.2f})"
        )

    return (
        f"6/6 Live BigQuery tables match rows, EXACT ordered schemas ({total_fields_verified} fields) & KPIs "
        f"(Composite={bq_comp:.2f}, COPQ={float(bq_copq['n']):.2f} -> {float(bq_copq['c']):.2f} bps/yr)"
    )


def print_external_spot_check_card(m2: pd.DataFrame) -> None:
    spot_tickers = ["^GSPC", "^NSEI", "^VIX", "GC=F", "NVDA"]
    sub = m2[m2["Ticker"].isin(spot_tickers)][
        ["Ticker", "AssetName", "LatestClose", "CAGR_Full_Pct", "MaxDD_Pct", "Vol_Ratio", "Current_GARCH_Vol_Pct"]
    ].copy()
    as_of = str(m2["AsOfDate"].iloc[0]) if "AsOfDate" in m2.columns else "N/A"
    print("\n" + "=" * 92)
    print(f"EXTERNAL GROUND-TRUTH SPOT CHECK CARD (As Of {as_of} — Verify vs Google Finance / NSE)")
    print("=" * 92)
    print(sub.to_string(index=False))
    print("=" * 92)


def main() -> int:
    parser = argparse.ArgumentParser(description="SR 11-7 Automated Output Verification Gate")
    parser.add_argument("--from-csv", action="store_true", help="Audit freshly exported CSVs in data/bi_exports/")
    parser.add_argument("--check-bq", action="store_true", help="Also verify live BigQuery Sandbox round-trip parity")
    parser.add_argument("--bq-project", default="", help="GCP Project ID for --check-bq")
    parser.add_argument("--bq-dataset", default="global_quant_watchdog", help="BigQuery Dataset ID for --check-bq")
    args = parser.parse_args()

    print("=" * 92)
    print("GLOBAL QUANT WATCHDOG — SR 26-2–ALIGNED AUTOMATED VERIFICATION & POKA-YOKE GATE")
    print("=" * 92)

    marts = _load_marts(from_csv=args.from_csv)

    gates = [
        ("Gate 1: Cross-Mart Sync", lambda: gate_1_cross_mart_sync(marts)),
        ("Gate 2: Mart 1 Watchdog Pillars", lambda: gate_2_mart1_pillars(marts["bi_mart_01_watchdog_pillars"])),
        ("Gate 3: Mart 2 35-Asset + GARCH", lambda: gate_3_mart2_scorecard(marts["bi_mart_02_global_scorecard"])),
        ("Gate 4: Mart 3 Timeline & Wealth", lambda: gate_4_mart3_timeline(marts["bi_mart_03_turmoil_timeline"])),
        ("Gate 5: Mart 4 5-Crisis & India", lambda: gate_5_mart4_crisis(marts["bi_mart_04_crisis_matrix"])),
        ("Gate 6: Mart 5 ML/SHAP/India/M8", lambda: gate_6_mart5_ml_and_tactical(marts["bi_mart_05_ml_and_shap"])),
        ("Gate 7: Mart 6 SPC/COPQ/Sortino", lambda: gate_7_mart6_spc_and_copq_reconciliation(marts["bi_mart_06_six_sigma_spc"])),
        ("Gate 8: DuckDB & NYSE Calendar", gate_8_duckdb_health),
        ("Gate 9: Poka-Yoke Neg-Injection", gate_9_poka_yoke_negative_injection_and_parity),
    ]
    if args.check_bq:
        if not args.bq_project:
            raise ValueError("--bq-project is required when --check-bq is enabled.")
        gates.append(
            (
                "Gate 10: Live BigQuery Schema",
                lambda: gate_10_bigquery_roundtrip_parity(marts, args.bq_project, args.bq_dataset),
            )
        )

    passed = 0
    failed = 0
    for title, fn in gates:
        try:
            detail = fn()
            passed += 1
            print(f"[PASS] {title:<34} | {detail}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {title:<34} | {exc}")

    print("-" * 92)
    print(f"VERIFICATION SUMMARY: {passed}/{len(gates)} GATES PASSED | {failed} FAILED")
    print("-" * 92)

    print_external_spot_check_card(marts["bi_mart_02_global_scorecard"])
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())