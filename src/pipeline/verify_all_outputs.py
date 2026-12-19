"""
SR 11-7 Automated Output Verification & Cross-Layer Reconciliation Gate
=======================================================================
Independently validates all 6 Gold BI Marts (mathematical invariants,
cross-model sanity checks, independent analytics06 COPQ parity, DuckDB
lakehouse health, and optional live BigQuery round-trip reconciliation).

Usage:
  1. Full local rebuild + audit (recommended before any release):
       python src/pipeline/verify_all_outputs.py
  2. Fast audit of freshly exported CSVs in data/bi_exports/ (used in CI/CD):
       python src/pipeline/verify_all_outputs.py --from-csv
  3. CI/CD full round-trip audit against live BigQuery Sandbox:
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
from src.pipeline.export_bi_marts import EXPORT_DIR, build_all_bi_marts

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

    # Build fresh from live Python code and save CSVs cleanly so local disk matches code
    marts = build_all_bi_marts()
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in marts.items():
        df.to_csv(EXPORT_DIR / f"{name}.csv", index=False)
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

    # Domain rule: non-price macro gauges (volatility & Treasury yields) rightly have NaN MaxDD/CAGR.
    # Every investable equity, index, ETF, commodity, FX, and crypto asset MUST have finite MaxDD in [-100, 0].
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

    vol_ratio = _assert_finite(m2["Vol_Ratio"], "Mart2.Vol_Ratio", allow_na=True)
    if len(vol_ratio) < 15 or (vol_ratio <= 0.0).any():
        raise AssertionError(f"Mart 2 GARCH Vol_Ratio invalid: count={len(vol_ratio)}, min={vol_ratio.min()}")

    core = {"^GSPC", "^NSEI", "GC=F", "NVDA"}
    missing = core - set(m2["Ticker"].astype(str))
    if missing:
        raise AssertionError(f"Mart 2 missing core bellwethers: {sorted(missing)}")
    return (
        f"35/35 unique tickers valid ({len(investable_dd)} investable MaxDD ok, "
        f"{len(nan_tickers)} non-price macro exempted: {sorted(nan_tickers)}) | {len(vol_ratio)} GARCH Vol_Ratio > 0"
    )


def gate_4_mart3_timeline(m3: pd.DataFrame) -> str:
    if len(m3) < 1500:
        raise AssertionError(f"Mart 3 expected >= 1500 daily rows, found {len(m3)}.")
    dates = pd.to_datetime(m3["TradeDate"], errors="coerce")
    if dates.isna().any() or not dates.is_monotonic_increasing or dates.duplicated().any():
        raise AssertionError("Mart 3 TradeDate must be valid, unique, and strictly chronological.")

    prob_cols = [
        "Composite_Turmoil_Score",
        "Filtered_RiskOff_Prob_Pct",
        "XGB_5D_Turmoil_Prob_Pct",
        "XGB_20D_Turmoil_Prob_Pct",
        "IsoForest_Severity_Pct",
    ]
    for col in prob_cols:
        if col in m3.columns:
            vals = _assert_finite(m3[col], f"Mart3.{col}", allow_na=True)
            if (vals < -0.1).any() or (vals > 100.1).any():
                raise AssertionError(f"Mart 3 {col} out of [0, 100]: min={vals.min()}, max={vals.max()}")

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
        f"Flagship=${last_flagship:.2f} vs Naive=${last_naive:.2f}"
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

    for corr_col in ["Calm_Corr_Nifty", "Crisis_Corr_Nifty"]:
        if corr_col in m4.columns:
            cvals = _assert_finite(m4[corr_col], f"Mart4.{corr_col}", allow_na=True)
            if (cvals < -1.001).any() or (cvals > 1.001).any():
                raise AssertionError(f"Mart 4 {corr_col} out of [-1, 1].")
    return f"{len(m4)} crisis-tested assets | {len(dd_cols)} shock drawdowns & Nifty correlations valid"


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

    # 6a. TreeSHAP sanity
    shap_df = m5[m5["Section"] == "M6_Live_TreeSHAP_5D"]
    if len(shap_df) < 8:
        raise AssertionError(f"Mart 5 TreeSHAP expected >= 8 features, found {len(shap_df)}.")
    _assert_finite(shap_df["Primary_Metric"], "Mart5.TreeSHAP")

    # 6b. Purged OOS Benchmarks (5D & 20D)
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

    # 6c. Model 7 India Market Efficiency ordering (Opening Gap > Full Day > Intraday)
    m7 = m5[m5["Section"] == "M7_India_Market_Efficiency"]
    if len(m7) != 3:
        raise AssertionError(f"Mart 5 M7_India_Market_Efficiency expected 3 rows, found {len(m7)}.")
    gap_r2 = float(m7[m7["Item_Name"].str.contains("Opening Gap", case=False)]["Primary_Metric"].iloc[0])
    full_r2 = float(m7[m7["Item_Name"].str.contains("Full", case=False)]["Primary_Metric"].iloc[0])
    intra_r2 = float(m7[m7["Item_Name"].str.contains("Intraday", case=False)]["Primary_Metric"].iloc[0])
    if not (gap_r2 > full_r2 > intra_r2):
        raise AssertionError(f"M7 ordering violated: Gap={gap_r2}, Full={full_r2}, Intraday={intra_r2}")

    # 6d. Model 8 10 bps Tactical Backtest checks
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
    if float(flagship["Secondary_Metric"].iloc[0]) <= float(naive["Secondary_Metric"].iloc[0]):
        raise AssertionError("M8 Flagship should have shallower drawdown than Naive VIX>20.")
    if float(naive["Tertiary_Metric"].iloc[0]) < 1000.0 or float(flagship["Tertiary_Metric"].iloc[0]) != 0.0:
        raise AssertionError("M8 Whipsaw DPMO contrast check failed.")

    return (
        f"All 5 ML/Tactical sections verified | India Gap R2={gap_r2:.2f}% > Full={full_r2:.2f}% > Intraday={intra_r2:.2f}%"
    )


def gate_7_mart6_spc_and_copq_reconciliation(m6: pd.DataFrame) -> str:
    if len(m6) < 10 or m6["Ticker"].duplicated().any():
        raise AssertionError(f"Mart 6 invalid row count or duplicate tickers: rows={len(m6)}.")

    naive_series = _assert_finite(m6["Naive_Whipsaw_COPQ_bps_yr"], "Mart6.Naive_Whipsaw_COPQ_bps_yr")
    ctrl_series = _assert_finite(m6["Controlled_COPQ_bps_yr"], "Mart6.Controlled_COPQ_bps_yr")
    mart_naive = float(naive_series.iloc[0])
    mart_ctrl = float(ctrl_series.iloc[0])

    if mart_naive <= 0.0 or mart_ctrl <= 0.0 or mart_ctrl >= mart_naive:
        raise AssertionError(f"Mart 6 COPQ invalid: naive={mart_naive}, controlled={mart_ctrl}")

    # Independent cross-layer parity check straight against analytics06
    whip_df = a06.audit_whipsaw_dpmo_and_copq(slippage_bps=10.0)["summary_df"]
    copq_col = next(
        c for c in whip_df.columns
        if ("copq" in c.lower() or "slippage" in c.lower()) and pd.api.types.is_numeric_dtype(whip_df[c])
    )
    live_naive = round(float(whip_df[copq_col].max()), 2)
    live_ctrl = round(float(whip_df[copq_col].min()), 2)

    if abs(mart_naive - live_naive) > 0.01 or abs(mart_ctrl - live_ctrl) > 0.01:
        raise AssertionError(
            f"COPQ parity mismatch! Mart6=({mart_naive}, {mart_ctrl}) vs analytics06=({live_naive}, {live_ctrl})"
        )

    cpk_col = next((c for c in m6.columns if "cpk" in c.lower()), None)
    if cpk_col:
        cpk = _assert_finite(m6[cpk_col], f"Mart6.{cpk_col}")
        if (cpk <= 0.0).any():
            raise AssertionError(f"Mart 6 {cpk_col} contains non-positive values.")

    savings_pct = (1.0 - mart_ctrl / mart_naive) * 100.0
    return (
        f"{len(m6)} SPC assets valid | Exact parity with analytics06: "
        f"Naive={mart_naive:.2f} -> Controlled={mart_ctrl:.2f} bps/yr (-{savings_pct:.1f}% COPQ)"
    )


def gate_8_duckdb_health() -> str:
    db_files = sorted((PROJECT_ROOT / "data").glob("*.duckdb"))
    if not db_files:
        raise AssertionError("No .duckdb lakehouse file found in data/.")
    db_path = db_files[0]
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = con.execute("SHOW TABLES").fetchall()
        if len(tables) < 3:
            raise AssertionError(f"DuckDB {db_path.name} has too few tables/views ({len(tables)}).")
    finally:
        con.close()
    return f"DuckDB '{db_path.name}' healthy ({len(tables)} tables/views verified read-only)"


def gate_9_bigquery_roundtrip_parity(
    marts: dict[str, pd.DataFrame], bq_project: str, bq_dataset: str
) -> str:
    from google.cloud import bigquery

    client = bigquery.Client(project=bq_project)
    for name in EXPECTED_MARTS:
        table_id = f"`{bq_project}.{bq_dataset}.{name}`"
        bq_rows = int(client.query(f"SELECT COUNT(*) AS n FROM {table_id}").to_dataframe()["n"].iloc[0])
        local_rows = len(marts[name])
        if bq_rows != local_rows:
            raise AssertionError(f"BigQuery row mismatch on {name}: BQ={bq_rows} vs Local={local_rows}")

    # Verify live BigQuery Mart 1 Composite & Mart 6 COPQ KPIs match local to 2 decimals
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
        f"6/6 Live BigQuery tables match local row counts & KPIs "
        f"(Composite={bq_comp:.2f}, COPQ={float(bq_copq['n']):.2f} -> {float(bq_copq['c']):.2f} bps/yr)"
    )


def print_external_spot_check_card(m2: pd.DataFrame) -> None:
    spot_tickers = ["^GSPC", "^NSEI", "^VIX", "GC=F", "NVDA"]
    sub = m2[m2["Ticker"].isin(spot_tickers)][["Ticker", "AssetName", "LatestClose", "CAGR_Full_Pct", "MaxDD_Pct", "Vol_Ratio"]].copy()
    as_of = str(m2["AsOfDate"].iloc[0]) if "AsOfDate" in m2.columns else "N/A"
    print("\n" + "=" * 78)
    print(f"EXTERNAL GROUND-TRUTH SPOT CHECK CARD (As Of {as_of} — Verify vs Google Finance / NSE)")
    print("=" * 78)
    print(sub.to_string(index=False))
    print("=" * 78)


def main() -> int:
    parser = argparse.ArgumentParser(description="SR 11-7 Automated Output Verification Gate")
    parser.add_argument("--from-csv", action="store_true", help="Audit freshly exported CSVs in data/bi_exports/")
    parser.add_argument("--check-bq", action="store_true", help="Also verify live BigQuery Sandbox round-trip parity")
    parser.add_argument("--bq-project", default="", help="GCP Project ID for --check-bq")
    parser.add_argument("--bq-dataset", default="global_quant_watchdog", help="BigQuery Dataset ID for --check-bq")
    args = parser.parse_args()

    print("=" * 78)
    print("GLOBAL QUANT WATCHDOG — SR 11-7 AUTOMATED VERIFICATION & RECONCILIATION GATE")
    print("=" * 78)

    marts = _load_marts(from_csv=args.from_csv)

    gates = [
        ("Gate 1: Cross-Mart Sync", lambda: gate_1_cross_mart_sync(marts)),
        ("Gate 2: Mart 1 Watchdog Pillars", lambda: gate_2_mart1_pillars(marts["bi_mart_01_watchdog_pillars"])),
        ("Gate 3: Mart 2 35-Asset Scorecard", lambda: gate_3_mart2_scorecard(marts["bi_mart_02_global_scorecard"])),
        ("Gate 4: Mart 3 Turmoil & Wealth", lambda: gate_4_mart3_timeline(marts["bi_mart_03_turmoil_timeline"])),
        ("Gate 5: Mart 4 5-Crisis Matrix", lambda: gate_5_mart4_crisis(marts["bi_mart_04_crisis_matrix"])),
        ("Gate 6: Mart 5 ML / SHAP / India / M8", lambda: gate_6_mart5_ml_and_tactical(marts["bi_mart_05_ml_and_shap"])),
        ("Gate 7: Mart 6 SPC & COPQ Parity", lambda: gate_7_mart6_spc_and_copq_reconciliation(marts["bi_mart_06_six_sigma_spc"])),
        ("Gate 8: DuckDB Lakehouse Health", gate_8_duckdb_health),
    ]
    if args.check_bq:
        if not args.bq_project:
            raise ValueError("--bq-project is required when --check-bq is enabled.")
        gates.append(
            (
                "Gate 9: Live BigQuery Parity",
                lambda: gate_9_bigquery_roundtrip_parity(marts, args.bq_project, args.bq_dataset),
            )
        )

    passed = 0
    failed = 0
    for title, fn in gates:
        try:
            detail = fn()
            passed += 1
            print(f"[PASS] {title:<38} | {detail}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {title:<38} | {exc}")

    print("-" * 78)
    print(f"VERIFICATION SUMMARY: {passed}/{len(gates)} GATES PASSED | {failed} FAILED")
    print("-" * 78)

    print_external_spot_check_card(marts["bi_mart_02_global_scorecard"])
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())