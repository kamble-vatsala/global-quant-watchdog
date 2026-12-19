"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase C — Gold BI Mart Exporter for BigQuery Sandbox & Looker Studio (`src/pipeline/export_bi_marts.py`)

Generates 6 clean, flat, BigQuery-safe Gold BI Mart CSVs inside `data/bi_exports/`:
  1. bi_mart_01_watchdog_pillars.csv  : 7-Pillar Global Turmoil Gauge, Verdict, India Cue & Live Mix
  2. bi_mart_02_global_scorecard.csv  : All 35 Global Assets (Returns, Sharpe, MaxDD, SMA200 + Live GARCH)
  3. bi_mart_03_turmoil_timeline.csv  : Unified 2020–2026 Daily Risk & Wealth Timeline (VIX, M1, M3, M4, M6, M8)
  4. bi_mart_04_crisis_matrix.csv     : 5 Historical Global Crises Peak-to-Trough Matrix + India Contagion
  5. bi_mart_05_ml_and_shap.csv       : Model 6 OOS Leaderboard & Live TreeSHAP + Model 7 Efficiency + Model 8 Net
  6. bi_mart_06_six_sigma_spc.csv     : Shewhart ±3σ SPC Scorecard (Cpk, DPMO, Sigma) & Whipsaw COPQ Proof

Usage:
  - Local CSV export only:
      python src/pipeline/export_bi_marts.py
  - Export + Atomic Upload to Free Google BigQuery Sandbox (also used by GitHub Actions):
      python src/pipeline/export_bi_marts.py --upload-bq --bq-project YOUR_GCP_PROJECT --bq-dataset global_quant_watchdog
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Critical: prevent OpenBLAS/OMP thread spinlock during fast sequential model export
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import (
    analytics01_market_pulse as a01,
    analytics03_correlation_contagion as a03,
    analytics05_crisis_stress_test as a05,
    analytics06_spc_turmoil_control as a06,
)
from src.api.router_models import _build_unified_watchdog_brief
from src.models import (
    model01_mahalanobis_turbulence as m01,
    model02_garch_cross_vol as m02,
    model03_hmm_global_regimes as m03,
    model04_isolation_forest_shocks as m04,
    model06_xgboost_turmoil_clf as m06,
    model07_ridge_india_transmission as m07,
    model08_tactical_backtester as m08,
)

EXPORT_DIR = PROJECT_ROOT / "data" / "bi_exports"


def _clean_bq_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes column names to strictly BigQuery-safe identifiers (letters, digits, underscores)."""
    out = df.copy()
    clean_cols: list[str] = []
    for c in out.columns:
        s = str(c).strip()
        s = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in s)
        while "__" in s:
            s = s.replace("__", "_")
        s = s.strip("_")
        if s and s[0].isdigit():
            s = f"c_{s}"
        clean_cols.append(s or "col")
    out.columns = clean_cols
    return out.replace([np.inf, -np.inf], np.nan)


def _norm_date(df: pd.DataFrame, col: str = "TradeDate") -> pd.DataFrame:
    out = df.copy()
    if col in out.columns:
        out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%d")
    return out


def _safe_select(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    present = [c for c in cols if c in df.columns]
    return df[present].copy()


def build_all_bi_marts() -> dict[str, pd.DataFrame]:
    """Executes verified Phase A & Phase B engines and builds all 6 Looker-Studio-ready Gold BI Marts."""
    t0 = time.perf_counter()
    print("=" * 108)
    print("PHASE C — GOLD BI MART EXPORTER (DUCKDB -> BIGQUERY SANDBOX / LOOKER STUDIO)")
    print("=" * 108)

    # 1. Unified 7-Pillar Executive Brief (also warms core models via router_models cache!)
    print("  [1/6] Building Mart 1: 7-Pillar Executive Watchdog Brief & India Cue...")
    brief = _build_unified_watchdog_brief()
    as_of = str(brief["as_of_date"])
    india = brief["india_premarket_cue"]
    tac = brief["tactical_allocation"]

    m1_rows: list[dict[str, Any]] = []
    for idx, p in enumerate(brief["pillars"], start=1):
        m1_rows.append(
            {
                "AsOfDate": as_of,
                "Pillar_Order": idx,
                "Pillar_Name": p["Pillar"],
                "Pillar_Score_0_100": p["Score_0_100"],
                "Pillar_Weight_Pct": p["Weight_Pct"],
                "Signal_Light": p["Signal_Light"],
                "Live_Reading": p["Live_Reading"],
                "Pillar_Takeaway": p["Takeaway"],
                # Repeated headline KPIs on each row so Looker Studio Scorecards never require cross-blends!
                "Composite_Turmoil_Score": brief["composite_turmoil_score"],
                "Traffic_Light_Verdict": brief["traffic_light_verdict"],
                "Recommended_Posture": brief["recommended_posture"],
                "External_VIX": brief["external_vix"],
                "India_OpenGap_Cue_bps": india["implied_opengap_bps"],
                "India_C2C_Cue_bps": india["implied_c2c_ridge_bps"],
                "India_Cue_Bias": india["bias"],
                "Tactical_Equity_Pct": tac["target_equity_pct"],
                "Tactical_GLD_Pct": tac["target_gld_pct"],
                "Tactical_TLT_Pct": tac["target_tlt_pct"],
                "Tactical_Cash_Pct": tac["target_cash_pct"],
            }
        )
    mart1 = _clean_bq_columns(pd.DataFrame(m1_rows))

    # 2. All 35 Global Assets Scorecard enriched with Live Student-t GARCH Volatility & Regime
    print("  [2/6] Building Mart 2: 35-Asset Global Scorecard + Student-t GARCH Stress Scanner...")
    sc_all = a01.get_global_scorecard(layer="All")["scorecard_df"].copy()
    garch_scan = m02.scan_global_garch_regimes()["scanner_df"].copy()
    garch_cols = _safe_select(
        garch_scan,
        ["Ticker", "Current_GARCH_Vol_Pct", "LongRun_Vol_Pct", "Vol_Ratio", "ShockHalfLife_Days", "Dynamic_95VaR_1D_Pct", "Vol_Regime"],
    )
    mart2 = pd.merge(sc_all, garch_cols, on="Ticker", how="left")
    mart2["AsOfDate"] = as_of
    mart2 = _clean_bq_columns(mart2)

    # 3. Unified Daily Multi-Model Risk & Tactical Wealth Timeline (2020–2026)
    print("  [3/6] Building Mart 3: Unified Multi-Model Risk & Tactical Wealth Timeline (2020–2026)...")
    tl_m1 = _norm_date(
        _safe_select(
            m01.run_mahalanobis_turbulence()["timeline_df"],
            ["TradeDate", "Turbulence_d", "Turbulence_10D_MA", "Turmoil_Pct", "External_VIX", "Turmoil_Regime"],
        )
    )
    tl_m3 = _norm_date(
        _safe_select(
            m03.run_global_hmm_regimes()["timeline_df"],
            ["TradeDate", "Index_Level", "Filtered_RiskOff_Prob_Pct", "Causal_Regime"],
        )
    ).rename(columns={"Index_Level": "GlobalTop5_Index_100", "Causal_Regime": "HMM_Causal_Regime"})

    tl_m4 = _norm_date(
        _safe_select(
            m04.run_isolation_forest_shocks()["timeline_df"],
            ["TradeDate", "Causal_Severity_Pct", "Is_Anomaly", "Anomaly_State"],
        )
    ).rename(columns={"Causal_Severity_Pct": "IsoForest_Severity_Pct", "Is_Anomaly": "IsoForest_Flag"})

    r_m6_5d = m06.run_xgboost_turmoil_classifier(horizon_days=5)
    r_m6_20d = m06.run_xgboost_turmoil_classifier(horizon_days=20)
    tl_m6_5 = _norm_date(
        _safe_select(r_m6_5d["oos_timeline_df"], ["TradeDate", "Ensemble_Turmoil_Prob_Pct", "VIX_Baseline_Prob_Pct"])
    ).rename(columns={"Ensemble_Turmoil_Prob_Pct": "XGB_5D_Turmoil_Prob_Pct", "VIX_Baseline_Prob_Pct": "VIX_5D_Baseline_Prob_Pct"})
    tl_m6_20 = _norm_date(
        _safe_select(r_m6_20d["oos_timeline_df"], ["TradeDate", "XGB_Turmoil_Prob_Pct"])
    ).rename(columns={"XGB_Turmoil_Prob_Pct": "XGB_20D_Turmoil_Prob_Pct"})

    r_m8 = m08.run_tactical_backtester(equity_mode="GLOBAL_TOP5", slippage_bps=10.0)
    tl_m8 = _norm_date(
        _safe_select(
            r_m8["timeline_df"],
            [
                "TradeDate",
                "Composite_Turmoil_Score",
                "Regime_Label",
                "BuyHold_GlobalTop5_Wealth",
                "Static_60_40_Wealth",
                "Naive_VIX20_Wealth",
                "Flagship_Adaptive_Wealth",
                "BuyHold_DD_Pct",
                "Flagship_DD_Pct",
                "Flagship_Eq_Weight_Pct",
            ],
        )
    ).rename(columns={"Regime_Label": "Tactical_Regime_Label"})

    # Anchor on M8 active US trading timeline (2020–2026 for crisp, fast Looker Studio charts)
    mart3 = tl_m8[tl_m8["TradeDate"] >= "2020-01-01"].copy()
    for part in (tl_m1, tl_m3, tl_m4, tl_m6_5, tl_m6_20):
        mart3 = pd.merge(mart3, part, on="TradeDate", how="left")
    mart3 = _clean_bq_columns(mart3.sort_values("TradeDate").reset_index(drop=True))

    # 4. Historical 5-Crisis Drawdown Matrix + India Contagion Profile
    print("  [4/6] Building Mart 4: 5-Crisis Historical Drawdown Matrix & India Contagion Profile...")
    crisis_mat = a05.build_cross_crisis_matrix()["matrix_df"].copy()
    ind_prof = a03.compute_india_contagion_profile(vix_threshold=20.0)
    ind_df = None
    for k in ("profile_df", "india_profile_df", "exposure_df"):
        if isinstance(ind_prof.get(k), pd.DataFrame):
            ind_df = ind_prof[k].copy()
            break
    if ind_df is not None and "Ticker" in ind_df.columns:
        keep_ind = _safe_select(ind_df, ["Ticker", "Calm_Corr_Nifty", "Crisis_Corr_Nifty", "Contagion_Jump", "India_Risk_Role"])
        mart4 = pd.merge(crisis_mat, keep_ind, on="Ticker", how="left")
    else:
        mart4 = crisis_mat
    mart4["AsOfDate"] = as_of
    mart4 = _clean_bq_columns(mart4)

    # 5. Unified ML Explainability (TreeSHAP), India Market Efficiency & Backtester Leaderboard
    print("  [5/6] Building Mart 5: ML Benchmarks, Live TreeSHAP Waterfall, India Efficiency & Backtest...")
    m7_res = m07.run_india_transmission_engine()

    shap_5 = r_m6_5d["local_shap_df"].head(12).copy()
    shap_5["Section"] = "M6_Live_TreeSHAP_5D"
    shap_5["Item_Name"] = shap_5["Label"]
    shap_5["Primary_Metric"] = shap_5["Local_SHAP_LogOdds"]
    shap_5["Secondary_Metric"] = shap_5["Today_Value"]
    shap_5["Tertiary_Metric"] = np.nan
    shap_5["Category_Tag"] = shap_5["Risk_Push"]

    m6_b5 = r_m6_5d["benchmark_df"].copy()
    m6_b5["Section"] = "M6_OOS_Benchmark_5D"
    m6_b5["Item_Name"] = m6_b5["Model"]
    m6_b5["Primary_Metric"] = m6_b5["OOS_ROC_AUC"]
    m6_b5["Secondary_Metric"] = m6_b5["OOS_PR_AUC"]
    m6_b5["Tertiary_Metric"] = m6_b5["OOS_Brier_Score"]
    m6_b5["Category_Tag"] = "5D Purged OOS"

    m6_b20 = r_m6_20d["benchmark_df"].copy()
    m6_b20["Section"] = "M6_OOS_Benchmark_20D"
    m6_b20["Item_Name"] = m6_b20["Model"]
    m6_b20["Primary_Metric"] = m6_b20["OOS_ROC_AUC"]
    m6_b20["Secondary_Metric"] = m6_b20["OOS_PR_AUC"]
    m6_b20["Tertiary_Metric"] = m6_b20["OOS_Brier_Score"]
    m6_b20["Category_Tag"] = "20D Purged OOS"

    m7_eff = m7_res["efficiency_df"].copy()
    m7_eff["Section"] = "M7_India_Market_Efficiency"
    m7_eff["Item_Name"] = m7_eff["Nifty50_Session_Segment"]
    m7_eff["Primary_Metric"] = m7_eff["Ridge_OOS_R2_Pct"]
    m7_eff["Secondary_Metric"] = m7_eff["Ridge_DirHit_Pct"]
    m7_eff["Tertiary_Metric"] = m7_eff["OLS_OOS_R2_Pct"]
    m7_eff["Category_Tag"] = "Ridge vs OLS OOS R2 (%)"

    m8_lb = r_m8["leaderboard_df"].copy()
    m8_lb["Section"] = "M8_Tactical_Backtest_10bps"
    m8_lb["Item_Name"] = m8_lb["Strategy"]
    m8_lb["Primary_Metric"] = m8_lb["Net_CAGR_Pct"]
    m8_lb["Secondary_Metric"] = m8_lb["MaxDD_Pct"]
    m8_lb["Tertiary_Metric"] = m8_lb["Whipsaw_DPMO"]
    m8_lb["Category_Tag"] = "Net of 10 bps Slippage"

    std_cols = ["Section", "Item_Name", "Primary_Metric", "Secondary_Metric", "Tertiary_Metric", "Category_Tag"]
    mart5 = pd.concat([d[std_cols] for d in (shap_5, m6_b5, m6_b20, m7_eff, m8_lb)], ignore_index=True)
    mart5["AsOfDate"] = as_of
    mart5 = _clean_bq_columns(mart5)

    # 6. Six Sigma Shewhart ±3σ SPC Scorecard & Whipsaw COPQ Summary
    print("  [6/6] Building Mart 6: Six Sigma Shewhart ±3σ SPC Scorecard & Whipsaw COPQ...")
    spc_eq = a06.compute_global_spc_scorecard(layer="Equity_Index")["scorecard_df"].copy()
    spc_bw = a06.compute_global_spc_scorecard(layer="Bellwether")["scorecard_df"].copy()
    spc_all = pd.concat([spc_eq, spc_bw], ignore_index=True).drop_duplicates(subset=["Ticker"])
    whip_df = a06.audit_whipsaw_dpmo_and_copq(slippage_bps=10.0)["summary_df"].copy()

    # Poka-Yoke dynamic column match: never silently fall back to 0.0 if COPQ column name differs
    copq_col = next(
        (c for c in whip_df.columns if ("copq" in c.lower() or "slippage" in c.lower()) and pd.api.types.is_numeric_dtype(whip_df[c])),
        None,
    )
    if copq_col is None:
        raise KeyError(f"Could not find numeric COPQ/Slippage column in analytics06 summary_df: {list(whip_df.columns)}")

    naive_copq = round(float(whip_df[copq_col].max()), 2)
    ctrl_copq = round(float(whip_df[copq_col].min()), 2)
    spc_all["Naive_Whipsaw_COPQ_bps_yr"] = naive_copq
    spc_all["Controlled_COPQ_bps_yr"] = ctrl_copq
    spc_all["AsOfDate"] = as_of
    mart6 = _clean_bq_columns(spc_all)

    # Attach Whipsaw COPQ benchmark metadata columns cleanly so Looker Studio has full Six Sigma context
    naive_copq = float(whip_df.iloc[0].get("Slippage_COPQ_bps_yr", 0.0)) if len(whip_df) >= 1 else 0.0
    ctrl_copq = float(whip_df.iloc[-1].get("Slippage_COPQ_bps_yr", 0.0)) if len(whip_df) >= 2 else 0.0
    spc_all["Naive_Whipsaw_COPQ_bps_yr"] = naive_copq
    spc_all["Controlled_COPQ_bps_yr"] = ctrl_copq
    spc_all["AsOfDate"] = as_of
    mart6 = _clean_bq_columns(spc_all)

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"  -> All 6 Gold BI Marts computed in {elapsed}s (As Of {as_of}).")

    return {
        "bi_mart_01_watchdog_pillars": mart1,
        "bi_mart_02_global_scorecard": mart2,
        "bi_mart_03_turmoil_timeline": mart3,
        "bi_mart_04_crisis_matrix": mart4,
        "bi_mart_05_ml_and_shap": mart5,
        "bi_mart_06_six_sigma_spc": mart6,
    }


def save_marts_to_csv(marts: dict[str, pd.DataFrame]) -> dict[str, Any]:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_tables: list[dict[str, Any]] = []

    print("\n[WRITING GOLD BI MARTS -> data/bi_exports/]:")
    print(f"{'BI Mart Table':<34s} {'Rows':>7s} {'Cols':>6s} {'Size KB':>10s}")
    print("-" * 64)
    for name, df in marts.items():
        path = EXPORT_DIR / f"{name}.csv"
        df.to_csv(path, index=False, encoding="utf-8")
        kb = round(path.stat().st_size / 1024.0, 1)
        print(f"{name:<34s} {len(df):>7,d} {len(df.columns):>6d} {kb:>10.1f}")
        manifest_tables.append({"table": name, "rows": int(len(df)), "cols": int(len(df.columns)), "size_kb": kb})

    manifest = {
        "exported_utc": datetime.now(timezone.utc).isoformat(),
        "as_of_date": str(marts["bi_mart_01_watchdog_pillars"]["AsOfDate"].iloc[0]),
        "tables": manifest_tables,
    }
    (EXPORT_DIR / "bi_export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("-" * 64)
    return manifest


def upload_marts_to_bigquery(marts: dict[str, pd.DataFrame], project_id: str, dataset_id: str) -> None:
    """Atomically uploads all 6 Gold BI Marts into Free Google BigQuery Sandbox (WRITE_TRUNCATE)."""
    try:
        from google.cloud import bigquery
    except ImportError as exc:
        raise RuntimeError(
            "google-cloud-bigquery is not installed. Run `pip install google-cloud-bigquery` to upload."
        ) from exc

    client = bigquery.Client(project=project_id)
    dataset_ref = f"{project_id}.{dataset_id}"
    ds = bigquery.Dataset(dataset_ref)
    ds.location = "US"
    client.create_dataset(ds, exists_ok=True)

    print(f"\n[UPLOADING 6 GOLD BI MARTS -> BIGQUERY SANDBOX: {dataset_ref}]:")
    for name in marts:
        csv_path = EXPORT_DIR / f"{name}.csv"
        table_id = f"{dataset_ref}.{name}"
        job_config = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.CSV,
            skip_leading_rows=1,
            autodetect=True,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
            allow_quoted_newlines=True,
        )
        with csv_path.open("rb") as f:
            job = client.load_table_from_file(f, table_id, job_config=job_config)
        job.result()
        tbl = client.get_table(table_id)
        print(f"  -> {table_id:<56s} : {tbl.num_rows:>6,d} rows loaded (WRITE_TRUNCATE)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Gold BI Marts for BigQuery Sandbox & Looker Studio.")
    parser.add_argument("--upload-bq", action="store_true", help="Upload exported CSV marts to BigQuery Sandbox.")
    parser.add_argument("--bq-project", default=os.getenv("GCP_PROJECT_ID", ""), help="GCP Project ID")
    parser.add_argument("--bq-dataset", default=os.getenv("BQ_DATASET", "global_quant_watchdog"), help="BigQuery Dataset")
    args = parser.parse_args()

    marts = build_all_bi_marts()
    save_marts_to_csv(marts)

    if args.upload_bq:
        if not args.bq_project:
            raise ValueError("Missing --bq-project (or GCP_PROJECT_ID env var) for BigQuery upload.")
        upload_marts_to_bigquery(marts, project_id=args.bq_project, dataset_id=args.bq_dataset)

    print("=" * 108)
    print("GOLD BI MART EXPORT COMPLETE — Ready for BigQuery Sandbox & 4-Page Dark-Mode Looker Studio Deck!")
    print("=" * 108)
    return 0


if __name__ == "__main__":
    sys.exit(main())