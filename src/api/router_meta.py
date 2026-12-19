"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase C — System Metadata, Health & DMAIC Governance Router (`src/api/router_meta.py`)

Endpoints:
  - GET /api/health                 : Cloud Run zero-downtime liveness & DuckDB readiness probe
  - GET /api/meta/lakehouse-health  : Live DuckDB table inventory, date span, file size & cache telemetry
  - GET /api/meta/assets            : Complete 35-asset directory grouped by Layer (Equity_Index, ETF, Macro, Sector, Bellwether)
  - GET /api/meta/dmaic-status      : Structured 5-Phase Six Sigma DMAIC Governance Scorecard for Tab 4
"""

from __future__ import annotations

import os
import time
from typing import Any

from fastapi import APIRouter, HTTPException

from src.api.api_utils import (
    DB_PATH,
    df_to_records,
    get_cache_telemetry,
    get_readonly_conn,
    make_api_response,
    ttl_cache,
)

router = APIRouter(tags=["Meta & Health"])


@ttl_cache(ttl_seconds=3600, maxsize=4)
def _fetch_lakehouse_inventory() -> dict[str, Any]:
    con = get_readonly_conn()
    try:
        tables_df = con.execute("SHOW TABLES").fetchdf()
        table_names = [str(x) for x in tables_df.iloc[:, 0].tolist()]
        inventory: list[dict[str, Any]] = []
        total_rows = 0
        for tbl in table_names:
            cnt = int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            cols = len(con.execute(f"DESCRIBE {tbl}").fetchdf())
            total_rows += cnt
            inventory.append({"table_name": tbl, "row_count": cnt, "column_count": cols})

        span = con.execute(
            """
            SELECT MIN(TradeDate) AS min_dt, MAX(TradeDate) AS max_dt, COUNT(DISTINCT Ticker) AS n_tickers
            FROM silver_market_daily
            """
        ).fetchone()
    finally:
        con.close()

    size_mb = round(os.path.getsize(DB_PATH) / (1024 * 1024), 2) if DB_PATH.exists() else 0.0
    return {
        "lakehouse_file": DB_PATH.name,
        "lakehouse_size_mb": size_mb,
        "total_tables": len(inventory),
        "total_rows": total_rows,
        "asset_count": int(span[2]) if span else 0,
        "date_start": str(span[0])[:10] if span and span[0] else None,
        "date_end": str(span[1])[:10] if span and span[1] else None,
        "tables": inventory,
    }


@ttl_cache(ttl_seconds=3600, maxsize=4)
def _fetch_assets_catalog() -> dict[str, Any]:
    con = get_readonly_conn()
    try:
        df = con.execute("SELECT * FROM dim_assets ORDER BY Layer, Ticker").fetchdf()
    finally:
        con.close()

    records = df_to_records(df)
    by_layer: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        lyr = str(row.get("Layer", "Other"))
        by_layer.setdefault(lyr, []).append(row)

    return {
        "total_assets": len(records),
        "layers": list(by_layer.keys()),
        "assets": records,
        "by_layer": by_layer,
    }


@router.get("/api/health")
def health_check() -> dict[str, Any]:
    """Ultra-fast Cloud Run liveness & read-only DuckDB readiness probe."""
    t0 = time.perf_counter()
    try:
        con = get_readonly_conn()
        try:
            n_assets = int(con.execute("SELECT COUNT(*) FROM dim_assets").fetchone()[0])
        finally:
            con.close()
        return make_api_response(
            {
                "status": "ok",
                "service": "global-quant-watchdog",
                "duckdb_ready": True,
                "assets_loaded": n_assets,
                "compliance_mode": "100% Public EOD Data — Educational Quantitative Analytics Only",
            },
            t0,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Lakehouse unavailable: {exc}") from exc


@router.get("/api/meta/lakehouse-health")
def lakehouse_health() -> dict[str, Any]:
    """Returns DuckDB table row counts, file footprint, coverage dates, and live TTL cache stats."""
    t0 = time.perf_counter()
    data = dict(_fetch_lakehouse_inventory())
    data["cache_telemetry"] = get_cache_telemetry()
    data["notes"] = {
        "table_summary": (
            f"Read-only DuckDB Lakehouse ({data['lakehouse_size_mb']} MB, {data['total_tables']} tables, "
            f"{data['total_rows']:,} rows across {data['asset_count']} global assets from {data['date_start']} to {data['date_end']})."
        )
    }
    return make_api_response(data, t0)


@router.get("/api/meta/assets")
def get_assets(layer: str | None = None) -> dict[str, Any]:
    """Returns the verified 35-asset global taxonomy (optionally filtered by Layer)."""
    t0 = time.perf_counter()
    cat = _fetch_assets_catalog()
    if layer:
        filtered = cat["by_layer"].get(layer, [])
        return make_api_response({"layer": layer, "count": len(filtered), "assets": filtered}, t0)
    return make_api_response(cat, t0)


@router.get("/api/meta/dmaic-status")
def get_dmaic_status() -> dict[str, Any]:
    """Structured 5-Phase Six Sigma DMAIC Governance Tracker for Tab 4."""
    t0 = time.perf_counter()
    inv = _fetch_lakehouse_inventory()
    phases = [
        {
            "phase": "1. Define",
            "artifact": "docs_consulting/01_DMAIC_Project_Charter.md",
            "status": "COMPLETE",
            "headline_metric": "35 Global Assets · 5 Regions · < 250 ms CTQ · $0 Cloud Budget",
            "takeaway": "Locked Top-5 Global Markets + 6 Macro Gauges + 5 Sectors + 6 Bellwethers with strict T-1 anti-leakage charter.",
        },
        {
            "phase": "2. Measure",
            "artifact": "docs_consulting/02_DMAIC_Measure_Baseline.md",
            "status": "COMPLETE",
            "headline_metric": f"{inv['lakehouse_size_mb']} MB DuckDB · 0.0000% Leakage · 106,100 Daily Bars",
            "takeaway": "Verified 100% causal T-1 Western-to-East alignment (max_diff = 0.0) and zero duplicate (TradeDate, Ticker) keys.",
        },
        {
            "phase": "3. Analyze",
            "artifact": "docs_consulting/03_DMAIC_Analyze_Root_Cause.md",
            "status": "COMPLETE",
            "headline_metric": "7 Standalone Analytics · +0.186 ETF Panic Contagion · 85.7% Whipsaw Cut",
            "takeaway": "Proved cross-border panic contagion, Wall Street -> Asia Granger lead-lag, and Six Sigma cooldown COPQ savings.",
        },
        {
            "phase": "4. Improve",
            "artifact": "docs_consulting/04_DMAIC_Improve_Log.md",
            "status": "COMPLETE",
            "headline_metric": "9 Standalone Models · M6 v2 AUC +0.319 Rescue · M8 0.0 Whipsaw DPMO (6.0σ)",
            "takeaway": "Delivered Models 1–9 (Turbulence, GARCH, HMM, IsoForest, PCA/KMeans, Monotonic XGB+SHAP, India Ridge, Backtester, Companion).",
        },
        {
            "phase": "5. Control",
            "artifact": "docs_consulting/05_DMAIC_Control_and_Damage_Control.md",
            "status": "ACTIVE (PHASE C)",
            "headline_metric": "FastAPI TTL Cache + Dark 4-Tab Console + Daily BI + Cloud Run Scale-to-Zero",
            "takeaway": "Automated SPC control charts, unified multi-model turmoil gauge, drift fallbacks, and $0/mo Cloud Run guardrails.",
        },
    ]
    return make_api_response(
        {
            "phases": phases,
            "compliance_disclaimer": (
                "Educational Quantitative Risk & Macro Analytics ONLY — Built on 100% public market data. "
                "Does NOT constitute personalized SEBI/SEC investment advice."
            ),
        },
        t0,
    )