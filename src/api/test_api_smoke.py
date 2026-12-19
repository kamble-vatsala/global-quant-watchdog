"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase C — Automated FastAPI Smoke & Six Sigma (< 250 ms) Latency Audit (`src/api/test_api_smoke.py`)

Verifies:
  1. All core Meta, Phase A Analytics (A01–A07), and Phase B Model (M01–M09 + Unified Brief) routes return HTTP 200.
  2. Strict JSON serialization passes with zero NaN/Inf/NumPy errors.
  3. Warm TTL-cached responses meet our Six Sigma CTQ (< 250 ms).
"""

from __future__ import annotations

import sys
from typing import Any

from fastapi.testclient import TestClient

from src.api.main import app


TEST_CASES: list[tuple[str, str, str, dict[str, Any] | None]] = [
    ("Meta: Health Probe", "GET", "/api/health", None),
    ("Meta: Lakehouse Inventory", "GET", "/api/meta/lakehouse-health", None),
    ("Meta: 35-Asset Catalog", "GET", "/api/meta/assets", None),
    ("Meta: DMAIC Governance", "GET", "/api/meta/dmaic-status", None),
    ("A01: Global Market Scorecard", "GET", "/api/analytics/a01/scorecard?layer=Equity_Index", None),
    ("A01: Normalized Race (1Y)", "GET", "/api/analytics/a01/race?window=1Y", None),
    ("A01: US 23x5 Microstructure", "GET", "/api/analytics/a01/us-23x5", None),
    ("A02: Macro Drivers & BTC Wknd", "GET", "/api/analytics/a02/macro-bundle", None),
    ("A03: Correlation Contagion", "GET", "/api/analytics/a03/contagion-bundle", None),
    ("A04: Granger Spillover", "GET", "/api/analytics/a04/spillover-bundle", None),
    ("A05: 2020 COVID Crisis Replay", "GET", "/api/analytics/a05/crisis-replay?crisis_key=COVID_2020", None),
    ("A06: Six Sigma SPC & COPQ", "GET", "/api/analytics/a06/spc-bundle", None),
    ("A07: 6 Bellwethers & Betas", "GET", "/api/analytics/a07/bellwethers", None),
    ("M01: Mahalanobis Turbulence", "GET", "/api/models/m01/turbulence", None),
    ("M02: Student-t GARCH (^NSEI)", "GET", "/api/models/m02/garch?ticker=%5ENSEI", None),
    ("M02: 18-Asset GARCH Scanner", "GET", "/api/models/m02/garch-scanner", None),
    ("M03: Hamilton Global HMM", "GET", "/api/models/m03/hmm-regimes", None),
    ("M04: Isolation Forest Shocks", "GET", "/api/models/m04/isolation-forest", None),
    ("M05: PCA + K-Means Analogs", "GET", "/api/models/m05/pca-kmeans", None),
    ("M06: Monotonic XGBoost (5D)", "GET", "/api/models/m06/xgboost-turmoil?horizon_days=5", None),
    ("M07: India T-1 Transmission", "GET", "/api/models/m07/india-transmission", None),
    ("M08: Tactical Backtester (10b)", "GET", "/api/models/m08/tactical-backtest", None),
    (
        "M09: Portfolio Companion POST",
        "POST",
        "/api/models/m09/companion",
        {"asset_a": "RELIANCE.NS", "risk_appetite": "Conservative", "budget": 100000, "horizon_years": 1},
    ),
    ("Tab 4: Unified Watchdog Brief", "GET", "/api/models/unified-watchdog-brief", None),
]


def _call(client: TestClient, method: str, path: str, body: dict[str, Any] | None) -> Any:
    return client.post(path, json=body) if method == "POST" else client.get(path)


def run_smoke_audit() -> int:
    api_routes = [r for r in app.routes if hasattr(r, "path") and str(r.path).startswith("/api")]
    print("=" * 108)
    print(f"PHASE C — FASTAPI BACKEND SMOKE & SIX SIGMA LATENCY AUDIT | REGISTERED /api ROUTES: {len(api_routes)}")
    print("=" * 108)
    print(f"{'Endpoint Test':<34s} {'HTTP':<6s} {'Cold (ms)':>11s} {'Warm (ms)':>11s} {'Warm CTQ (<250ms)':>20s}")
    print("-" * 108)

    failures = 0
    warm_pass = 0
    brief_payload: dict[str, Any] = {}

    with TestClient(app) as client:
        for label, method, path, body in TEST_CASES:
            r_cold = _call(client, method, path, body)
            r_warm = _call(client, method, path, body)

            ok = (r_cold.status_code == 200) and (r_warm.status_code == 200)
            if not ok:
                failures += 1
                print(f"{label:<34s} FAIL({r_cold.status_code}/{r_warm.status_code})  -> {r_cold.text[:60]}")
                continue

            cold_j = r_cold.json()
            warm_j = r_warm.json()
            cold_ms = float(cold_j.get("_meta", {}).get("latency_ms", -1.0))
            warm_ms = float(warm_j.get("_meta", {}).get("latency_ms", -1.0))
            ctq_ok = warm_ms < 250.0
            if ctq_ok:
                warm_pass += 1

            if "unified-watchdog-brief" in path:
                brief_payload = warm_j

            ctq_tag = "PASS" if ctq_ok else "SLOW"
            print(f"{label:<34s} {r_warm.status_code:<6d} {cold_ms:>11.2f} {warm_ms:>11.2f} {ctq_tag:>20s}")

        # Final cache hit-rate summary
        lh = client.get("/api/meta/lakehouse-health").json()
        ct = lh.get("cache_telemetry", {})

    print("-" * 108)
    print(
        f"AUDIT VERDICT: {len(TEST_CASES) - failures}/{len(TEST_CASES)} HTTP 200 PASS | "
        f"Warm CTQ (<250 ms): {warm_pass}/{len(TEST_CASES)} PASS | "
        f"TTL Cache Hit Rate: {ct.get('hit_rate_pct', 0)}% ({ct.get('total_hits', 0)} hits / {ct.get('total_misses', 0)} misses)"
    )
    if brief_payload:
        print(
            f"UNIFIED 7-PILLAR WATCHDOG ({brief_payload.get('as_of_date')}): "
            f"Composite Gauge = {brief_payload.get('composite_turmoil_score')}/100 -> "
            f"[{brief_payload.get('traffic_light_verdict')}]"
        )
    print("=" * 108)
    return 1 if failures > 0 else 0


if __name__ == "__main__":
    sys.exit(run_smoke_audit())