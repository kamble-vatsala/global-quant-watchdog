"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase C — Unified Modular FastAPI Application Entrypoint (`src/api/main.py`)

Includes:
  - Single-threaded BLAS guard (prevents OpenBLAS/MKL thread-pool spinlock contention in worker threads)
  - Non-blocking background daemon warmup so Cloud Run health probes respond in < 100 ms while
    pre-heating all 9 models in memory for < 5 ms warm UI clicks
  - Mounts router_meta, router_analytics, router_models, and frontend/ static files
"""

from __future__ import annotations

import os

# Prevent OpenBLAS/MKL/OMP thread spinlock contention inside FastAPI worker threads
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import threading
import warnings
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.api_utils import PROJECT_ROOT
from src.api.router_analytics import (
    _cached_a01_23x5,
    _cached_a01_animation,
    _cached_a01_race,
    _cached_a01_scorecard,
    _cached_a02_macro_bundle,
    _cached_a03_contagion_bundle,
    _cached_a04_spillover_bundle,
    _cached_a05_matrix,
    _cached_a06_spc_bundle,
    _cached_a07_bellwethers,
    router as analytics_router,
)
from src.api.router_meta import _fetch_assets_catalog, _fetch_lakehouse_inventory, router as meta_router
from src.api.router_models import _build_unified_watchdog_brief, router as models_router

warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")

FRONTEND_DIR = PROJECT_ROOT / "frontend"


def _background_prewarm() -> None:
    """Pre-warms default analytics & 9-model caches in a daemon thread so user clicks hit < 5 ms."""
    try:
        _cached_a02_macro_bundle(365, 0.05)
        _cached_a03_contagion_bundle("indices_2d", 20.0, 60)
        _cached_a04_spillover_bundle(3)
        _cached_a05_matrix()
        _cached_a06_spc_bundle("Equity_Index", 10.0)
        _cached_a07_bellwethers(365)
        _build_unified_watchdog_brief()
    except Exception as exc:
        print(f"[Background Prewarm Notice] {exc}")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Primes lightweight DuckDB metadata synchronously, then pre-warms heavy ML models in background."""
    try:
        _fetch_lakehouse_inventory()
        _fetch_assets_catalog()
        _cached_a01_scorecard("Equity_Index", 0.0)
        _cached_a01_race(None, "1Y", None, None)
        _cached_a01_animation(None)
        _cached_a01_23x5()
        threading.Thread(target=_background_prewarm, daemon=True, name="quant-prewarm").start()
    except Exception as exc:
        print(f"[Startup Warmup Warning] {exc}")
    yield


app = FastAPI(
    title="Global Top-5 Markets Quant & Turmoil Watchdog API",
    description=(
        "Quantitative Risk, Cross-Market Contagion, 9-Model AI/ML Suite & Six Sigma SPC API "
        "powered by a read-only DuckDB Lakehouse (US, UK/EU, Japan, China/HK & India — 2015–2026). "
        "Educational quantitative analytics only (100% public EOD data). Not investment advice."
    ),
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(meta_router)
app.include_router(analytics_router)
app.include_router(models_router)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_root() -> Any:
    index_html = FRONTEND_DIR / "index.html"
    if index_html.exists():
        return FileResponse(str(index_html))
    return JSONResponse(
        {
            "service": "Global Top-5 Markets Quant & Turmoil Watchdog API",
            "status": "backend_ready",
            "swagger_docs": "/docs",
            "health_check": "/api/health",
        }
    )