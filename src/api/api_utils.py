"""
Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
Phase C — FastAPI Shared Utilities (`src/api/api_utils.py`)

Provides:
  1. get_readonly_conn() : Read-only DuckDB 2.0.1 lakehouse connection helper
  2. sanitize_for_json() : Recursively converts Pandas DataFrames, Series, NumPy scalars,
                           Timestamps, and non-finite floats (NaN/Inf -> None) into strict RFC-8259 JSON
  3. df_to_records()     : Fast DataFrame -> list[dict] JSON converter
  4. ttl_cache()         : Thread-safe, memory-bounded (maxsize) TTL cache decorator keeping
                           warm FastAPI endpoints well below our < 250 ms Six Sigma CTQ
  5. make_api_response() : Standardized API envelope attaching exact server latency_ms
"""

from __future__ import annotations

import functools
import math
import threading
import time
from collections import OrderedDict
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "global_quant_lakehouse.duckdb"

# Registry of all decorated TTL caches so /api/meta/cache-stats can audit hit rates live
_CACHE_REGISTRY: dict[str, dict[str, Any]] = {}


def get_readonly_conn() -> duckdb.DuckDBPyConnection:
    """Opens a safe read-only DuckDB connection to data/global_quant_lakehouse.duckdb."""
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB lakehouse not found at {DB_PATH}. Run src/pipeline/build_quant_lakehouse.py first."
        )
    return duckdb.connect(str(DB_PATH), read_only=True)


def df_to_records(df: pd.DataFrame | None, max_rows: int | None = None) -> list[dict[str, Any]]:
    """Converts a Pandas DataFrame into strict JSON-safe list[dict] with NaN/Inf -> None."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return []
    work = df.tail(max_rows).copy() if (max_rows is not None and len(df) > max_rows) else df.copy()
    records = work.to_dict(orient="records")
    return sanitize_for_json(records)


def matrix_df_to_heatmap(df: pd.DataFrame | None) -> dict[str, Any]:
    """Converts a square Pandas matrix DataFrame into Plotly-ready {x, y, z, rows} JSON."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return {"x": [], "y": [], "z": [], "rows": []}
    x_labels = [str(c) for c in df.columns]
    y_labels = [str(i) for i in df.index]
    z_vals = sanitize_for_json(df.to_numpy().tolist())
    flat_rows = df_to_records(df.reset_index().rename(columns={"index": "RowLabel"}))
    return {"x": x_labels, "y": y_labels, "z": z_vals, "rows": flat_rows}


def sanitize_for_json(obj: Any) -> Any:
    """Recursively converts DataFrames, NumPy/Pandas types, and NaN/Inf into strict JSON."""
    if obj is None:
        return None
    if isinstance(obj, pd.DataFrame):
        return df_to_records(obj)
    if isinstance(obj, pd.Series):
        return sanitize_for_json(obj.to_list())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()[:10] if isinstance(obj, date) and not isinstance(obj, datetime) else obj.isoformat()
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(item) for item in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_for_json(item) for item in obj]
    if pd.isna(obj):
        return None
    return obj


def ttl_cache(ttl_seconds: int = 3600, maxsize: int = 64) -> Callable:
    """
    Thread-safe, LRU-bounded in-memory TTL cache decorator.
    Protects Google Cloud Run's free 1 GiB RAM ceiling via `maxsize` while delivering < 15 ms warm responses.
    """

    def decorator(func: Callable) -> Callable:
        cache_name = f"{func.__module__}.{func.__name__}"
        store: OrderedDict[Any, tuple[float, Any]] = OrderedDict()
        lock = threading.Lock()
        stats = {"hits": 0, "misses": 0, "ttl_seconds": ttl_seconds, "maxsize": maxsize}
        _CACHE_REGISTRY[cache_name] = {"stats": stats, "store": store, "lock": lock}

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            key = (args, tuple(sorted(kwargs.items())))
            now = time.time()
            with lock:
                entry = store.get(key)
                if entry is not None and (now - entry[0] < ttl_seconds):
                    store.move_to_end(key)
                    stats["hits"] += 1
                    return entry[1]
                stats["misses"] += 1

            result = func(*args, **kwargs)
            with lock:
                store[key] = (time.time(), result)
                store.move_to_end(key)
                while len(store) > maxsize:
                    store.popitem(last=False)
            return result

        def cache_clear() -> None:
            with lock:
                store.clear()

        wrapper.cache_clear = cache_clear  # type: ignore[attr-defined]
        return wrapper

    return decorator


def get_cache_telemetry() -> dict[str, Any]:
    """Returns live hit/miss counts across all registered FastAPI TTL caches."""
    total_hits = 0
    total_misses = 0
    total_entries = 0
    details: list[dict[str, Any]] = []
    for name, meta in _CACHE_REGISTRY.items():
        with meta["lock"]:
            st = meta["stats"]
            entries = len(meta["store"])
            total_hits += st["hits"]
            total_misses += st["misses"]
            total_entries += entries
            details.append(
                {
                    "endpoint_fn": name.split(".")[-1],
                    "entries": entries,
                    "hits": st["hits"],
                    "misses": st["misses"],
                    "ttl_seconds": st["ttl_seconds"],
                }
            )
    total_reqs = total_hits + total_misses
    hit_rate = round((total_hits / total_reqs) * 100.0, 1) if total_reqs > 0 else 0.0
    return {
        "total_cached_entries": total_entries,
        "total_hits": total_hits,
        "total_misses": total_misses,
        "hit_rate_pct": hit_rate,
        "caches": details,
    }


def make_api_response(payload: dict[str, Any], started_at: float) -> dict[str, Any]:
    """Wraps sanitized endpoint output with standardized latency_ms metadata."""
    latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
    clean = sanitize_for_json(payload)
    if isinstance(clean, dict):
        clean["_meta"] = {
            "latency_ms": latency_ms,
            "ctq_target_ms": 250.0,
            "ctq_pass": latency_ms < 250.0,
        }
    return clean