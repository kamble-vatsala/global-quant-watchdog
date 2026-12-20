# =============================================================================
# Project 2B: Global Top-5 Markets Quant & Turmoil Watchdog
# Milestone G — Production Cloud Run Container ($0/mo Scale-to-Zero Ready)
# =============================================================================
FROM python:3.11-slim

# Deterministic, unbuffered Python & single-threaded BLAS (prevents thread spinlocks)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    PORT=8080

WORKDIR /app

# Install minimal runtime dependency required by XGBoost (libgomp.so.1)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Layer-cached dependency install (matches GitHub Actions Python 3.11 runtime)
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

# Copy modular backend, frontend dark-theme UI & DMAIC consulting documentation
COPY src/ /app/src/
COPY frontend/ /app/frontend/
COPY docs_consulting/ /app/docs_consulting/

# Build a fresh, SR 11-7 verified DuckDB lakehouse during image build (fast cold starts)
# and remove temporary Bronze Parquet files afterward to keep the container image lean.
RUN mkdir -p /app/data \
    && python /app/src/pipeline/fetch_global_markets.py \
    && python /app/src/pipeline/build_quant_lakehouse.py \
    && rm -rf /app/data/raw

# Security hardening: run web server strictly as a non-root user
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

# Single worker shares the background-prewarmed 9-model cache cleanly inside 1 GiB RAM
CMD ["sh", "-c", "exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --timeout-keep-alive 30"]