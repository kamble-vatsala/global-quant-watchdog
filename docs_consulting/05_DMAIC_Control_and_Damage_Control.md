# Phase 5 (Control): Six Sigma Control Plan, Live MLOps Automation & Damage Control Playbook
**Project:** Global Top-5 Markets Quant & Turmoil Watchdog (`US · UK/EU · Japan · China/HK · India`)  
**Framework:** Lean Six Sigma DMAIC — Control Phase (`05_DMAIC_Control_and_Damage_Control.md`)  
**Compliance Guardrail:** Educational Quantitative Analytics Only — Not Personalized SEBI/SEC Investment Advice.

---

## 1. Executive Control Objective
Prevent post-launch regression across **data freshness, statistical calibration, API latency, and cloud cost** through automated Poka-Yoke (mistake-proofing) quality gates, Shewhart SPC monitoring, and zero-cost cloud guardrails.

---

## 2. Production CTQ Control Matrix

| Control Metric (CTQ) | Target / Spec Limit | Measurement Mechanism | Monitoring Frequency | Escalation / Automated Action |
| :--- | :--- | :--- | :--- | :--- |
| **Lakehouse Freshness** | Latest global EOD close ($\le 1$ trading day lag) | `audit_ground_truth.py` (Audit 1) | Every weekday `22:30 UTC` | GitHub Actions email alert; retains last good BigQuery tables |
| **Schema & Key Integrity** | `0` duplicates, `0` negative/NaN closes, `35/35` assets | `audit_ground_truth.py` (Audit 1) | Every weekday `22:30 UTC` | Non-zero exit blocks BigQuery `WRITE_TRUNCATE` |
| **T-1 Zero-Leakage Guarantee** | Max shift diff `< 1e-12`; `0` non-zero holiday returns | `audit_ground_truth.py` (Audit 4) | Every weekday `22:30 UTC` | Hard CI fail; prevents leaky features entering Models M06–M08 |
| **Warm API Response Latency** | `< 250 ms` (Actual verified: `0.02–2.62 ms`) | `src/api/test_api_smoke.py` | Pre-deploy CI + `/api/meta/lakehouse-health` | Verify `OMP_NUM_THREADS=1` & TTL cache hit rate (`> 60%`) |
| **Whipsaw Defect Rate (DPMO)** | `< 500 DPMO` (`>= 4.8σ`) & Slippage COPQ `< 40 bps/yr` | Module A06 & Model 8 (`10 bps` slippage) | Daily refresh | Enforce 10-day minimum regime hold + 100D SMA trend gate |
| **Model 6 Calibration Drift** | Purged OOS ROC-AUC `> VIX-Only` & Brier `< 0.18` | Model 6 walk-forward benchmark (`bi_mart_05`) | Weekly review | Trigger stationary feature & monotonic constraint re-audit |
| **Monthly Cloud Spend** | Strictly `$0.00 / month` | BigQuery Sandbox + Cloud Run (`min-instances=0`) | Continuous | Hard `max-instances=2` cap + Sandbox no-card billing lock |

---

## 3. Automated MLOps Refresh Architecture (Zero-Touch)
1. **Trigger:** GitHub Actions Cron (`30 22 * * 1-5` UTC) or 1-click manual `workflow_dispatch`.
2. **Ingest & Transform:** `fetch_global_markets.py` $\rightarrow$ `build_quant_lakehouse.py` rebuilds all Silver and Gold causal DuckDB views from 2015 to current EOD.
3. **Six Sigma Quality Gate:** `audit_ground_truth.py` must return **`6/6 PASS`** (`exit 0`). Any upstream Yahoo Finance ticker outage or mathematical drift aborts Step 8 cleanly.
4. **Atomic BI Publish:** `export_bi_marts.py --upload-bq` atomically overwrites all 6 Gold BI Mart tables (`bi_mart_01`–`bi_mart_06`) in BigQuery Sandbox (`WRITE_TRUNCATE`), automatically resetting Sandbox's 60-day table expiration clock and feeding live data into the 4-Page Looker Studio Executive BI Deck.

---

## 4. Dedicated "Damage Control" Playbook (Risk & Failure Recovery)

| Failure Scenario | Early Warning Signal | Immediate Damage Control Action | Long-Term Root-Cause Fix |
| :--- | :--- | :--- | :--- |
| **1. Yahoo Finance API Throttle / Outage** | Step 4 fails or missing ticker in Audit 1 (`< 35/35`) | Quality Gate aborts BigQuery overwrite; Looker Studio continues displaying last verified EOD cleanly | Re-run via manual `workflow_dispatch` 30 min later; retry backoff already built into ingestion |
| **2. Covariate / Regime Shift (e.g., Interest Rate Reset)** | Model 6 TreeSHAP signs invert or Brier rises `> 0.20` | Rely on 7-Pillar Composite consensus (prevents single-model failure) | Keep stationary velocity/Z-score features + monotonic constraints (established in DMAIC v2 rescue) |
| **3. APAC vs. US Exchange Calendar Lag** | US/UK close shows `T`, Tokyo/Mumbai EOD shows `T-1` | Causal `gold_causal_east_features` strictly holds last settled close without forward leakage | Naturally resolves on next trading settlement; no artificial price interpolation allowed |
| **4. Looker Studio Stale Cache** | BigQuery updated, but BI deck shows yesterday's date | Click `⋮ -> Refresh data` in Looker Studio or set Data Freshness to `12 hours` per data source | BigQuery `WRITE_TRUNCATE` + 12-hour Looker freshness window keeps public deck synchronized |
| **5. Cloud Run Cold-Start Timeout / High Memory** | First visit takes `> 15s` or container OOM | Background daemon pre-warm in `src/api/main.py` keeps `/` health probe `< 100 ms`; `OMP_NUM_THREADS=1` prevents CPU spinlock | Allocate `2 GiB` memory / `1 vCPU` on Cloud Run Free Tier (`min-instances=0`, `max-instances=2`) |
| **6. Accidental Credential Exposure** | Secret scanner alert on commit | Immediately delete JSON key in GCP IAM $\rightarrow$ Service Accounts and generate a new key | Enforce `.gitignore` for `*.json` keys; load credentials strictly via GitHub Secrets |