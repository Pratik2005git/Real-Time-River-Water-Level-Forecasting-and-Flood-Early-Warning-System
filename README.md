# Real-Time River Water-Level Forecasting and Flood Early Warning System

**HydroAudit-Hybrid Flood Forecasting & Web Intelligence Platform (Russian River, CA)**

- **Author:** Pratik Dhananjay Lande
- **Email:** pratik.lande005@gmail.com
- **Repository:** https://github.com/Pratik2005git/Real-Time-River-Water-Level-Forecasting-and-Flood-Early-Warning-System

Short-range (`+1 h` to `+24 h`) river stage forecasts for **USGS 11467000** (Russian River at Hacienda Bridge near Guerneville, CA; CNRFC **`RIOC1`**, Action **`31.0 ft`**, Minor Flood **`34.0 ft`**) combining horizon-selective heterogeneous stacking, real CNRFC QPF integration at `+24 h`, Mondrian ACI-CQR conformal intervals, an executable 12-gate scientific audit suite, and a **4-tier full-stack web application** (FastAPI 2.6 / OpenAPI 3.1, SQLite 3.53.4 WAL + `TTLCache`, Real-Time SSE Push Alerts & Async `HTTP 202` Jobs, Offline-First PWA, and a modular 9-tab interactive dashboard with 2D/3D Valley Wave Simulator and Leaflet watershed map).

**Everything reported by this project is computed from `data/raw` by code in `src/`.** Run `python run_pipeline.py all` to regenerate every report, table, figure, and dashboard dataset. `reports/RESULTS.md` is a digest of the latest run (`model_version: 809161e5e77b9ce7`).

## Method in One Paragraph
Hourly UTC dataset (`77,584` observations, `2018-01-01` to `2026-11-07`) from six USGS gauges (15-min instantaneous values; Dry Creek `11465200` with `46.56%` missing and Laguna `11465750` quarantined), two IEM ASOS rain stations (`KSTS`, `KUKI`), and `4,660` real 2018–2026 CNRFC `RNOHD0RSA` basin QPF issuances (`55,920` 6-hour rows). Causal features (trailing windows only; future-perturbation leakage `0.00e+00 ft`), a constrained volume-conserving Muskingum routing + monotonic rating-curve physical prior (`K=16 h, x=0.0, alpha=1.60`, fitted on training data only), and horizon-selective production models:
- **`+1 h, +3 h, +6 h`**: `HeteroStackRegressor` (`HistGBDT + ExtraTrees + Ridge + MLP_64x32` with chronological 65/35 in-train OOF meta-weights) + 4-bin Mondrian ACI-CQR (`gamma=0.025`).
- **`+12 h`**: `FixedTreeStackRegressor` (`0.50 HistGBDT + 0.25 ExtraTrees + 0.25 XGBoost`, zero Ridge) + 4-bin Mondrian ACI-CQR (`gamma=0.025`).
- **`+24 h`**: `HistGradientBoostingRegressor` with promoted real CNRFC `RNOHD0RSA` QPF (`M6_Full_Physics_Plus_Real_QPF`, `-41.7%` flood RMSE, `p=0.016`) + symmetric Mondrian ACI (`gamma=0.010`).

Purged chronological splits: Train `<= 2023-09-30` (`50,368 h`), Calibration WY2024 (`8,784 h`), Test WY2025–2027 (`18,432 h`, `142` flood hours `>=29 ft` across Nov 2024 `37.26 ft`, Feb 2025 `38.74 ft`, and Jan 2026 `32.78 ft`).

## Full-Stack Web Application Architecture (v2.6)
1. **Modular Frontend (`dashboard/static/`)**: Refactored from a `384 KB` single-file HTML prototype into a `98 KB` semantic HTML shell (`dashboard/russian_river_flood_early_warning_dashboard.html`) + external CSS (`hydroaudit.css`) and 5 focused JS modules (`platform-data.js`, `api-client.js`, `app.js`, `realtime.js`, `pwa.js`) served via `/static/{asset_path:path}` with path-traversal protection across 9 interactive tabs.
2. **Hardened FastAPI 2.6 & OpenAPI 3.1 (`src/api/`)**: Grouped Swagger UI (`/docs`), `RequestContextMiddleware` (`X-Request-ID`, `X-Process-Time-Ms`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy: no-referrer`), structured JSON error envelopes, CORS, and `logs/api_access.jsonl` access logging.
3. **SQLite 3.53.4 WAL & `TTLCache` (`src/db/`)**: ACID persistence in `data/hydroaudit.db` (Write-Ahead Logging mode) across 4 relational tables (`shadow_forecasts`, `simulation_scenarios`, `api_request_events`, `background_jobs` + `schema_migrations`) auto-synced with `logs/shadow_forecasts.csv` and `data/simulations/*.json`, fronted by an in-memory `TTLCache` and exposed via `GET /db/stats`.
4. **Real-Time SSE Push & Async Background Jobs (`src/api/realtime.py`)**: `SSEBroker` (`GET /stream/events`) broadcasts `31.0/34.0 ft` threshold alerts and live job progress directly to browsers; `ShadowJobRunner` (`POST /shadow/refresh/async`, returning `HTTP 202`) runs live USGS/QPF ingestion and audit checks non-blocking (`GET /jobs`, `GET /jobs/{job_id}`, `POST /alerts/test`).
5. **Offline-First Storm-Resilient PWA (`dashboard/manifest.json`, `dashboard/sw.js`)**: Installable desktop/mobile Progressive Web App with Network-First + Cache-Fallback (`hydroaudit-shell-v2`) for read APIs and shell assets (bypassing `/stream/`), automatic offline SSE pause, and amber *Offline Mode — Storm Resilience Active* continuity banner.

## Verified Production Status (`v8` Champion)
- **Scorecard (`reports/scorecard.json`):** Overall **`81.35 / 100`** (`0.70 × point 79.48 + 0.15 × calibration 75.62 + 0.15 × gates 95.83`), `model_version: 809161e5e77b9ce7`. `python run_pipeline.py check` returns **`REGRESSION CHECK: PASS`**.
- **Audit Gates & Automated Testing:** **11 PASS, 1 WARN (Gate 12 sample size), 0 FAIL**; **`96 / 96` pytest passing across 19 test modules in `49.74 s`** (covering ML physics, causal leakage, NWS comparison, SQLite WAL + cache, API middleware, SSE + async jobs, PWA, and modular frontend).
- **Test Flood RMSE (`>=29 ft`, `n=142 h`) vs. 4 PyTorch DL Baselines (GRU, LSTM, 1D-CNN, PatchTST-Lite):**
  - `+6 h`: **`0.311 ft`** vs. GRU `0.406`, LSTM `0.579`, 1D-CNN `0.627`, PatchTST-Lite `0.658` (`p=0.005`)
  - `+12 h`: **`0.814 ft`** vs. LSTM `1.026`, GRU `1.226`, PatchTST-Lite `2.003`, 1D-CNN `2.165`
  - `+24 h [QPF]`: **`2.607 ft`** vs. GRU `3.197`, LSTM `4.159`, PatchTST-Lite `4.632`, 1D-CNN `4.928`
- **Head-to-Head vs. Official NWS CNRFC `RIOC1` (`1,015` cycles; `983–985` post-warmup, causal train-period rating curve):**
  - `+1 h`: **`0.063`** vs. NWS `0.875 ft` (**`-92.8%`**, `p=0.001`)
  - `+3 h`: **`0.196`** vs. NWS `0.943 ft` (**`-79.3%`**, `p=0.002`)
  - `+6 h`: **`0.430`** vs. NWS `1.119 ft` (**`-61.6%`**, `p=0.005`)
  - `+12 h`: **`0.868`** vs. NWS `1.550 ft` (**`-44.0%`**, `DM p=0.033`)
  - `+24 h`: **`2.325`** vs. NWS `2.538 ft` (**`-8.4%`**; all-hours `0.782` vs. `0.917 ft`)
- **Calibration & Early Warning:** 90% flood coverage `91.5%` (`+1 h`), `93.0%` (`+3 h`), `94.4%` (`+6 h`), `90.1%` (`+12 h`), `85.9%` (`+24 h`). On Feb 2025 (`38.74 ft`), the `+12 h` upper bound warned **`15.0 h`** before Action (`31.0 ft`) and **`13.0 h`** before Minor Flood (`34.0 ft`).
- **5 Documented Negative Ablations (Audited & Rejected):** Short-lead QPF (`+40%` flood error), ERA5 reanalysis (`77,616 h`, `+24 h` coverage dropped `85.9% → 66.9%`), Lake Sonoma releases (`+19.8%` `+6 h` error, `p=0.022`), log-stage weighting (tail distortion), and linear Ridge at `+12/+24 h` (peak overshoot).
- **Station Identity:** USGS `11467000` (Hacienda Bridge) maps to CNRFC **`RIOC1`** (Action `31.0 ft` / Minor Flood `34.0 ft`), kept distinct from downstream `GUEC1`. This is research software, not a certified government warning system.

## Quickstart & CLI Commands
```bash
pip install -r requirements.txt
python run_pipeline.py verify    # SHA-256 check of data/raw against manifest
python run_pipeline.py all       # verify, train, report, audit, paper, dashboard, scorecard, summary
python run_pipeline.py check     # automated regression gate against config/baseline_scorecard.json
python run_pipeline.py test      # run full 96-test pytest suite across 19 modules
python run_pipeline.py db        # inspect SQLite WAL database stats (data/hydroaudit.db)
python run_pipeline.py serve     # FastAPI + modular PWA dashboard on http://127.0.0.1:8000
```

Additional commands: `nws`, `blend`, `monitor`, `baseline`, `scorecard`, `dashboard`, `tools/live_shadow_runner.py --once`, `tools/register_shadow_task.ps1`.

## Repository Layout
| Path | Purpose |
|---|---|
| `data/raw/` | SHA-256 verified USGS/ASOS files + `source_manifest.json`, optional `cnrfc_deterministic/` and `cnrfc_qpf/` |
| `data/hydroaudit.db` | SQLite 3.53.4 WAL relational database (shadow forecasts, simulations, API events, async jobs) |
| `src/db/` | `database.py` (WAL schema, migrations, CSV/JSON sync) and `cache.py` (`TTLCache`) |
| `src/api/` | `app.py` (FastAPI 2.6 REST + OpenAPI 3.1 + `/static/` + PWA), `middleware.py`, `realtime.py` (`SSEBroker`, `ShadowJobRunner`) |
| `src/data/` | RDB parser, manifest verification, hourly dataset builder, causal features, CNRFC `RNOHD0RSA` QPF parser |
| `src/hydrology/routing.py` | Constrained volume-conserving Muskingum routing + monotonic rating curve |
| `src/models/` | `stacking.py`, `conformal.py` (Mondrian ACI-CQR), `train_and_evaluate.py`, `inference.py`, ablation scripts |
| `src/early_warning/` | Flood-episode evaluator, CNRFC `RIOC1` comparison (`nws_comparison.py`), causal blender (`nws_blend.py`) |
| `src/audit/scientific_auditor.py` | Authenticity, leakage, parity, reproducibility audits, and 12 fail-closed gates |
| `dashboard/` | Modular `russian_river_flood_early_warning_dashboard.html` (`98 KB`), `manifest.json`, `sw.js`, `icons/`, and `static/` (`css/`, `js/`) |
| `tools/` | `live_shadow_runner.py`, `register_shadow_task.ps1`, `benchmark_api.py`, `download_cnrfc_qpf.py`, `cleanup_repo.ps1` |
| `tests/` | **96 passing pytest cases** across **19 test modules** |

## License

Copyright © 2026 [Your Full Legal Name].

All Rights Reserved.

This repository is publicly available for viewing and
academic or portfolio evaluation. Reuse, modification,
redistribution, and commercial use require prior written
permission from the copyright holder.

See the [LICENSE](LICENSE) file for details.
