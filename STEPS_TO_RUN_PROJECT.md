# Running HydroAudit-Hybrid (v8 · Full-Stack Web Platform v2.6)

## 1. Install Dependencies & Start the Web Platform
```bash
pip install -r requirements.txt
python run_pipeline.py verify    # SHA-256 checks on data/raw
python run_pipeline.py test      # verify 96/96 pytest passing across 19 modules
python run_pipeline.py serve     # starts FastAPI + modular PWA on http://127.0.0.1:8000
```

Open in Chrome or Edge:
- **Interactive Dashboard & 3D Simulator:** `http://127.0.0.1:8000/`
- **Grouped OpenAPI 3.1 / Swagger Docs:** `http://127.0.0.1:8000/docs`
- **SQLite WAL & Cache Stats:** `http://127.0.0.1:8000/db/stats`
- **Live SSE Event Stream:** `http://127.0.0.1:8000/stream/events`
- **PWA Manifest & Service Worker:** `http://127.0.0.1:8000/manifest.json` and `/sw.js`

*(Note: Because the dashboard uses modular ES/CSS assets under `/static/`, live SSE, and a PWA Service Worker, always access it via `http://127.0.0.1:8000/` rather than opening the HTML file via `file://`.)*

## 2. Full ML Pipeline & Audit Commands
```bash
python run_pipeline.py all       # verify, train, report, audit, paper, dashboard, scorecard, summary
python run_pipeline.py check     # regression guard against config/baseline_scorecard.json
python run_pipeline.py db        # print SQLite WAL table row counts & migration status
```
Individual stages: `verify`, `train`, `report`, `audit`, `paper`, `dashboard`, `scorecard`, `summary`, `nws`, `blend`, `monitor`, `db`, `test`, `serve`.

## 3. REST API, Async Jobs & Live SSE Examples
`uvicorn src.api.app:app --reload --port 8000`
`http://127.0.0.1:8000/`
```bash
# Health & SQLite WAL status
curl "http://127.0.0.1:8000/health"
curl "http://127.0.0.1:8000/db/stats"

# Historical storm replay & live forecast issuance
curl "http://127.0.0.1:8000/forecast/replay?issue_time_utc=2025-02-04T18:00:00"
curl -X POST "http://127.0.0.1:8000/forecast/issue" -H "Content-Type: application/json" -d @request.json

# Trigger non-blocking async shadow refresh (HTTP 202) & inspect jobs
curl -X POST "http://127.0.0.1:8000/shadow/refresh/async"
curl "http://127.0.0.1:8000/jobs"

# Fire a live demo SSE threshold alert to all connected browsers
curl -X POST "http://127.0.0.1:8000/alerts/test" -H "Content-Type: application/json" -d '{"stage_ft": 34.8}'
```
`Invoke-RestMethod -Method Post http://127.0.0.1:8000/alerts/test -ContentType "application/json" -Body '{"stage_ft": 34.8, "driver": "+12h 90% Upper (Demo)"}'`

`/forecast/issue` requires `>= 336` contiguous hourly records (`time_utc, gue_h, gue_q, hea_h, hea_q, hop_h, hop_q, cal_h, rain_mm`) plus optional QPF fields (`qpf_6h, qpf_12h, qpf_24h, qpf_age_h`). It abstains on stale/short/spiked target data and falls back to `DEGRADED_stage_plus_rain_fallback` when upstream gauges are unavailable.

## 4. Testing Offline-First PWA Mode
1. Visit `http://127.0.0.1:8000/` and click **Install App** (top-right) to install the standalone desktop PWA.
2. Open Chrome DevTools → **Application → Service Workers** (confirm `sw.js` is activated) → check **Offline** and reload.
3. Verify the amber **Offline Mode — Storm Resilience Active** banner appears and cached API/shell assets return `200 (ServiceWorker)`.

## 5. Automated Hourly Live Shadow-Mode Monitoring (Windows)
```powershell
python tools/live_shadow_runner.py --once
powershell -ExecutionPolicy Bypass -File tools/register_shadow_task.ps1
```
Persists prospective hourly forecasts into `data/hydroaudit.db` (SQLite WAL), `logs/shadow_forecasts.csv`, and `logs/api_access.jsonl`.

## 6. Quality Gate & Repo Cleanup
```powershell
python run_pipeline.py baseline     # lock a newly verified baseline scorecard
python run_pipeline.py check        # blocks (exit 1) on test, hash, gate, or score regressions
python run_pipeline.py check --fast # tests + data hashes + staleness only
python run_pipeline.py monitor      # health, PSI input drift, rating-curve shift advisory
powershell -ExecutionPolicy Bypass -File tools/cleanup_repo.ps1
```
