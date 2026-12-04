#!/usr/bin/env python3
"""FastAPI service. Forecasts come from the trained artifacts in models/ (src.models.inference)."""
from __future__ import annotations

import collections
import hmac
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from functools import lru_cache
from typing import List, Optional

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from src.api.realtime import evaluate_flood_threshold, shadow_job_runner, sse_broker
from src.api.middleware import RequestContextMiddleware
from pydantic import BaseModel, Field

from src.data.loader import BASE_DIR
from src.data.qpf import load_or_build_qpf_features
from src.models.inference import MIN_HISTORY_H, REQUIRED, ForecastService
from src.db import api_cache, get_db
from src.monitoring import request_log

OPENAPI_TAGS = [
    {"name": "Forecasting", "description": "Live and historical river stage forecasting (+1 h to +24 h) with Mondrian conformal uncertainty bands."},
    {"name": "Live Shadow & Telemetry", "description": "Automated and on-demand live USGS/IEM/CNRFC shadow cycles backed by SQLite WAL storage."},
    {"name": "Wave Simulator", "description": "Isolated custom simulation scenario catalog (data/simulations/, 25 MB cap) indexed in SQLite."},
    {"name": "Monitoring & Audit", "description": "Drift monitoring, operational alerts, and 12-gate release audit verification."},
    {"name": "Real-Time & Background Jobs", "description": "Server-Sent Events (SSE) live stream, non-blocking background refresh jobs, and threshold push alerts."},
    {"name": "System & Database", "description": "Service health, SQLite WAL & TTL cache telemetry, and the dual-audience web portal."},
]

app = FastAPI(
    title="HydroAudit Hybrid Flood API",
    version="2.6",
    description=(
        "Audited, physics-informed river flood forecasting API for the Russian River at Hacienda Bridge "
        "(USGS 11467000 / CNRFC RIOC1). Features SQLite WAL storage, TTL caching, fail-closed inference, "
        "X-Request-ID tracing, and structured JSON access logs."
    ),
    openapi_tags=OPENAPI_TAGS,
)

_cors_origins = [
    o.strip() for o in os.environ.get("HYDRO_CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
)
ACCESS_LOG = BASE_DIR / "logs" / "api_access.jsonl"
app.add_middleware(RequestContextMiddleware, access_log_path=ACCESS_LOG)


@app.exception_handler(HTTPException)
async def _http_exception_handler(request: Request, exc: HTTPException):
    rid = getattr(request.state, "request_id", None)
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "status_code": exc.status_code, "request_id": rid},
        headers=exc.headers,
    )
_service: Optional[ForecastService] = None
DASHBOARD = BASE_DIR / "dashboard" / "russian_river_flood_early_warning_dashboard.html"
GATE_REPORT = BASE_DIR / "reports" / "gate_report.json"


class RateLimiter:
    """Thread-safe sliding-window rate limiter (per-client RPM; set max_rpm <= 0 to disable)."""
    def __init__(self, max_rpm: int = 120, window_s: float = 60.0):
        self.max_rpm = int(max_rpm)
        self.window_s = float(window_s)
        self._hits: dict[str, collections.deque] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None, max_rpm: int | None = None) -> tuple[bool, float]:
        t = time.monotonic() if now is None else float(now)
        cutoff = t - self.window_s
        with self._lock:
            if max_rpm is not None:
                self.max_rpm = int(max_rpm)
            if self.max_rpm <= 0:
                return True, 0.0
            # Evict idle client keys periodically to bound memory
            if len(self._hits) > 1024:
                stale_keys = [k for k, dq in self._hits.items() if not dq or dq[-1] <= cutoff]
                for k in stale_keys:
                    del self._hits[k]
            q = self._hits.setdefault(key, collections.deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_rpm:
                retry_after = max(0.1, self.window_s - (t - q[0]))
                return False, retry_after
            q.append(t)
            return True, 0.0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


_rate_limiter = RateLimiter(max_rpm=int(os.environ.get("HYDRO_RATE_LIMIT_RPM", "120")))


def verify_api_key(authorization: str | None, x_api_key: str | None, expected: str | None = None) -> bool:
    """Constant-time check against HYDRO_API_KEY (returns True when auth is disabled / unset)."""
    secret = expected if expected is not None else os.environ.get("HYDRO_API_KEY", "").strip()
    if not secret:
        return True
    token = (x_api_key or "").strip()
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    return bool(token) and hmac.compare_digest(token, secret)


def _guard(request: Request) -> None:
    """Optional API-key auth (when HYDRO_API_KEY is set) + sliding-window rate limiting."""
    if not verify_api_key(request.headers.get("authorization"), request.headers.get("x-api-key")):
        raise HTTPException(status_code=401, detail="invalid or missing API key")
    rpm_env = os.environ.get("HYDRO_RATE_LIMIT_RPM")
    rpm_override = int(rpm_env) if rpm_env is not None else None
    client_ip = request.client.host if request.client else "local"
    ok, retry_after = _rate_limiter.allow(client_ip, max_rpm=rpm_override)
    if not ok:
        raise HTTPException(status_code=429, detail="rate limit exceeded", headers={"Retry-After": f"{retry_after:.1f}"})


def service() -> ForecastService:
    global _service
    if _service is None:
        _service = ForecastService()
    return _service


class HourlyRecord(BaseModel):
    time_utc: str
    gue_h: Optional[float] = None
    gue_q: Optional[float] = None
    hea_h: Optional[float] = None
    hea_q: Optional[float] = None
    hop_h: Optional[float] = None
    hop_q: Optional[float] = None
    cal_h: Optional[float] = None
    rain_mm: Optional[float] = None
    # Optional causal CNRFC QPF features used at +24h (when omitted, HistGBDT handles NaN natively)
    qpf_6h: Optional[float] = None
    qpf_12h: Optional[float] = None
    qpf_24h: Optional[float] = None
    qpf_age_h: Optional[float] = None


MAX_RECORDS = 2160        # 90 days of hourly telemetry
MAX_SPAN_HOURS = 2160     # guard df.asfreq("1h") against memory exhaustion


class IssueRequest(BaseModel):
    records: List[HourlyRecord]       # contiguous hourly history, oldest first; last record = issue time
    now_utc: Optional[str] = None     # wall-clock time for the staleness check (defaults to server UTC if HYDRO_ENFORCE_SERVER_CLOCK=1)
    alpha: float = Field(default=0.10, gt=0.0, lt=1.0)


@lru_cache(maxsize=1)
def _stored_hourly() -> pd.DataFrame:
    from src.data.loader import build_hourly_dataset
    df = build_hourly_dataset()
    qf = load_or_build_qpf_features(df.index, BASE_DIR)
    if qf is not None:
        df = pd.concat([df, qf], axis=1)
    return df


def _finish(endpoint: str, t0: float, out: dict | None = None, error: str | None = None, n_records: int | None = None, rid: str | None = None, skip_log: bool = False) -> dict | None:
    """Strip internal fields, attach the request id and write one log line (no personal data)."""
    rid = rid or request_log.new_request_id()
    ev = {"request_id": rid, "endpoint": endpoint, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "n_records": n_records}
    if error:
        ev.update(status="REJECTED", reason=error)
    elif out is not None:
        inputs = out.pop("_inputs", None)
        out["request_id"] = rid
        ev.update(status=out.get("status"), reason=out.get("reason"), mode=out.get("mode"), model_version=out.get("model_version"), issue_time_utc=out.get("issue_time_utc"),
                  current_stage_ft=out.get("current_stage_ft"), ood_extrapolation_warning=out.get("ood_extrapolation_warning"), inputs=inputs,
                  forecasts=[{k: f[k] for k in ("horizon_h", "target_time_utc", "stage_ft", "lower_ft", "upper_ft")} for f in out.get("forecasts", [])])
    if not skip_log:
        request_log.log_event(ev)
        try:
            get_db(BASE_DIR).log_api_event(ev)
        except Exception:
            pass
        api_cache.invalidate_prefix("monitoring:")
    return out


@app.get("/monitoring/status", dependencies=[Depends(_guard)], tags=["Monitoring & Audit"])
def monitoring_status():
    """Service health and input-drift summary computed from the request log (cached 10s)."""
    def _load():
        from src.monitoring.drift import monitoring_report
        return monitoring_report(request_log.read_events())
    return api_cache.get_or_set("monitoring:status", _load, ttl_s=10.0)


@app.get("/monitoring/alerts", dependencies=[Depends(_guard)], tags=["Monitoring & Audit"])
def monitoring_alerts():
    """Active operational alerts from the current monitoring report (cached 10s)."""
    def _load():
        from src.monitoring.drift import monitoring_report
        rep = monitoring_report(request_log.read_events())
        return {"alerts": rep["alerts"], "n_alerts": len(rep["alerts"]), "service": rep["service"]}
    return api_cache.get_or_set("monitoring:alerts", _load, ttl_s=10.0)


@app.get("/health", tags=["System & Database"])
def health():
    s = service()
    return {
        "status": "ok" if s.available else "degraded",
        "model_artifacts_loaded": s.available,
        "model_version": getattr(s, "version", None),
        "min_history_hours": MIN_HISTORY_H,
        "required_columns": REQUIRED,
        "auth_enabled": bool(os.environ.get("HYDRO_API_KEY", "").strip()),
        "rate_limit_rpm": _rate_limiter.max_rpm,
        "db_ready": True,
        "cache_hit_rate": api_cache.stats()["hit_rate"],
        "sse_subscribers": sse_broker.subscriber_count,
    }


@app.get("/db/stats", tags=["System & Database"])
def db_stats():
    """Return SQLite WAL database status, table row counts, and live TTL cache telemetry."""
    db = get_db(BASE_DIR)
    db.sync_shadow_csv(SHADOW_CSV)
    db.sync_simulations_dir(SIMULATIONS_DIR)
    return {"db": db.stats(), "cache": api_cache.stats()}


@app.get("/audit/status", tags=["Monitoring & Audit"])
def audit_status():
    if not GATE_REPORT.exists():
        raise HTTPException(404, "gate_report.json not found; run `python run_pipeline.py all`")
    def _load():
        g = json.loads(GATE_REPORT.read_text())
        return {"generated_at_utc": g.get("generated_at_utc"), "counts": g.get("counts"),
                "gates": [{k: x[k] for k in ("gate", "name", "status")} for x in g["gates"]]}
    return api_cache.get_or_set("audit:status", _load, ttl_s=60.0)


@app.post("/forecast/issue", dependencies=[Depends(_guard)], tags=["Forecasting"])
def forecast_issue(req: IssueRequest, request: Request):
    t0 = time.perf_counter(); rid = request_log.new_request_id()
    # Prevent external callers from bypassing audit logging unless explicitly enabled server-side
    allow_skip = os.environ.get("HYDRO_ALLOW_SKIP_LOG", "").strip() == "1"
    skip_log = allow_skip and (request.headers.get("x-hydro-skip-log") == "1")
    def reject(msg):
        _finish("/forecast/issue", t0, error=msg, n_records=len(req.records), rid=rid, skip_log=skip_log)
        raise HTTPException(422, msg)
    if not req.records:
        reject("records must not be empty")
    if len(req.records) > MAX_RECORDS:
        reject(f"records count {len(req.records)} exceeds maximum {MAX_RECORDS}")
    df = pd.DataFrame([r.model_dump() for r in req.records])
    try:
        df.index = pd.to_datetime(df.pop("time_utc"))
    except Exception:
        reject("time_utc must be ISO-8601")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        reject("records must be strictly increasing in time")
    span_h = (df.index[-1] - df.index[0]).total_seconds() / 3600.0
    if span_h > MAX_SPAN_HOURS:
        reject(f"records time span ({span_h:.1f} h) exceeds maximum {MAX_SPAN_HOURS} h")
    now_ts = None
    if req.now_utc is not None:
        try:
            now_ts = pd.Timestamp(req.now_utc)
        except Exception:
            reject("now_utc must be ISO-8601")
    elif os.environ.get("HYDRO_ENFORCE_SERVER_CLOCK", "").strip() == "1":
        now_ts = pd.Timestamp.now(tz="UTC").tz_localize(None)
    df = df.asfreq("1h")              # make gaps explicit (NaN rows)
    try:
        out = service().issue(df, now=now_ts, alpha=req.alpha)
    except ValueError as ve:
        reject(str(ve))
    except Exception as e:             # never leak a stack trace; log and fail closed
        _finish("/forecast/issue", t0, error=f"internal error: {type(e).__name__}", n_records=len(df), rid=rid, skip_log=skip_log)
        raise HTTPException(500, "internal error while issuing forecast")
    return _finish("/forecast/issue", t0, out=out, n_records=len(df), rid=rid, skip_log=skip_log)


@app.get("/forecast/replay", dependencies=[Depends(_guard)], tags=["Forecasting"])
def forecast_replay(issue_time_utc: str = Query(..., description="e.g. 2025-02-14T00:00:00")):
    """Issue a forecast as of a historical time using the stored data (history strictly <= issue time)."""
    df = _stored_hourly()
    try:
        t = pd.Timestamp(issue_time_utc)
    except Exception:
        raise HTTPException(422, "issue_time_utc must be ISO-8601")
    if t not in df.index:
        raise HTTPException(404, "issue time outside stored data range")
    t0 = time.perf_counter()
    hist = df.loc[:t].tail(MIN_HISTORY_H + 48)
    out = service().issue(hist)
    if out.get("status") == "OK":
        for f in out["forecasts"]:
            tt = pd.Timestamp(f["target_time_utc"])
            f["observed_stage_ft"] = None if tt not in df.index or pd.isna(df.loc[tt, "gue_h_raw"]) else float(df.loc[tt, "gue_h_raw"])
    return _finish("/forecast/replay", t0, out=out, n_records=len(hist))



SHADOW_CSV = BASE_DIR / "logs" / "shadow_forecasts.csv"


@app.get("/shadow/latest", tags=["Live Shadow & Telemetry"])
def shadow_latest(limit: int = Query(default=24, ge=1, le=168)):
    """Return the latest live shadow-mode forecast cycle(s) from SQLite (auto-synced with CSV, cached 15s)."""
    db = get_db(BASE_DIR)
    if db.sync_shadow_csv(SHADOW_CSV) > 0:
        api_cache.invalidate_prefix("shadow:")
    return api_cache.get_or_set(
        f"shadow:latest:{limit}",
        lambda: db.get_shadow_latest(limit=limit, csv_path=SHADOW_CSV),
        ttl_s=15.0,
    )


SHADOW_RUNNER = BASE_DIR / "tools" / "live_shadow_runner.py"
_shadow_refresh_lock = threading.Lock()


@app.post("/shadow/refresh", dependencies=[Depends(_guard)], tags=["Live Shadow & Telemetry"])
def shadow_refresh(limit: int = Query(default=24, ge=1, le=168)):
    """Run tools/live_shadow_runner.py --once on demand to fetch fresh live USGS/IEM/CNRFC data."""
    if not SHADOW_RUNNER.exists():
        raise HTTPException(404, "tools/live_shadow_runner.py not found")
    if not _shadow_refresh_lock.acquire(blocking=False):
        raise HTTPException(409, "Live shadow fetch already in progress")
    try:
        proc = subprocess.run(
            [sys.executable, str(SHADOW_RUNNER), "--once"],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Live shadow fetch timed out after 120s")
    except Exception as e:
        raise HTTPException(500, f"Failed to run live_shadow_runner.py: {type(e).__name__}")
    finally:
        _shadow_refresh_lock.release()
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["unknown error"]
        raise HTTPException(502, f"live_shadow_runner failed: {err_tail[0][:200]}")
    get_db(BASE_DIR).sync_shadow_csv(SHADOW_CSV, force=True)
    api_cache.invalidate_prefix("shadow:")
    api_cache.invalidate_prefix("monitoring:")
    return {"ok": True, **shadow_latest(limit=limit)}




SIMULATIONS_DIR = BASE_DIR / "data" / "simulations"
MAX_SIM_BYTES = 25 * 1024 * 1024  # 25 MB cap (supports large 15-20 MB USGS RDB files)


def _safe_sim_id(raw_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (raw_name or "").strip()).strip("_")[:64]
    if not cleaned:
        cleaned = "sim_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return cleaned


class SimulationSaveRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    data: dict


@app.get("/simulations/list", tags=["Wave Simulator"])
def simulations_list():
    """List saved custom simulation scenarios via SQLite metadata index (cached 30s)."""
    db = get_db(BASE_DIR)
    if db.sync_simulations_dir(SIMULATIONS_DIR) > 0:
        api_cache.invalidate_prefix("simulations:")
    return api_cache.get_or_set(
        "simulations:list",
        lambda: {"available": True, "simulations": db.list_simulations(SIMULATIONS_DIR)},
        ttl_s=30.0,
    )


@app.post("/simulations/save", dependencies=[Depends(_guard)], tags=["Wave Simulator"])
def simulations_save(req: SimulationSaveRequest):
    """Save a converted simulator JSON scenario into data/simulations/ for replay."""
    ts = req.data.get("timestamps")
    obs = req.data.get("obs_gue_h")
    if not isinstance(ts, list) or not isinstance(obs, list) or not ts:
        raise HTTPException(422, "Simulation payload must include non-empty timestamps and obs_gue_h lists")
    raw_json = json.dumps(req.data, separators=(",", ":"))
    if len(raw_json.encode("utf-8")) > MAX_SIM_BYTES:
        raise HTTPException(413, "Simulation payload exceeds 25 MB limit")
    sim_id = _safe_sim_id(req.name)
    SIMULATIONS_DIR.mkdir(parents=True, exist_ok=True)
    target = SIMULATIONS_DIR / f"{sim_id}.json"
    target.write_text(raw_json, encoding="utf-8")
    get_db(BASE_DIR).upsert_simulation(
        sim_id=sim_id,
        name=req.name,
        steps=len(ts),
        peak_ft=req.data.get("true_peak_stage_ft"),
        size_bytes=len(raw_json.encode("utf-8")),
        file_path=f"data/simulations/{sim_id}.json",
    )
    api_cache.invalidate_prefix("simulations:")
    return {"ok": True, "id": sim_id, "path": f"data/simulations/{sim_id}.json", "steps": len(ts)}


@app.get("/simulations/{sim_id}", tags=["Wave Simulator"])
def simulations_get(sim_id: str):
    """Load a saved simulation scenario by ID from data/simulations/."""
    safe = _safe_sim_id(sim_id)
    target = SIMULATIONS_DIR / f"{safe}.json"
    if not target.exists():
        raise HTTPException(404, f"Saved simulation '{safe}' not found")
    return json.loads(target.read_text(encoding="utf-8"))


@app.delete("/simulations/{sim_id}", dependencies=[Depends(_guard)], tags=["Wave Simulator"])
def simulations_delete(sim_id: str):
    """Delete a saved simulation scenario from data/simulations/."""
    safe = _safe_sim_id(sim_id)
    target = SIMULATIONS_DIR / f"{safe}.json"
    if not target.exists():
        raise HTTPException(404, f"Saved simulation '{safe}' not found")
    target.unlink()
    get_db(BASE_DIR).delete_simulation(safe)
    api_cache.invalidate_prefix("simulations:")
    return {"ok": True, "deleted": safe}




class AlertTestRequest(BaseModel):
    stage_ft: float = Field(default=34.8, ge=0.0, le=60.0)
    driver: str = Field(default="+12h 90% Upper (Demo)")


@app.get("/stream/events", tags=["Real-Time & Background Jobs"])
async def stream_events():
    """Server-Sent Events (SSE) stream pushing live job progress, forecast updates, and flood threshold alerts."""
    def _poll_csv_updates():
        db = get_db(BASE_DIR)
        if db.sync_shadow_csv(SHADOW_CSV) > 0:
            api_cache.invalidate_prefix("shadow:")
            api_cache.invalidate_prefix("monitoring:")
            return db.get_shadow_latest(limit=24, csv_path=SHADOW_CSV)
        return None

    return StreamingResponse(
        sse_broker.subscribe(keepalive_s=15.0, poll_fn=_poll_csv_updates),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.post("/shadow/refresh/async", status_code=202, dependencies=[Depends(_guard)], tags=["Real-Time & Background Jobs"])
def shadow_refresh_async(limit: int = Query(default=24, ge=1, le=168)):
    """Start a non-blocking background shadow refresh job and stream progress over /stream/events."""
    if not SHADOW_RUNNER.exists():
        raise HTTPException(404, "tools/live_shadow_runner.py not found")
    job, already_running = shadow_job_runner.start_shadow_refresh(
        db=get_db(BASE_DIR),
        cache=api_cache,
        base_dir=BASE_DIR,
        runner_path=SHADOW_RUNNER,
        shadow_csv=SHADOW_CSV,
        limit=limit,
    )
    return {"ok": True, "already_running": already_running, "job": job}


@app.get("/jobs", tags=["Real-Time & Background Jobs"])
def list_jobs(limit: int = Query(default=20, ge=1, le=100)):
    """List recent background jobs persisted in SQLite."""
    return {"active_job_id": shadow_job_runner.active_job_id, "jobs": get_db(BASE_DIR).list_jobs(limit=limit)}


@app.get("/jobs/{job_id}", tags=["Real-Time & Background Jobs"])
def get_job_status(job_id: str):
    """Fetch status and progress percentage of a specific background job."""
    job = get_db(BASE_DIR).get_job(job_id)
    if not job:
        raise HTTPException(404, f"Job '{job_id}' not found")
    return job


@app.post("/alerts/test", dependencies=[Depends(_guard)], tags=["Real-Time & Background Jobs"])
def trigger_test_alert(req: AlertTestRequest):
    """Broadcast a simulated RIOC1 Action/Minor Flood alert over SSE for live demo verification."""
    alert = evaluate_flood_threshold({"current_stage_ft": req.stage_ft, "issue_time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")})
    if not alert:
        return {"ok": True, "sent": False, "reason": "Stage below 31.0 ft Action threshold"}
    alert["driver"] = req.driver
    alert["demo"] = True
    delivered = sse_broker.publish("threshold_alert", alert)
    return {"ok": True, "sent": True, "delivered_to": delivered, "alert": alert}



PWA_MANIFEST = BASE_DIR / "dashboard" / "manifest.json"
PWA_SW = BASE_DIR / "dashboard" / "sw.js"
PWA_ICONS_DIR = BASE_DIR / "dashboard" / "icons"


@app.get("/manifest.json", tags=["System & Database"])
def pwa_manifest():
    """Serve the Progressive Web App (PWA) manifest for native desktop/mobile installation."""
    if not PWA_MANIFEST.exists():
        raise HTTPException(404, "dashboard/manifest.json not found")
    return Response(content=PWA_MANIFEST.read_text(encoding="utf-8"), media_type="application/manifest+json")


@app.get("/sw.js", tags=["System & Database"])
def pwa_service_worker():
    """Serve the Offline-First Service Worker at root scope."""
    if not PWA_SW.exists():
        raise HTTPException(404, "dashboard/sw.js not found")
    return Response(
        content=PWA_SW.read_text(encoding="utf-8"),
        media_type="application/javascript",
        headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"},
    )


@app.get("/icons/{icon_name}", tags=["System & Database"])
def pwa_icon(icon_name: str):
    """Serve PWA PNG app icons safely from dashboard/icons/."""
    if icon_name not in ("icon-192.png", "icon-512.png"):
        raise HTTPException(404, "Icon not found")
    target = PWA_ICONS_DIR / icon_name
    if not target.exists():
        raise HTTPException(404, f"Icon '{icon_name}' not found")
    return FileResponse(str(target), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})



STATIC_DIR = BASE_DIR / "dashboard" / "static"
_STATIC_MIME = {".css": "text/css; charset=utf-8", ".js": "application/javascript; charset=utf-8", ".png": "image/png", ".svg": "image/svg+xml"}


@app.get("/static/{asset_path:path}", tags=["System & Database"])
def static_asset(asset_path: str):
    """Serve modular frontend CSS and JS assets from dashboard/static/ with traversal protection."""
    base = STATIC_DIR.resolve()
    target = (base / asset_path).resolve()
    if base not in target.parents or not target.is_file():
        raise HTTPException(404, f"Static asset '{asset_path}' not found")
    media = _STATIC_MIME.get(target.suffix.lower(), "application/octet-stream")
    return FileResponse(str(target), media_type=media, headers={"Cache-Control": "public, max-age=3600"})


@app.get("/", response_class=HTMLResponse, tags=["System & Database"])
def dashboard():
    return DASHBOARD.read_text(encoding="utf-8")
