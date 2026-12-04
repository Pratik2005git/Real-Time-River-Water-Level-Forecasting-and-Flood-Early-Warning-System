"""Real-time Server-Sent Events (SSE) broker, flood threshold alerts, and non-blocking job runner."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable

ACTION_STAGE_FT = 31.0
MINOR_FLOOD_FT = 34.0


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_sse(event_type: str, data: dict[str, Any]) -> str:
    """Format a standard Server-Sent Events frame."""
    payload = json.dumps(data, separators=(",", ":"), default=str)
    return f"event: {event_type}\ndata: {payload}\n\n"


def evaluate_flood_threshold(record: dict[str, Any] | None) -> dict[str, Any] | None:
    """Check whether observed or +12h/+24h 90% upper-bound stage crosses RIOC1 Action (31 ft) or Minor Flood (34 ft)."""
    if not record:
        return None
    candidates = [
        ("Observed", record.get("current_stage_ft")),
        ("+6h 90% Upper", record.get("h6_hi_ft")),
        ("+12h 90% Upper", record.get("h12_hi_ft")),
        ("+24h 90% Upper", record.get("h24_hi_ft")),
    ]
    best_label, best_val = None, -1.0
    for lbl, v in candidates:
        try:
            fv = float(v)
            if fv == fv and fv > best_val:
                best_val, best_label = fv, lbl
        except (TypeError, ValueError):
            continue
    if best_val >= MINOR_FLOOD_FT:
        return {
            "severity": "MINOR_FLOOD",
            "threshold_ft": MINOR_FLOOD_FT,
            "stage_ft": round(best_val, 2),
            "driver": best_label,
            "issue_time_utc": record.get("issue_time_utc"),
            "message": f"RIOC1 Minor Flood threshold (34.0 ft) exceeded: {best_label} reached {best_val:.2f} ft.",
            "ts_utc": _utc_now(),
        }
    if best_val >= ACTION_STAGE_FT:
        return {
            "severity": "ACTION",
            "threshold_ft": ACTION_STAGE_FT,
            "stage_ft": round(best_val, 2),
            "driver": best_label,
            "issue_time_utc": record.get("issue_time_utc"),
            "message": f"RIOC1 Action stage (31.0 ft) reached: {best_label} at {best_val:.2f} ft.",
            "ts_utc": _utc_now(),
        }
    return None


class SSEBroker:
    """Thread-safe pub/sub broker pushing real-time SSE events to all connected browser tabs."""

    def __init__(self):
        self._lock = threading.Lock()
        self._subs: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[str]]] = []

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subs)

    def publish(self, event_type: str, data: dict[str, Any]) -> int:
        """Broadcast an SSE event from any thread (sync worker or async route)."""
        frame = format_sse(event_type, data)
        delivered = 0
        with self._lock:
            subs_copy = list(self._subs)
        for loop, q in subs_copy:
            if loop.is_closed():
                continue
            def _put(queue=q, msg=frame):
                if queue.full():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    queue.put_nowait(msg)
                except asyncio.QueueFull:
                    pass
            try:
                loop.call_soon_threadsafe(_put)
                delivered += 1
            except RuntimeError:
                pass
        return delivered

    async def subscribe(
        self,
        *,
        keepalive_s: float = 15.0,
        poll_fn: Callable[[], dict[str, Any] | None] | None = None,
    ) -> AsyncIterator[str]:
        """Async generator yielding SSE frames for StreamingResponse."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=64)
        entry = (loop, q)
        with self._lock:
            self._subs.append(entry)
        try:
            yield format_sse("connected", {"ts_utc": _utc_now(), "subscribers": self.subscriber_count})
            while True:
                try:
                    frame = await asyncio.wait_for(q.get(), timeout=keepalive_s)
                    yield frame
                except asyncio.TimeoutError:
                    # Check if external scheduler (e.g. Windows Task Scheduler) wrote a new shadow cycle
                    if poll_fn is not None:
                        try:
                            new_rec = poll_fn()
                            if new_rec:
                                yield format_sse("forecast_update", new_rec)
                                alert = evaluate_flood_threshold(new_rec.get("latest"))
                                if alert:
                                    yield format_sse("threshold_alert", alert)
                        except Exception:
                            pass
                    yield ": keepalive\n\n"
        finally:
            with self._lock:
                if entry in self._subs:
                    self._subs.remove(entry)


sse_broker = SSEBroker()


class ShadowJobRunner:
    """Non-blocking background runner for live_shadow_runner.py with SQLite job tracking + SSE progress."""

    def __init__(self):
        self._lock = threading.Lock()
        self._active_job_id: str | None = None

    @property
    def active_job_id(self) -> str | None:
        with self._lock:
            return self._active_job_id

    def start_shadow_refresh(
        self,
        *,
        db,
        cache,
        base_dir: Path,
        runner_path: Path,
        shadow_csv: Path,
        limit: int = 24,
        cmd_override: list[str] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Start a non-blocking refresh job. Returns (job_dict, already_running)."""
        with self._lock:
            if self._active_job_id is not None:
                existing = db.get_job(self._active_job_id)
                if existing and existing.get("status") in ("queued", "running"):
                    return existing, True
            job_id = "job_" + uuid.uuid4().hex[:10]
            self._active_job_id = job_id
            job = db.create_job(job_id, "shadow_refresh", "Queued", "Starting live USGS / IEM / CNRFC fetch...")

        sse_broker.publish("job_progress", job)

        def _worker():
            try:
                cmd = cmd_override or [sys.executable, str(runner_path), "--once"]
                j = db.update_job(job_id, status="running", progress_pct=18, stage_label="Fetching Live Gauges", message="Downloading USGS 15-min stages & IEM ASOS rainfall...")
                sse_broker.publish("job_progress", j)

                proc = subprocess.Popen(
                    cmd,
                    cwd=str(base_dir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )

                # Emit progressive status milestones while subprocess runs (non-blocking)
                milestones = [
                    (2.5, 45, "Pulling CNRFC QPF", "Loading latest CNRFC rain forecasts & building physics features..."),
                    (6.5, 72, "Running ML Ensembles", "Computing +1h..+24h forecasts & Mondrian 90% conformal bounds..."),
                    (11.0, 88, "Checking Audit Gates", "Running fail-closed OOD & staleness checks..."),
                ]
                t0 = time.monotonic()
                m_idx = 0
                while proc.poll() is None:
                    elapsed = time.monotonic() - t0
                    if elapsed > 120.0:
                        proc.kill()
                        j = db.update_job(job_id, status="failed", progress_pct=100, stage_label="Timed Out", error="Live shadow fetch timed out after 120s", finished=True)
                        sse_broker.publish("job_progress", j)
                        return
                    if m_idx < len(milestones) and elapsed >= milestones[m_idx][0]:
                        _, pct, lbl, msg = milestones[m_idx]
                        j = db.update_job(job_id, status="running", progress_pct=pct, stage_label=lbl, message=msg)
                        sse_broker.publish("job_progress", j)
                        m_idx += 1
                    time.sleep(0.35)

                stdout, stderr = proc.communicate(timeout=5)
                if proc.returncode != 0:
                    err_tail = (stderr or stdout or "").strip().splitlines()[-1:] or ["unknown error"]
                    j = db.update_job(job_id, status="failed", progress_pct=100, stage_label="Failed", error=err_tail[0][:220], finished=True)
                    sse_broker.publish("job_progress", j)
                    return

                j = db.update_job(job_id, status="running", progress_pct=95, stage_label="Syncing Database", message="Updating SQLite WAL store & invalidating caches...")
                sse_broker.publish("job_progress", j)

                db.sync_shadow_csv(shadow_csv, force=True)
                cache.invalidate_prefix("shadow:")
                cache.invalidate_prefix("monitoring:")
                payload = db.get_shadow_latest(limit=limit, csv_path=shadow_csv)

                j = db.update_job(job_id, status="completed", progress_pct=100, stage_label="Forecast Updated", message="Live forecast synced across all connected dashboards.", finished=True)
                sse_broker.publish("job_progress", j)
                sse_broker.publish("forecast_update", payload)

                alert = evaluate_flood_threshold(payload.get("latest"))
                if alert:
                    sse_broker.publish("threshold_alert", alert)
            except Exception as exc:
                j = db.update_job(job_id, status="failed", progress_pct=100, stage_label="Error", error=f"{type(exc).__name__}: {exc}"[:220], finished=True)
                sse_broker.publish("job_progress", j)
            finally:
                with self._lock:
                    if self._active_job_id == job_id:
                        self._active_job_id = None

        threading.Thread(target=_worker, name=f"hydro-{job_id}", daemon=True).start()
        return job, False


shadow_job_runner = ShadowJobRunner()
