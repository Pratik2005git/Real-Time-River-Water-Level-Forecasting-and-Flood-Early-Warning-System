"""Production HTTP middleware: X-Request-ID tracing, latency headers, security headers, and JSON access logs."""
from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

_log_lock = threading.Lock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_access_log(log_path: Path, entry: dict) -> None:
    """Append one compact structured JSON access-log line (thread-safe, fail-safe)."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, separators=(",", ":")) + "\n"
        with _log_lock, log_path.open("a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach X-Request-ID, X-Process-Time-Ms, security headers, and structured JSON access logs."""

    def __init__(self, app, access_log_path: Path | None = None):
        super().__init__(app)
        self.access_log_path = access_log_path

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        incoming_rid = (request.headers.get("x-request-id") or "").strip()[:64]
        rid = incoming_rid or uuid.uuid4().hex[:12]
        request.state.request_id = rid
        t0 = time.perf_counter()

        response = await call_next(request)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Process-Time-Ms"] = f"{latency_ms:.2f}"
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "no-referrer")

        if self.access_log_path is not None:
            write_access_log(
                self.access_log_path,
                {
                    "ts_utc": _utc_now(),
                    "request_id": rid,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": latency_ms,
                    "client_ip": request.client.host if request.client else "local",
                },
            )
        return response
