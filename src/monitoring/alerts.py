#!/usr/bin/env python3
"""
Alert delivery with bounded exponential-backoff retries (standard library only).

Disabled unless HYDRO_ALERT_WEBHOOK_URL is set (or passed explicitly). Never sends personal data—only monitoring
alert strings, model version, and aggregate health/drift summaries.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Callable


def dispatch_alerts(
    report: dict,
    webhook_url: str | None = None,
    max_retries: int = 3,
    base_delay_s: float = 0.5,
    timeout_s: float = 5.0,
    sender: Callable[[str, bytes, float], int] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict:
    """Send monitoring alerts to a webhook with exponential backoff. Returns delivery status dict."""
    alerts = list(report.get("alerts") or [])
    if not alerts:
        return {"status": "no_alerts", "attempts": 0}
    url = webhook_url if webhook_url is not None else os.environ.get("HYDRO_ALERT_WEBHOOK_URL", "").strip()
    if not url:
        return {"status": "unconfigured", "alerts": alerts, "attempts": 0}

    payload = json.dumps({
        "source": "HydroAudit-Hybrid",
        "alerts": alerts,
        "service": report.get("service"),
        "input_drift": report.get("input_drift", {}).get("status"),
        "performance": report.get("performance", {}).get("status"),
        "rating_curve_drift": report.get("rating_curve_drift", {}).get("status"),
    }, default=str).encode("utf-8")

    def _default_send(u: str, body: bytes, t: float) -> int:
        req = urllib.request.Request(u, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=t) as resp:
            return int(resp.status)

    send = sender or _default_send
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            code = send(url, payload, timeout_s)
            if 200 <= code < 300:
                return {"status": "sent", "http_status": code, "attempts": attempt, "alerts": alerts}
            last_err = f"HTTP {code}"
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as e:
            last_err = str(e)
        if attempt < max_retries:
            sleep_fn(base_delay_s * (2 ** (attempt - 1)))
    return {"status": "failed", "attempts": max_retries, "error": last_err, "alerts": alerts}
