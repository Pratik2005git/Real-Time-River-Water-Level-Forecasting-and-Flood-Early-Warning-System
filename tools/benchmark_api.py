#!/usr/bin/env python3
"""
Lightweight API latency and throughput benchmark (standard library only).

Usage:
    python run_pipeline.py serve     # in terminal 1
    python tools/benchmark_api.py --url http://127.0.0.1:8000 --n 50
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import time
import urllib.request


def _sample_payload(n_hours: int = 360) -> bytes:
    end = dt.datetime(2025, 2, 1, 0, 0)
    recs = []
    for i in range(n_hours):
        t = end - dt.timedelta(hours=n_hours - 1 - i)
        recs.append({
            "time_utc": t.isoformat(),
            "gue_h": 12.0 + 0.005 * i,
            "gue_q": 4000.0,
            "hea_h": 6.0,
            "hea_q": 2000.0,
            "hop_h": 4.5,
            "hop_q": 1000.0,
            "cal_h": 3.0,
            "rain_mm": 0.2,
        })
    return json.dumps({"records": recs}).encode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=30, help="number of /forecast/issue calls")
    ap.add_argument("--api-key", default=os.environ.get("HYDRO_API_KEY", ""))
    args = ap.parse_args()

    headers = {"Content-Type": "application/json", "X-Hydro-Skip-Log": "1"}
    if args.api_key:
        headers["X-API-Key"] = args.api_key
    body = _sample_payload()
    times_ms = []
    t_start = time.perf_counter()
    for _ in range(args.n):
        req = urllib.request.Request(f"{args.url.rstrip('/')}/forecast/issue", data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=15) as resp:
            assert resp.status == 200, f"unexpected HTTP {resp.status}"
            resp.read()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    total_s = time.perf_counter() - t_start
    times_ms.sort()
    p50 = statistics.median(times_ms)
    p95 = times_ms[min(len(times_ms) - 1, int(0.95 * len(times_ms)))]
    p99 = times_ms[min(len(times_ms) - 1, int(0.99 * len(times_ms)))]
    print(json.dumps({
        "n_requests": args.n,
        "total_s": round(total_s, 3),
        "throughput_rps": round(args.n / max(total_s, 1e-6), 2),
        "latency_ms_p50": round(p50, 2),
        "latency_ms_p95": round(p95, 2),
        "latency_ms_p99": round(p99, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
