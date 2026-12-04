#!/usr/bin/env python3
"""
Append-only JSON-lines request log (one line per API call). Contains NO personal data: only request id, timing,
model version, status, numeric input summaries and the forecasts issued. Disable with HYDRO_LOG_DISABLE=1;
relocate with HYDRO_LOG_PATH.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import threading
import uuid
from pathlib import Path

import pandas as pd

from src.data.loader import BASE_DIR

MAX_BYTES = 20 * 1024 * 1024
_lock = threading.Lock()


def log_path() -> Path:
    return Path(os.environ.get("HYDRO_LOG_PATH", BASE_DIR / "logs" / "requests.jsonl"))


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def log_event(event: dict) -> None:
    if os.environ.get("HYDRO_LOG_DISABLE") == "1":
        return
    p = log_path()
    event = {"ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **event}
    line = json.dumps(event, default=lambda o: None if o != o else float(o), separators=(",", ":"))
    with _lock:
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.stat().st_size > MAX_BYTES:
            p.replace(p.with_suffix(".jsonl.1"))                 # simple rotation: keep one previous file
        with open(p, "a+b") as f:
            f.seek(0, 2)
            if f.tell() > 0:                                     # a crash mid-write may have left an unterminated line
                f.seek(-1, 2)
                prefix = b"" if f.read(1) == b"\n" else b"\n"
            else:
                prefix = b""
            f.write(prefix + line.encode("utf-8") + b"\n")      # append mode: always written at the end


def read_events(path: Path | None = None) -> pd.DataFrame:
    p = Path(path) if path else log_path()
    if not p.exists():
        return pd.DataFrame()
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue                                            # a torn line never breaks monitoring
    return pd.DataFrame(rows)
