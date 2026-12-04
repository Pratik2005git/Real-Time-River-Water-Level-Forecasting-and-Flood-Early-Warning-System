#!/usr/bin/env python3
"""
Live shadow-mode runner for HydroAudit-Hybrid (USGS 11467000 / CNRFC RIOC1).

Fetches live 15-min USGS gauge telemetry (11467000, 11464000, 11462500, 11461500),
live IEM ASOS hourly rainfall (STS, UKI), and the latest CNRFC RNOHD0RSA QPF issuance,
issues a +1h..+24h forecast (via HTTP /forecast/issue or local ForecastService),
logs the request to logs/requests.jsonl + logs/shadow_forecasts.csv, and runs
`monitoring_report` to update reports/monitoring_report.json.

Examples:
    python tools/live_shadow_runner.py --dry-run
    python tools/live_shadow_runner.py --once
    python tools/live_shadow_runner.py --once --api-url http://127.0.0.1:8000
    python tools/live_shadow_runner.py --loop --interval-min 60
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.features import MIN_HISTORY_H
from src.data.loader import BASE_DIR, TZ_OFFSET_H
from src.data.qpf import QPF_COLS, load_or_build_qpf_features, parse_cnrfc_qpf_file, qpf_features

USGS_SITES = {
    "11467000": "gue",
    "11464000": "hea",
    "11462500": "hop",
    "11461500": "cal",
}
USGS_IV_URL = "https://waterservices.usgs.gov/nwis/iv/"
IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
CNRFC_HANDLE_URL = "https://www.cnrfc.noaa.gov/includes/handleDownload.php"
CNRFC_EXPORT_URL = "https://www.cnrfc.noaa.gov/export/"
UA = "HydroAudit-Hybrid/2.2 (shadow-mode)"


def _http_get(url: str, timeout: int = 45, retries: int = 3) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                    return gzip.decompress(raw)
                return raw
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (2 ** attempt))
    raise last_exc  # type: ignore[misc]


def parse_multi_site_usgs_rdb(text: str) -> dict[str, pd.DataFrame]:
    """Parse a multi-site USGS NWIS IV RDB response into {site_no: UTC-indexed DataFrame}."""
    out: dict[str, pd.DataFrame] = {}
    blocks: list[list[str]] = []
    cur: list[str] = []
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if line.startswith("agency_cd\t"):
            if cur:
                blocks.append(cur)
            cur = [line]
        elif cur:
            cur.append(line)
    if cur:
        blocks.append(cur)

    for blk in blocks:
        if len(blk) < 3:
            continue
        df = pd.read_csv(io.StringIO("\n".join(blk)), sep="\t", dtype=str)
        df = df.iloc[1:]  # drop RDB format spec row
        if df.empty or "site_no" not in df.columns:
            continue
        site = str(df["site_no"].iloc[0]).strip()
        unknown_tz = sorted(set(df["tz_cd"].dropna()) - set(TZ_OFFSET_H))
        if unknown_tz:
            raise ValueError(f"Unknown USGS tz_cd values for site {site}: {unknown_tz}")
        tz = df["tz_cd"].map(TZ_OFFSET_H)
        ts = pd.to_datetime(df["datetime"], errors="coerce") + pd.to_timedelta(tz.astype(float), unit="h")
        q_cols = [c for c in df.columns if c.endswith("_00060")]
        h_cols = [c for c in df.columns if c.endswith("_00065")]
        rec = pd.DataFrame({"timestamp_utc": ts})
        rec["discharge_cfs"] = pd.to_numeric(df[q_cols[0]], errors="coerce") if q_cols else np.nan
        rec["stage_ft"] = pd.to_numeric(df[h_cols[0]], errors="coerce") if h_cols else np.nan
        rec = rec.dropna(subset=["timestamp_utc"]).drop_duplicates("timestamp_utc").sort_values("timestamp_utc")
        out[site] = rec.set_index("timestamp_utc")
    return out


def fetch_usgs_hourly(period: str = "P16D") -> pd.DataFrame:
    """Fetch live 15-min USGS IV data for all 4 core gauges and resample to top-of-hour UTC."""
    sites_csv = ",".join(USGS_SITES.keys())
    url = f"{USGS_IV_URL}?format=rdb&sites={sites_csv}&period={period}&parameterCd=00060,00065"
    text = _http_get(url, timeout=60, retries=3).decode("utf-8", errors="replace")
    parsed = parse_multi_site_usgs_rdb(text)
    if "11467000" not in parsed or parsed["11467000"].empty:
        raise RuntimeError("USGS 11467000 (Guerneville) returned no observations")
    end_t = parsed["11467000"].index.max().floor("h")
    start_t = end_t - pd.Timedelta(hours=MIN_HISTORY_H + 36)
    idx = pd.date_range(start_t, end_t, freq="1h")
    cols = {}
    for site_no, key in USGS_SITES.items():
        g = parsed.get(site_no)
        if g is None or g.empty:
            cols[f"{key}_h"] = pd.Series(np.nan, index=idx)
            cols[f"{key}_q"] = pd.Series(np.nan, index=idx)
        else:
            cols[f"{key}_h"] = g["stage_ft"].resample("1h").first().reindex(idx)
            cols[f"{key}_q"] = g["discharge_cfs"].resample("1h").first().reindex(idx)
    df = pd.DataFrame(cols, index=idx)
    df.index.name = "time_utc"
    return df


def parse_iem_asos_csv(text: str, idx: pd.DatetimeIndex) -> pd.Series:
    """Parse IEM ASOS CSV (station, valid, p01i) into causal hourly basin-mean rain_mm."""
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
    if len(lines) < 2:
        return pd.Series(0.0, index=idx, name="rain_mm")
    m = pd.read_csv(io.StringIO("\n".join(lines)))
    if "valid" not in m.columns or "p01i" not in m.columns:
        return pd.Series(0.0, index=idx, name="rain_mm")
    m["valid"] = pd.to_datetime(m["valid"], errors="coerce")
    m["p01i"] = m["p01i"].replace({"T": "0.0", "M": np.nan})
    m["p01i"] = pd.to_numeric(m["p01i"], errors="coerce")
    m = m.dropna(subset=["valid"])
    if m.empty:
        return pd.Series(0.0, index=idx, name="rain_mm")
    m["hour"] = m["valid"].dt.ceil("1h")
    p = m.groupby(["hour", "station"])["p01i"].max().unstack() * 25.4
    rain = p.mean(axis=1, skipna=True).reindex(idx).fillna(0.0)
    rain.name = "rain_mm"
    return rain


def fetch_iem_rain(idx: pd.DatetimeIndex) -> pd.Series:
    """Fetch live hourly ASOS rainfall (STS + UKI) covering idx from Iowa Environmental Mesonet."""
    s0 = idx[0] - pd.Timedelta(hours=2)
    s1 = idx[-1] + pd.Timedelta(days=1)
    qs = urllib.parse.urlencode([
        ("network", "CA_ASOS"),
        ("station", "STS"),
        ("station", "UKI"),
        ("data", "p01i"),
        ("year1", s0.year), ("month1", s0.month), ("day1", s0.day),
        ("year2", s1.year), ("month2", s1.month), ("day2", s1.day),
        ("tz", "Etc/UTC"),
        ("format", "onlycomma"),
        ("latlon", "no"), ("elev", "no"),
        ("missing", "M"), ("trace", "0.0001"),
        ("direct", "no"), ("report_type", "3"),
    ])
    text = _http_get(f"{IEM_ASOS_URL}?{qs}", timeout=45, retries=3).decode("utf-8", errors="replace")
    return parse_iem_asos_csv(text, idx)


def fetch_latest_cnrfc_qpf(issue_time_utc: pd.Timestamp) -> dict[str, float]:
    """Fetch latest CNRFC RNOHD0RSA QPF issuance <= issue_time_utc via CNRFC's batch API."""
    d0 = (issue_time_utc - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    d1 = (issue_time_utc + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    body = urllib.parse.urlencode({
        "prod": "hd0",
        "startDate": d0,
        "endDate": d1,
        "type": "webArchive",
    }).encode("utf-8")
    reply = ""
    last_exc = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(CNRFC_HANDLE_URL, data=body, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as resp:
                reply = resp.read().decode("utf-8", errors="replace").strip()
            break
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    else:
        raise RuntimeError(f"CNRFC handle request failed after 3 attempts: {last_exc}")
    if not reply.startswith("SUCCESS;"):
        return {c: np.nan for c in QPF_COLS}
    fname = reply.split(";", 1)[1].strip()
    blob = _http_get(CNRFC_EXPORT_URL + fname, timeout=45, retries=3)
    frames = []
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        if fname.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                for member in zf.namelist():
                    base = Path(member).name
                    if base.upper().startswith("RNOHD0RSA."):
                        dest = tdp / base
                        dest.write_bytes(zf.read(member))
                        frames.append(parse_cnrfc_qpf_file(dest))
        else:
            dest = tdp / Path(fname).name
            dest.write_bytes(blob)
            frames.append(parse_cnrfc_qpf_file(dest))
    frames = [f for f in frames if len(f)]
    if not frames:
        return {c: np.nan for c in QPF_COLS}
    tbl = pd.concat(frames, ignore_index=True)
    qf = qpf_features(tbl, pd.DatetimeIndex([issue_time_utc]), horizons=(6, 12, 24))
    return {c: float(qf[c].iloc[0]) if np.isfinite(qf[c].iloc[0]) else np.nan for c in QPF_COLS}


def _append_shadow_csv(out: dict, qpf_vals: dict[str, float], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_h = {f["horizon_h"]: f for f in out.get("forecasts", [])}
    row = {
        "logged_at_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "issue_time_utc": out.get("issue_time_utc"),
        "status": out.get("status"),
        "mode": out.get("mode"),
        "current_stage_ft": out.get("current_stage_ft"),
        "current_rioc1_category": out.get("current_rioc1_category"),
        "qpf_24h_mm": None if not np.isfinite(qpf_vals.get("qpf_24h", np.nan)) else round(qpf_vals["qpf_24h"], 2),
        "ood_warning": out.get("ood_extrapolation_warning"),
    }
    for h in (1, 3, 6, 12, 24):
        f = by_h.get(h, {})
        row[f"h{h}_stage_ft"] = f.get("stage_ft")
        row[f"h{h}_lo_ft"] = f.get("lower_ft")
        row[f"h{h}_hi_ft"] = f.get("upper_ft")
    write_hdr = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if write_hdr:
            w.writeheader()
        w.writerow(row)


def run_once(api_url: str | None = None, dry_run: bool = False) -> dict:
    t0 = time.perf_counter()
    if dry_run:
        from src.data.loader import build_hourly_dataset
        full = build_hourly_dataset()
        hist = full.tail(MIN_HISTORY_H + 36).copy()
        qf = load_or_build_qpf_features(hist.index, BASE_DIR)
        if qf is not None:
            for c in QPF_COLS:
                hist[c] = qf[c]
        qpf_vals = {c: float(hist[c].iloc[-1]) if c in hist.columns and np.isfinite(hist[c].iloc[-1]) else np.nan for c in QPF_COLS}
        now_utc = hist.index[-1]
    else:
        hist = fetch_usgs_hourly(period="P16D")
        rain_fetch_ok = True
        try:
            hist["rain_mm"] = fetch_iem_rain(hist.index)
        except Exception as exc:
            rain_fetch_ok = False
            print(f"[warn] IEM ASOS rain fetch failed ({exc}); marking rain_mm as NaN (degraded telemetry)", flush=True)
            hist["rain_mm"] = np.nan
        now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
        try:
            qpf_vals = fetch_latest_cnrfc_qpf(hist.index[-1])
        except Exception as exc:
            print(f"[warn] CNRFC QPF fetch failed ({exc}); falling back to NaN QPF", flush=True)
            qpf_vals = {c: np.nan for c in QPF_COLS}
        for c, v in qpf_vals.items():
            hist[c] = np.nan
            hist.iloc[-1, hist.columns.get_loc(c)] = v

    if api_url:
        records = []
        for ts, r in hist.iterrows():
            rec = {"time_utc": ts.isoformat()}
            for col in ("gue_h", "gue_q", "hea_h", "hea_q", "hop_h", "hop_q", "cal_h", "rain_mm", *QPF_COLS):
                if col in hist.columns and np.isfinite(r[col]):
                    rec[col] = float(r[col])
            records.append(rec)
        payload = json.dumps({"records": records, "now_utc": now_utc.isoformat()}).encode("utf-8")
        headers = {"Content-Type": "application/json", "User-Agent": UA}
        api_key = os.environ.get("HYDRO_API_KEY", "").strip()
        if api_key:
            headers["X-API-Key"] = api_key
        req = urllib.request.Request(api_url.rstrip("/") + "/forecast/issue", data=payload, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            out = json.loads(resp.read().decode("utf-8"))
    else:
        from src.models.inference import ForecastService
        from src.monitoring import request_log
        svc = ForecastService()
        out = svc.issue(hist, now=now_utc)
        inputs = out.pop("_inputs", None)
        rid = request_log.new_request_id()
        out["request_id"] = rid
        ev = {
            "request_id": rid,
            "endpoint": "/shadow/issue",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "n_records": len(hist),
            "status": out.get("status"),
            "reason": out.get("reason"),
            "mode": out.get("mode"),
            "model_version": out.get("model_version"),
            "issue_time_utc": out.get("issue_time_utc"),
            "current_stage_ft": out.get("current_stage_ft"),
            "ood_extrapolation_warning": out.get("ood_extrapolation_warning"),
            "inputs": inputs,
            "forecasts": [{k: f[k] for k in ("horizon_h", "target_time_utc", "stage_ft", "lower_ft", "upper_ft")}
                          for f in out.get("forecasts", [])],
        }
        if not dry_run:
            request_log.log_event(ev)

    shadow_csv = BASE_DIR / "logs" / ("shadow_forecasts_dryrun.csv" if dry_run else "shadow_forecasts.csv")
    _append_shadow_csv(out, qpf_vals, shadow_csv)

    from src.monitoring import drift
    mon = drift.run_monitor() if not dry_run else {"alerts": [], "service": {"status": "dry_run"}}
    f_str = " | ".join(f"+{f['horizon_h']}h={f['stage_ft']:.2f} [{f['lower_ft']:.2f},{f['upper_ft']:.2f}]"
                       for f in out.get("forecasts", []))
    q24 = qpf_vals.get("qpf_24h", np.nan)
    q24_s = f"{q24:.1f}mm" if np.isfinite(q24) else "n/a"
    print(f"[{out.get('issue_time_utc')}] status={out.get('status')} mode={out.get('mode')} "
          f"cur={out.get('current_stage_ft')}ft ({out.get('current_rioc1_category')}) qpf24={q24_s} | {f_str} "
          f"| alerts={len(mon.get('alerts', []))}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="HydroAudit-Hybrid live shadow-mode runner")
    ap.add_argument("--once", action="store_true", help="Run a single live shadow forecast cycle and exit")
    ap.add_argument("--loop", action="store_true", help="Run continuously on a fixed interval")
    ap.add_argument("--interval-min", type=int, default=60, help="Minutes between cycles in --loop mode (default 60)")
    ap.add_argument("--api-url", type=str, default=None, help="Optional FastAPI base URL (e.g. http://127.0.0.1:8000)")
    ap.add_argument("--dry-run", action="store_true", help="Offline test using latest stored local dataset window")
    args = ap.parse_args()

    if args.dry_run or args.once or not args.loop:
        run_once(api_url=args.api_url, dry_run=args.dry_run)
        return 0

    print(f"Starting shadow-mode loop every {args.interval_min} min (Ctrl+C to stop)...", flush=True)
    while True:
        try:
            run_once(api_url=args.api_url, dry_run=False)
        except Exception as exc:
            print(f"[error] shadow cycle failed: {exc}", flush=True)
        time.sleep(max(60, args.interval_min * 60))


if __name__ == "__main__":
    raise SystemExit(main())
