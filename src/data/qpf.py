#!/usr/bin/env python3
"""
Forecast-rainfall (QPF) features and CNRFC SHEF text parser (RNOHD0RSA / RNOHD2RSA).

Tidy QPF table (one row per issuance x forecast period):
    issue_time_utc   when the forecast was issued / became available (UTC)
    period_end_utc   end of the forecast accumulation period (UTC)
    period_hours     length of the period (CNRFC: 6)
    qpf_mm           basin-mean forecast rainfall for that period, mm
At model issue time t only the latest issuance with issue_time <= t may be used (never a later one). Rain in a period is
split pro rata over its hours, so any horizon can be summed even if it cuts through a period.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

MAX_AGE_H = 18          # an issuance older than this is treated as missing (stale forecast)
HORIZONS = (6, 12, 24)
QPF_COLS = [f"qpf_{H}h" for H in HORIZONS] + ["qpf_age_h"]
QPF_PROMOTED_HORIZONS = (24,)   # horizon-selective production promotion: +24h only (+6h/+12h stay gauge-only)
INCH_TO_MM = 25.4
# Core Russian River sub-basins contributing to USGS 11467000 (RIOC1 / Hacienda Bridge)
RUSSIAN_RIVER_BASINS = ("LAMC1", "UKAC1", "HOPC1", "CDLC1", "GEYC1", "HEAC1", "WSDC1", "GUEC1")

_FNAME_TS = re.compile(r"\.(\d{8})\.(\d{4})z$", re.I)
_BR_BASE = re.compile(r"^\.BR\s+\S+\s+(\d{8})\s+Z", re.I)
_DH_HOUR = re.compile(r"/DH(\d{2})", re.I)
_DRH_OFF = re.compile(r"/DRH\+(\d{2})", re.I)


def parse_cnrfc_qpf_file(path: Path | str, basins: tuple[str, ...] = RUSSIAN_RIVER_BASINS) -> pd.DataFrame:
    """Parse one CNRFC SHEF basin QPF file (RNOHD0RSA or RNOHD2RSA) into tidy [issue_time_utc, period_end_utc, period_hours, qpf_mm].

    Parses ONLY the PPQFE precipitation section (stops before freezing-level section). Converts inches -> mm.
    """
    p = Path(path)
    m_ts = _FNAME_TS.search(p.name)
    if not m_ts:
        raise ValueError(f"cannot read UTC issuance timestamp from {p.name!r} (expected *.YYYYMMDD.HHMMz)")
    issue = pd.Timestamp(f"{m_ts.group(1)[:4]}-{m_ts.group(1)[4:6]}-{m_ts.group(1)[6:8]} {m_ts.group(2)[:2]}:{m_ts.group(2)[2:]}:00")

    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    base_date = None
    base_hour = None
    offsets_h: list[int] = [0]
    in_qpf = False
    basin_set = {b.upper() for b in basins}
    per_basin: dict[str, list[float]] = {}

    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if s.upper().startswith(".END") and in_qpf:
            break
        if s.upper().startswith(".BR ") and base_date is None:
            mb = _BR_BASE.match(s)
            if mb:
                base_date = pd.Timestamp(f"{mb.group(1)[:4]}-{mb.group(1)[4:6]}-{mb.group(1)[6:8]}")
            continue
        if s.upper().startswith(".BR") and "PPQFE" in s.upper():
            in_qpf = True
            mh = _DH_HOUR.search(s)
            if mh and base_hour is None:
                base_hour = int(mh.group(1))
            for mo in _DRH_OFF.findall(s):
                offsets_h.append(int(mo))
            continue
        if not in_qpf or s.startswith(":") or s.startswith("."):
            continue
        parts = s.split()
        if len(parts) < 2:
            continue
        code = parts[0].upper()
        if code not in basin_set:
            continue
        val_str = parts[1].split(":")[0]
        vals = []
        for tok in val_str.split("/"):
            tok = tok.strip()
            if not tok or tok.upper() in ("M", "MSG", "NA"):
                vals.append(np.nan)
            else:
                try:
                    vals.append(float(tok))
                except ValueError:
                    vals.append(np.nan)
        per_basin[code] = vals

    if base_date is None or base_hour is None or not per_basin:
        return pd.DataFrame(columns=["issue_time_utc", "period_end_utc", "period_hours", "qpf_mm"])

    t0 = base_date + pd.Timedelta(hours=base_hour)
    n_periods = min(len(offsets_h), min(len(v) for v in per_basin.values()))
    arr = np.array([v[:n_periods] for v in per_basin.values()], dtype=float)
    mean_in = np.nanmean(arr, axis=0)

    rows = []
    for k in range(n_periods):
        if np.isfinite(mean_in[k]):
            rows.append({
                "issue_time_utc": issue,
                "period_end_utc": t0 + pd.Timedelta(hours=offsets_h[k]),
                "period_hours": 6,
                "qpf_mm": float(mean_in[k] * INCH_TO_MM),
            })
    return pd.DataFrame(rows)


def load_cnrfc_qpf_archive(folder: Path | str, product_prefix: str = "RNOHD0RSA",
                           basins: tuple[str, ...] = RUSSIAN_RIVER_BASINS) -> pd.DataFrame:
    """Parse all matching CNRFC QPF files in `folder` into one deduplicated tidy QPF table."""
    src = Path(folder)
    files = sorted(p for p in src.rglob(f"{product_prefix}.*") if p.is_file() and _FNAME_TS.search(p.name))
    if not files:
        raise FileNotFoundError(f"no {product_prefix}.YYYYMMDD.HHMMz files found in {src}")
    frames = [parse_cnrfc_qpf_file(f, basins=basins) for f in files]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=["issue_time_utc", "period_end_utc", "period_hours", "qpf_mm"])
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["issue_time_utc", "period_end_utc"]).drop_duplicates(["issue_time_utc", "period_end_utc"]).reset_index(drop=True)


def qpf_features(table: pd.DataFrame, index: pd.DatetimeIndex, horizons=HORIZONS, max_age_h: float = MAX_AGE_H) -> pd.DataFrame:
    t = table.copy()
    t["issue_time_utc"] = pd.to_datetime(t["issue_time_utc"]); t["period_end_utc"] = pd.to_datetime(t["period_end_utc"])
    issues = np.sort(t["issue_time_utc"].unique())
    groups = {pd.Timestamp(i): g.sort_values("period_end_utc") for i, g in t.groupby("issue_time_utc")}
    out = np.full((len(index), len(horizons) + 1), np.nan)
    for k, now in enumerate(index):
        pos = np.searchsorted(issues, np.datetime64(now), side="right") - 1      # latest issuance <= now
        if pos < 0:
            continue
        iss = pd.Timestamp(issues[pos]); age = (now - iss) / pd.Timedelta(hours=1)
        if age > max_age_h:
            continue
        g = groups[iss]
        end = g["period_end_utc"].to_numpy(); start = end - (g["period_hours"].to_numpy() * np.timedelta64(1, "h"))
        rate = g["qpf_mm"].to_numpy(float) / g["period_hours"].to_numpy(float)       # mm per hour inside each period
        for j, H in enumerate(horizons):
            lo, hi = np.datetime64(now), np.datetime64(now + pd.Timedelta(hours=H))
            overlap = (np.minimum(end, hi) - np.maximum(start, lo)) / np.timedelta64(1, "h")
            ov = np.clip(overlap.astype(float), 0, None)
            covered = ov.sum()
            out[k, j] = float((rate * ov).sum()) if covered >= H - 1e-9 else np.nan      # NaN if the forecast does not reach H
        out[k, -1] = age
    cols = [f"qpf_{H}h" for H in horizons] + ["qpf_age_h"]
    return pd.DataFrame(out, index=index, columns=cols)


def load_or_build_qpf_features(index: pd.DatetimeIndex, base_dir: Path, horizons=HORIZONS,
                               max_age_h: float = MAX_AGE_H) -> pd.DataFrame | None:
    """Load tidy CNRFC QPF CSV (or parse data/raw/cnrfc_qpf if present) and return causal QPF features.

    Returns None cleanly if neither processed CSV nor raw RNOHD0RSA files exist.
    """
    base = Path(base_dir)
    csv_path = base / "data" / "processed" / "cnrfc_qpf_russian_river.csv"
    raw_dir = base / "data" / "raw" / "cnrfc_qpf"
    tbl = None
    if csv_path.exists():
        tbl = pd.read_csv(csv_path)
    elif raw_dir.exists():
        try:
            tbl = load_cnrfc_qpf_archive(raw_dir, product_prefix="RNOHD0RSA")
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            tbl.to_csv(csv_path, index=False)
        except FileNotFoundError:
            tbl = None
    if tbl is None or len(tbl) == 0:
        return None
    return qpf_features(tbl, index, horizons=horizons, max_age_h=max_age_h)


def synthetic_qpf_from_hourly(rain_mm: pd.Series, sigma: float = 0.0, seed: int = 0, cycles=(0, 6, 12, 18), days_ahead: int = 6) -> pd.DataFrame:
    """Build a QPF table from observed hourly basin rain: 'perfect' (sigma=0) or with multiplicative log-normal error.
    Used for oracle / sensitivity studies and tests; NOT a real forecast."""
    rng = np.random.default_rng(seed); rows = []
    idx = rain_mm.index
    for iss in idx[np.isin(idx.hour, cycles) & (idx.minute == 0)]:
        for p in range(1, days_ahead * 4 + 1):
            end = iss + pd.Timedelta(hours=6 * p); win = rain_mm[(rain_mm.index > end - pd.Timedelta(hours=6)) & (rain_mm.index <= end)]
            if len(win) < 6 or win.isna().any():
                continue
            v = float(win.sum()); v = v * float(np.exp(rng.normal(-sigma ** 2 / 2, sigma))) if sigma > 0 else v
            rows.append({"issue_time_utc": iss, "period_end_utc": end, "period_hours": 6, "qpf_mm": v})
    return pd.DataFrame(rows)
