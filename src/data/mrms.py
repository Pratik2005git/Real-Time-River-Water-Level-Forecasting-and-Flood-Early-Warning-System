#!/usr/bin/env python3
"""
MRMS MultiSensor_QPE_01H_Pass2 loader (hourly radar+gauge rainfall, 0.01 deg CONUS grid).

Reads data/raw/mrms_grib/YYYYMMDD/*.grib2.gz, crops to the Russian River box, and reduces each hour to a few
basin statistics (mean, upper/lower zone mean, max cell, wet-area fraction, coverage). Results are cached in
data/processed/mrms_basin_hourly.csv so the large GRIB files are decoded only once.

Time convention: file stamp YYYYMMDD-HH0000 = accumulation ENDING at HH:00 UTC (same convention as the ASOS rain column).
Availability: Pass2 is published about 2 h after the hour it covers, so as a model input at issue time t only hours
<= t - MRMS_AVAIL_LAG_H may be used (see `mrms_features`).
"""
from __future__ import annotations

import gzip
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import BASE_DIR

GRIB_DIR = BASE_DIR / "data" / "raw" / "mrms_grib"
CACHE = BASE_DIR / "data" / "processed" / "mrms_basin_hourly.csv"
# Box around the gauges (+margin). NOT an exact basin polygon (no GIS data in the package).
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 38.3, 39.5, -123.6, -122.5
UPPER_LAT = 38.95            # north of this ~ upstream of Hopland; south ~ Hopland -> Guerneville incl. Dry Creek
WET_MM = 0.5
MRMS_AVAIL_LAG_H = 2
_NAME = re.compile(r"_(\d{8})-(\d{2})0000\.grib2\.gz$")


def _read_message(path: Path):
    import eccodes
    raw = gzip.decompress(path.read_bytes())
    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as f:
        f.write(raw); tmp = f.name
    try:
        with open(tmp, "rb") as fh:
            gid = eccodes.codes_grib_new_from_file(fh)
            g = {k: eccodes.codes_get(gid, k) for k in ("Ni", "Nj", "latitudeOfFirstGridPointInDegrees", "latitudeOfLastGridPointInDegrees",
                                                         "longitudeOfFirstGridPointInDegrees", "longitudeOfLastGridPointInDegrees", "dataDate", "dataTime")}
            vals = eccodes.codes_get_values(gid).reshape(g["Nj"], g["Ni"])
            eccodes.codes_release(gid)
    finally:
        os.unlink(tmp)
    return g, vals


def basin_stats(path: Path) -> dict:
    g, v = _read_message(path)
    lats = np.linspace(g["latitudeOfFirstGridPointInDegrees"], g["latitudeOfLastGridPointInDegrees"], g["Nj"])
    lons = np.linspace(g["longitudeOfFirstGridPointInDegrees"], g["longitudeOfLastGridPointInDegrees"], g["Ni"])
    lons = np.where(lons > 180, lons - 360, lons)
    iy = np.where((lats >= LAT_MIN) & (lats <= LAT_MAX))[0]; ix = np.where((lons >= LON_MIN) & (lons <= LON_MAX))[0]
    sub = v[np.ix_(iy, ix)].astype("float32"); la = lats[iy]
    bad = sub < 0                                     # -3 = no radar coverage, other negatives = missing
    sub = np.where(bad, np.nan, sub)
    up = la >= UPPER_LAT
    m = _NAME.search(path.name)
    t = pd.Timestamp(f"{m.group(1)} {m.group(2)}:00")
    stamp = pd.Timestamp(f"{g['dataDate']:08d} {g['dataTime']//100:02d}:00")
    assert t == stamp, f"{path.name}: file name time {t} != GRIB time {stamp}"
    with np.errstate(all="ignore"):
        return {"time_utc": t, "mrms_mean_mm": float(np.nanmean(sub)), "mrms_upper_mm": float(np.nanmean(sub[up])), "mrms_lower_mm": float(np.nanmean(sub[~up])),
                "mrms_max_mm": float(np.nanmax(sub)) if np.isfinite(sub).any() else np.nan, "mrms_wetfrac": float(np.nanmean(sub >= WET_MM)),
                "mrms_valid_frac": float(1 - bad.mean())}


def build_cache(grib_dir: Path = GRIB_DIR, cache: Path = CACHE, verbose=True) -> pd.DataFrame:
    """Decode any files not yet in the cache (incremental: new days can be added later)."""
    old = pd.read_csv(cache, parse_dates=["time_utc"]) if cache.exists() else pd.DataFrame()
    have = set(old["time_utc"]) if len(old) else set()
    files = sorted(grib_dir.glob("*/*.grib2.gz"))
    todo = [f for f in files if pd.Timestamp(re.search(r"_(\d{8})-(\d{2})", f.name).expand(r"\1 \2:00")) not in have]
    rows = []
    for i, f in enumerate(todo, 1):
        try:
            rows.append(basin_stats(f))
        except Exception as e:                       # corrupt/partial file: record and continue
            print("  skip", f.name, repr(e)[:80])
        if verbose and i % 100 == 0:
            print(f"  decoded {i}/{len(todo)}", flush=True)
    out = pd.concat([old, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("time_utc").sort_values("time_utc")
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache, index=False, float_format="%.5f")
    return out


def load_hourly(rebuild: bool = False) -> pd.DataFrame:
    df = build_cache() if (rebuild or not CACHE.exists() or any(True for _ in GRIB_DIR.glob("*/*.grib2.gz"))) and GRIB_DIR.exists() else pd.read_csv(CACHE, parse_dates=["time_utc"])
    return df.set_index("time_utc")


def mrms_features(mrms: pd.DataFrame, index: pd.DatetimeIndex, avail_lag_h: int = MRMS_AVAIL_LAG_H) -> pd.DataFrame:
    """Causal MRMS features on an hourly index. Hour values are shifted by the publication delay before windowing.
    Hours with no MRMS file (days not downloaded) stay NaN, so windows touching them are NaN, not zero."""
    full = mrms.reindex(index)
    X = pd.DataFrame(index=index)
    for col, nm in (("mrms_mean_mm", "mrms"), ("mrms_upper_mm", "mrms_up"), ("mrms_lower_mm", "mrms_lo")):
        s = full[col].shift(avail_lag_h)
        X[f"{nm}_1h"] = s
        for w in (3, 6, 12, 24, 72):
            X[f"{nm}_sum_{w}h"] = s.rolling(w, min_periods=w).sum()
    X["mrms_max_1h"] = full["mrms_max_mm"].shift(avail_lag_h)
    X["mrms_wetfrac_1h"] = full["mrms_wetfrac"].shift(avail_lag_h)
    X["mrms_max_6h"] = full["mrms_max_mm"].shift(avail_lag_h).rolling(6, min_periods=6).max()
    return X
