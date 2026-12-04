#!/usr/bin/env python3
"""
Download 2018-2026 hourly gridded ERA5 precipitation & soil moisture across four
Russian River sub-basin points via the free Open-Meteo Historical Weather API
(https://archive-api.open-meteo.com/v1/archive, pinned to models=era5, timezone=UTC):

  1. cazadero    (38.53, -123.08) â€” Coastal Range orographic max (~80 in/yr, below Healdsburg)
  2. guerneville (38.51, -122.93) â€” Lower mainstem / USGS 11467000 (RIOC1)
  3. healdsburg  (38.61, -122.87) â€” Middle Russian River corridor
  4. hopland     (38.97, -123.12) â€” Upper Russian River corridor

Saves into data/processed/era5_russian_river_hourly.csv (leaves data/raw/source_manifest.json untouched).

Usage:
    python tools/download_gridded_precip_soil.py
"""
from __future__ import annotations

import argparse
import gzip, ssl
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_CSV = ROOT / "data" / "processed" / "era5_russian_river_hourly.csv"
CACHE_DIR = ROOT / "data" / "processed" / ".era5_cache"
API_URL = "https://archive-api.open-meteo.com/v1/archive"
UA = "HydroAudit-Hybrid/2.2 (era5-basin-download)"

POINTS = {
    "caz": (38.53, -123.08, "Cazadero / Coastal Range"),
    "gue": (38.51, -122.93, "Guerneville / Hacienda Bridge"),
    "hea": (38.61, -122.87, "Healdsburg"),
    "hop": (38.97, -123.12, "Hopland"),
}
VARS = "precipitation,soil_moisture_0_to_7cm,soil_moisture_7_to_28cm"


def _fetch_json(url: str, timeout: int = 60, retries: int = 4) -> dict:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
            ctx = ssl._create_unverified_context()
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            last_exc = exc
            wait = 2.0 * (2 ** attempt)
            if attempt + 1 < retries:
                print(f"[retry {attempt + 1}/{retries - 1} in {wait:.0f}s: {exc}]", end=" ", flush=True)
                time.sleep(wait)
    raise last_exc  # type: ignore[misc]


def download_point(key: str, lat: float, lon: float, start_year: int, end_year: int) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for yr in range(start_year, end_year + 1):
        s_dt = f"{yr}-01-01"
        e_dt = f"{yr}-12-31" if yr < end_year else f"{end_year}-11-08"
        cache_f = CACHE_DIR / f"era5_{key}_{yr}.json"
        if cache_f.exists() and cache_f.stat().st_size > 200:
            data = json.loads(cache_f.read_text(encoding="utf-8"))
            print(f"  cached   {key} {s_dt}..{e_dt}", flush=True)
        else:
            qs = urllib.parse.urlencode({
                "latitude": lat,
                "longitude": lon,
                "start_date": s_dt,
                "end_date": e_dt,
                "hourly": VARS,
                "models": "era5",
                "timezone": "UTC",
            })
            print(f"  fetching {key} {s_dt}..{e_dt} ...", end=" ", flush=True)
            data = _fetch_json(f"{API_URL}?{qs}")
            cache_f.write_text(json.dumps(data), encoding="utf-8")
            print(f"{len(data.get('hourly', {}).get('time', [])):,} h", flush=True)
            time.sleep(0.4)
        h = data.get("hourly", {})
        if not h.get("time"):
            continue
        frames.append(pd.DataFrame({
            "time_utc": pd.to_datetime(h["time"]),
            f"era5_rain_{key}_mm": pd.to_numeric(h["precipitation"], errors="coerce"),
            f"era5_sm07_{key}": pd.to_numeric(h["soil_moisture_0_to_7cm"], errors="coerce"),
            f"era5_sm28_{key}": pd.to_numeric(h["soil_moisture_7_to_28cm"], errors="coerce"),
        }))
    out = pd.concat(frames, ignore_index=True).drop_duplicates("time_utc").sort_values("time_utc")
    return out.set_index("time_utc")


def main() -> int:
    ap = argparse.ArgumentParser(description="Download 2018-2026 ERA5 hourly precip & soil moisture for Russian River")
    ap.add_argument("--start-year", type=int, default=2018)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--out", type=str, default=str(OUT_CSV))
    args = ap.parse_args()

    parts = []
    for key, (lat, lon, label) in POINTS.items():
        print(f"\n[{key}] {label} ({lat}, {lon})")
        parts.append(download_point(key, lat, lon, args.start_year, args.end_year))
    merged = pd.concat(parts, axis=1).sort_index()
    # Basin mean gridded precip & coastal-minus-valley gradient + basin mean soil moisture
    rain_cols = [f"era5_rain_{k}_mm" for k in POINTS]
    sm07_cols = [f"era5_sm07_{k}" for k in POINTS]
    sm28_cols = [f"era5_sm28_{k}" for k in POINTS]
    merged["era5_rain_basin_mm"] = merged[rain_cols].mean(axis=1)
    merged["era5_sm07_basin"] = merged[sm07_cols].mean(axis=1)
    merged["era5_sm28_basin"] = merged[sm28_cols].mean(axis=1)
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(dest, float_format="%.4f")
    print(f"\nwrote {dest} ({len(merged):,} hourly rows, {dest.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

