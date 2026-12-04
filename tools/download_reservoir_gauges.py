#!/usr/bin/env python3
"""
Download 2018-2026 15-min USGS instantaneous discharge & stage RDBs for the two
active gauges isolating Lake Mendocino and Lake Sonoma regulated releases:

  1. USGS 11461000 — Russian River near Ukiah, CA (UKAC1; active 2018-2026; paired with
     downstream Hopland 11462500 to isolate Coyote Valley Dam / Lake Mendocino releases,
     since USGS 11462000 has no 2018-2026 15-min NWIS IV telemetry)
  2. USGS 11465350 — Dry Creek near Mouth near Healdsburg, CA (DRIC1; active 2018-2026;
     Lake Sonoma / Warm Springs Dam regulated corridor)

Uses gzip transfer, exponential-backoff retries, and per-year caching under
data/raw/reservoirs/.cache/ so data/raw/source_manifest.json remains untouched.

Usage:
    python tools/download_reservoir_gauges.py
"""
from __future__ import annotations

import argparse
import gzip
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "raw" / "reservoirs"
USGS_IV_URL = "https://waterservices.usgs.gov/nwis/iv/"
UA = "HydroAudit-Hybrid/2.2 (reservoir-download)"

RESERVOIR_GAUGES = {
    "ukia": ("11461000", "usgs_11461000_ukiah_westfork_iv_15min.rdb", "Russian R nr Ukiah (UKAC1; isolates Lake Mendocino release with Hopland)"),
    "sono": ("11465350", "usgs_11465350_lake_sonoma_dry_creek_iv_15min.rdb", "Lake Sonoma / Warm Springs Dam (Dry Creek nr Mouth nr Healdsburg, DRIC1)"),
}


def _fetch_text(url: str, timeout: int = 90, retries: int = 4) -> str:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                return raw.decode("utf-8", errors="replace")
        except Exception as exc:
            last_exc = exc
            wait = 2.0 * (2 ** attempt)
            if attempt + 1 < retries:
                print(f"[retry {attempt + 1}/{retries - 1} in {wait:.0f}s: {exc}]", end=" ", flush=True)
                time.sleep(wait)
    raise last_exc  # type: ignore[misc]


def download_site_by_year(site_no: str, start_year: int, end_year: int, dest: Path) -> int:
    """Download one USGS IV site year-by-year (with cache + retries) and merge into one clean RDB file."""
    cache_dir = dest.parent / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    header_lines: list[str] = []
    data_lines: list[str] = []
    for yr in range(start_year, end_year + 1):
        s_dt = f"{yr}-01-01"
        e_dt = f"{yr}-12-31" if yr < end_year else f"{end_year}-11-08"
        chunk = cache_dir / f"{site_no}_{yr}.rdb"
        if chunk.exists() and chunk.stat().st_size > 200:
            txt = chunk.read_text(encoding="utf-8", errors="replace")
            print(f"  cached   USGS {site_no} {s_dt}..{e_dt} ...", end=" ", flush=True)
        else:
            url = f"{USGS_IV_URL}?format=rdb&sites={site_no}&startDT={s_dt}&endDT={e_dt}&parameterCd=00060,00065"
            print(f"  fetching USGS {site_no} {s_dt}..{e_dt} ...", end=" ", flush=True)
            txt = _fetch_text(url, timeout=90, retries=4)
            chunk.write_text(txt, encoding="utf-8")
            time.sleep(0.5)
        raw = [l for l in txt.splitlines() if l.strip() and not l.startswith("#")]
        if len(raw) < 3:
            print("0 rows")
            continue
        if not header_lines:
            header_lines = raw[:2]
        yr_rows = raw[2:]
        data_lines.extend(yr_rows)
        print(f"{len(yr_rows):,} rows")

    if not header_lines or not data_lines:
        print(f"  [warn] No data downloaded for USGS {site_no}; skipping")
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(header_lines + data_lines) + "\n", encoding="utf-8")
    return len(data_lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Download 2018-2026 USGS reservoir corridor 15-min RDBs")
    ap.add_argument("--start-year", type=int, default=2018)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    for key, (site_no, fname, label) in RESERVOIR_GAUGES.items():
        print(f"\n[{key}] {label} (USGS {site_no})")
        dest = out_dir / fname
        n = download_site_by_year(site_no, args.start_year, args.end_year, dest)
        if n > 0:
            print(f"  wrote {dest} ({n:,} 15-min rows, {dest.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
