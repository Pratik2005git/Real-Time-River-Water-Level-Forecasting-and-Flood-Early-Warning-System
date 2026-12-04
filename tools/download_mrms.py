#!/usr/bin/env python3
"""
Download hourly MRMS gauge-corrected precipitation (QPE) for the Russian River basin.

For every hour in [--start, --end] the script fetches the CONUS GRIB2 file, crops it to the basin box, block-averages
5x5 cells (0.01 deg -> 0.05 deg), discards the CONUS file, and writes one compact NPZ per month to --out.
Re-running resumes: a month is skipped only if a file for exactly the same hour range exists (range is part of the file name).

Sources (tried in order for each hour; the source actually used is recorded):
  1. NOAA MRMS open-data bucket (no account):  MultiSensor_QPE_01H_Pass2  (archive starts Oct 2020)
  2. Same bucket, Pass1 (fallback when Pass2 is missing)
  3. Iowa State MTArchive:                     GaugeCorr_QPE_01H          (older MRMS, before the Oct 2020 change)

Usage:
  pip install numpy eccodes
  python tools/download_mrms.py --start 2025-02-05T00 --end 2025-02-06T23 --out data/raw/mrms     # 2-day test first!
  python tools/download_mrms.py --start 2018-01-01T08 --end 2026-11-08T00 --out data/raw/mrms --workers 8
"""
import argparse
import datetime as dt
import gzip
import os
import sys
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# Basin box = gauge coordinates + margin (lat 38.3..39.5 N, lon 123.6..122.5 W)
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 38.3, 39.5, -123.6, -122.5
BLOCK = 5
AWS = os.environ.get("MRMS_AWS_BASE", "https://noaa-mrms-pds.s3.amazonaws.com/CONUS")
IEM = os.environ.get("MRMS_IEM_BASE", "https://mtarchive.geol.iastate.edu")


def candidate_urls(t: dt.datetime):
    d, h = t.strftime("%Y%m%d"), t.strftime("%H")
    return [
        (1, f"{AWS}/MultiSensor_QPE_01H_Pass2_00.00/{d}/MRMS_MultiSensor_QPE_01H_Pass2_00.00_{d}-{h}0000.grib2.gz"),
        (2, f"{AWS}/MultiSensor_QPE_01H_Pass1_00.00/{d}/MRMS_MultiSensor_QPE_01H_Pass1_00.00_{d}-{h}0000.grib2.gz"),
        (0, f"{IEM}/{t:%Y}/{t:%m}/{t:%d}/mrms/ncep/GaugeCorr_QPE_01H/GaugeCorr_QPE_01H_00.00_{d}-{h}0000.grib2.gz"),
    ]


def fetch(url: str, tries: int = 3):
    """Returns (bytes | None, reason). reason is '' on success."""
    reason = ""
    for _ in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read(), ""
        except urllib.error.HTTPError as e:
            reason = f"HTTP {e.code}"
            if e.code in (403, 404):
                return None, reason                  # object does not exist at this URL
        except Exception as e:                       # DNS, proxy, firewall, TLS, timeout ...
            reason = f"network error: {type(e).__name__}: {e}"
    return None, reason


def decode_crop(raw_gz: bytes):
    """GRIB2 (gzipped) -> (lat[ny], lon[nx], field[ny, nx]) cropped to the basin and block-averaged."""
    import eccodes
    data = gzip.decompress(raw_gz)
    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as f:
        f.write(data); path = f.name
    try:
        with open(path, "rb") as fh:
            gid = eccodes.codes_grib_new_from_file(fh)
            ni, nj = eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj")
            lat0 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"); lat1 = eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees")
            lon0 = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"); lon1 = eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees")
            vals = eccodes.codes_get_values(gid).reshape(nj, ni)
            eccodes.codes_release(gid)
    finally:
        os.unlink(path)
    lats = np.linspace(lat0, lat1, nj); lons = np.linspace(lon0, lon1, ni)
    lons = np.where(lons > 180, lons - 360, lons)
    iy = np.where((lats >= LAT_MIN) & (lats <= LAT_MAX))[0]; ix = np.where((lons >= LON_MIN) & (lons <= LON_MAX))[0]
    sub = vals[np.ix_(iy, ix)].astype("float32")
    sub[sub < 0] = np.nan                         # MRMS: -3 = no coverage, -1/-999 = missing
    ny, nx = (len(iy) // BLOCK) * BLOCK, (len(ix) // BLOCK) * BLOCK
    sub = sub[:ny, :nx]
    with np.errstate(all="ignore"):
        agg = np.nanmean(sub.reshape(ny // BLOCK, BLOCK, nx // BLOCK, BLOCK), axis=(1, 3))
    la = lats[iy][:ny].reshape(-1, BLOCK).mean(1); lo = lons[ix][:nx].reshape(-1, BLOCK).mean(1)
    return la.astype("float32"), lo.astype("float32"), agg.astype("float32")


def work(t: dt.datetime):
    reasons = []
    for code, url in candidate_urls(t):
        raw, why = fetch(url)
        if raw is None:
            reasons.append(f"download {why}: {url}")
            continue
        try:
            la, lo, a = decode_crop(raw)
            return t, code, la, lo, a, ""
        except ImportError as e:
            return t, -1, None, None, None, f"GRIB READER MISSING ({e}). Install eccodes (see instructions)."
        except Exception as e:
            reasons.append(f"downloaded but could not decode ({type(e).__name__}: {e}): {url}")
    return t, -1, None, None, None, " | ".join(reasons)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="UTC, e.g. 2018-01-01T08"); ap.add_argument("--end", required=True)
    ap.add_argument("--out", default="data/raw/mrms"); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    t0, t1 = dt.datetime.fromisoformat(a.start), dt.datetime.fromisoformat(a.end)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    hours = []
    t = t0
    while t <= t1:
        hours.append(t); t += dt.timedelta(hours=1)
    months = sorted({(h.year, h.month) for h in hours})
    log = open(out / "download_log.csv", "a", encoding="utf-8")
    with ProcessPoolExecutor(a.workers) as ex:
        for (y, m) in months:
            hs = [h for h in hours if (h.year, h.month) == (y, m)]
            f = out / f"mrms_qpe01h_{y}{m:02d}_{hs[0]:%d%H}-{hs[-1]:%d%H}.npz"   # range in name: a short test run can never masquerade as a full month
            if f.exists():
                print("skip", f.name); continue
            res = list(ex.map(work, hs, chunksize=4))
            ok = [r for r in res if r[1] >= 0]
            for r in res:
                log.write(f"{r[0]:%Y-%m-%dT%H},{r[1]},\"{r[5][:400]}\"\n")
            log.flush()
            if not ok:
                print(f"{y}-{m:02d}: NO FILES OBTAINED. First failure reasons:")
                for r in res[:2]:
                    print("   ", r[0].strftime("%Y-%m-%dT%H"), "->", r[5][:900])
                continue
            if len(ok) < len(hs):
                missing = [r for r in res if r[1] < 0]
                print(f"   note: {len(missing)} hours missing; e.g. {missing[0][0]:%Y-%m-%dT%H}: {missing[0][5][:300]}")
            la, lo = ok[0][2], ok[0][3]
            field = np.full((len(hs), len(la), len(lo)), np.nan, "float32"); src = np.full(len(hs), -1, "int8")
            idx = {h: i for i, h in enumerate(hs)}
            for r in ok:
                field[idx[r[0]]] = r[4]; src[idx[r[0]]] = r[1]
            np.savez_compressed(f, time_utc=np.array([f"{h:%Y-%m-%dT%H:00:00}" for h in hs]), lat=la, lon=lo, precip_mm_1h=field, source=src)
            print(f"{y}-{m:02d}: {len(ok)}/{len(hs)} hours  (sources used: {dict(zip(*np.unique(src[src>=0], return_counts=True)))})  -> {f.name}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
