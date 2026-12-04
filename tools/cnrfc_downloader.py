#!/usr/bin/env python3
"""
CNRFC downloader that VERIFIES every file before keeping it (standard library only).

Why this exists: an earlier script saved the same wrong file (Humboldt, newest cycle) under 72 different names because it
never checked what it downloaded. Here nothing is saved unless the content proves it is the requested product.

1) Russian/Napa hourly deterministic CSV zips  (stage SSTG in ft, flow QINE/SQIN in kcfs)
     python cnrfc_downloader.py --start 2025-02-05 --end 2025-02-05            # one-day test FIRST
     python cnrfc_downloader.py --preset storms                                 # the three test storms
     python cnrfc_downloader.py --preset full                                   # 2024-10-01 .. 2026-11-07
   URL tried (one only, no guessing, no page scraping):  https://www.cnrfc.noaa.gov/csv/YYYYMMDDHH_RussianNapa_csv_export.zip
   A file is kept only if it is a zip whose single CSV is named exactly like the requested zip, whose header contains the
   column GUEC1, and whose first timestamp is about 5 days before the cycle time.
   If every old cycle is reported as "not available (404)", the /csv/ folder holds only recent cycles: use the
   'Forecast Groups Archive' form on the same page (group Russian/Napa, start/end date + hour) in a browser instead.

2) QPF archive text products (e.g. RNOHD0RSA, RNOHD2RSA)  - needs the product directory from the archive page
     python cnrfc_downloader.py --qpf-product RNOHD0RSA --qpf-dir <productDir> --start 2025-02-05 --end 2025-02-05
   <productDir> = last folder in the "Index of /archive/yyyy/Mmm/<productDir>" line after you click
   "Search CNRFC Archive" for that product on https://www.cnrfc.noaa.gov/arc_search.php
   Without --qpf-dir the script probes a few likely names and tells you which one answered.

Every run writes download_report.json (one entry per file with status and reason) and exits 1 if anything was rejected.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE = os.environ.get("CNRFC_BASE", "https://www.cnrfc.noaa.gov")
UA = "Mozilla/5.0 HydroAudit-CNRFC-Downloader/3.0"
CYCLES = ("00", "06", "12", "18")
POINT = "GUEC1"
PRESETS = {"storms": [(dt.date(2024, 11, 19), dt.date(2024, 11, 24)), (dt.date(2025, 2, 1), dt.date(2025, 2, 7)), (dt.date(2026, 1, 3), dt.date(2026, 1, 7))],
           "full": [(dt.date(2024, 10, 1), dt.date(2026, 11, 7))]}
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def get(url: str, timeout: int = 60, tries: int = 3):
    last = None
    for k in range(tries):
        try:
            with urlopen(Request(url, headers={"User-Agent": UA}), timeout=timeout) as r:
                return r.status, r.read(), {k.lower(): v for k, v in r.headers.items()}
        except HTTPError as e:
            if e.code in (403, 404):
                return e.code, b"", {}
            last = f"HTTP {e.code}"
        except (URLError, TimeoutError, OSError) as e:
            last = str(e)
        time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"network error: {last}")


def validate_deterministic(data: bytes, zip_name: str):
    """Return (ok, reason). Content must prove it is exactly the requested Russian/Napa cycle."""
    if not zipfile.is_zipfile(io.BytesIO(data)):
        return False, "not a zip file (probably an HTML error page)"
    m = re.match(r"(\d{10})_([A-Za-z0-9_]+)_csv_export\.zip$", zip_name)
    z = zipfile.ZipFile(io.BytesIO(data)); names = z.namelist()
    csvs = [n for n in names if n.lower().endswith(".csv")]
    if len(csvs) != 1:
        return False, f"expected exactly one CSV inside, found {names}"
    if csvs[0].lower() != zip_name[:-4].lower() + ".csv":
        return False, f"zip is named {zip_name} but contains {csvs[0]} (wrong group or wrong cycle)"
    lines = z.read(csvs[0]).decode("utf-8", "replace").splitlines()
    if len(lines) < 5 or POINT not in [c.strip().upper() for c in lines[0].split(",")]:
        return False, f"header has no {POINT} column: {lines[0][:80] if lines else '(empty)'}"
    try:
        issue = dt.datetime.strptime(m.group(1), "%Y%m%d%H")
        first = dt.datetime.strptime(lines[2].split(",")[0].strip(), "%Y-%m-%d %H:%M:%S")
    except Exception:
        return False, "could not read the first timestamp"
    if not (dt.timedelta(days=4) <= issue - first <= dt.timedelta(days=6)):
        return False, f"first timestamp {first} is not ~5 days before the cycle {issue}"
    return True, "ok"


def daterange(a: dt.date, b: dt.date):
    while a <= b:
        yield a
        a += dt.timedelta(days=1)


def run_deterministic(ranges, out: Path, delay: float):
    out.mkdir(parents=True, exist_ok=True); report = []
    for a, b in ranges:
        for d in daterange(a, b):
            for c in CYCLES:
                name = f"{d:%Y%m%d}{c}_RussianNapa_csv_export.zip"; dest = out / name
                if dest.exists():
                    ok, why = validate_deterministic(dest.read_bytes(), name)
                    if ok:
                        report.append({"file": name, "status": "exists_valid"}); continue
                    dest.unlink()                                       # an earlier bad file is removed, never trusted
                try:
                    status, body, _ = get(f"{BASE}/csv/{name}")
                except RuntimeError as e:
                    report.append({"file": name, "status": "error", "reason": str(e)}); continue
                if status != 200 or not body:
                    report.append({"file": name, "status": "not_available", "reason": f"HTTP {status}"})
                else:
                    ok, why = validate_deterministic(body, name)
                    if ok:
                        dest.write_bytes(body); report.append({"file": name, "status": "downloaded", "bytes": len(body)})
                    else:
                        report.append({"file": name, "status": "REJECTED", "reason": why})
                time.sleep(delay)
    return report


def list_dir(url: str):
    status, body, _ = get(url)
    if status != 200:
        return None
    return re.findall(r'href="([^"?#/][^"?#]*)"', body.decode("utf-8", "replace"))


def run_qpf(product: str, product_dir: str | None, a: dt.date, b: dt.date, out: Path, delay: float):
    out.mkdir(parents=True, exist_ok=True); report = []
    months = sorted({((d.year, d.month)) for d in daterange(a - dt.timedelta(days=1), b + dt.timedelta(days=1))})
    cands = [product_dir] if product_dir else [product, product.lower(), product.upper(), "qpf", "RNOHD0RSA".lower()]
    chosen = None
    y, m = months[0]
    for cd in dict.fromkeys(c for c in cands if c):
        if list_dir(f"{BASE}/archive/{y}/{MON[m-1]}/{cd}/") is not None:
            chosen = cd; break
    if not chosen:
        return [{"status": "need_product_dir", "reason": f"none of {cands} answered; click 'Search CNRFC Archive' for {product} on arc_search.php and pass the folder shown after 'Index of /archive/yyyy/Mmm/' as --qpf-dir"}]
    for (y, m) in months:
        names = list_dir(f"{BASE}/archive/{y}/{MON[m-1]}/{chosen}/") or []
        for n in names:
            if product.lower() not in n.lower():
                continue
            mm = re.search(r"(20\d{6})", n)
            if not mm or not (a <= dt.datetime.strptime(mm.group(1), "%Y%m%d").date() <= b):
                continue
            dest = out / n
            if dest.exists():
                report.append({"file": n, "status": "exists"}); continue
            status, body, hdr = get(f"{BASE}/archive/{y}/{MON[m-1]}/{chosen}/{n}")
            if status != 200 or body.lstrip()[:15].lower().startswith((b"<!doctype", b"<html")) or len(body) < 40:
                report.append({"file": n, "status": "REJECTED", "reason": f"HTTP {status} / HTML / empty"})
            else:
                dest.write_bytes(body); report.append({"file": n, "status": "downloaded", "bytes": len(body)})
            time.sleep(delay)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS)); ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--out", default="data/raw/cnrfc_deterministic"); ap.add_argument("--qpf-product"); ap.add_argument("--qpf-dir")
    ap.add_argument("--qpf-out", default="data/raw/cnrfc_qpf"); ap.add_argument("--delay", type=float, default=0.3)
    a = ap.parse_args(argv)
    if a.preset:
        ranges = PRESETS[a.preset]
    elif a.start:
        ranges = [(dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end or a.start))]
    else:
        ap.error("give --preset or --start [--end]")
    if a.qpf_product:
        report = []
        for r in ranges:
            report += run_qpf(a.qpf_product, a.qpf_dir, r[0], r[1], Path(a.qpf_out), a.delay)
        rp = Path(a.qpf_out) / "download_report.json"
    else:
        report = run_deterministic(ranges, Path(a.out), a.delay); rp = Path(a.out) / "download_report.json"
    rp.parent.mkdir(parents=True, exist_ok=True); rp.write_text(json.dumps(report, indent=1))
    counts = {}
    for r in report:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("SUMMARY:", json.dumps(counts))
    for r in report:
        if r["status"] in ("REJECTED", "error", "need_product_dir"):
            print(f"  {r['status']}: {r.get('file', '')} {r.get('reason', '')}")
    nad = [r["file"] for r in report if r["status"] == "not_available"]
    if nad:
        print(f"  {len(nad)} files not available at {BASE}/csv/ (first: {nad[0]}). If ALL old cycles are missing, use the archive form in a browser.")
    return 1 if any(r["status"] in ("REJECTED", "error", "need_product_dir") for r in report) else 0


if __name__ == "__main__":
    sys.exit(main())
