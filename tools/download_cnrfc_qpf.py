#!/usr/bin/env python3
"""
Download & extract CNRFC QPF archives (RNOHD0RSA = hd0, RNOHD2RSA = hd2) via
CNRFC's official batch endpoint (/includes/handleDownload.php -> /export/<file>).

Usage:
    python tools/download_cnrfc_qpf.py --start 2025-02-05 --end 2025-02-05
    python tools/download_cnrfc_qpf.py --preset storms
    python tools/download_cnrfc_qpf.py --preset full
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import tarfile
import time
import zipfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE = "https://www.cnrfc.noaa.gov"
UA = "Mozilla/5.0 HydroAudit-QPF-Downloader/3.0"
DEFAULT_OUT = Path(r"C:\Users\Kajal\Downloads\files\HydroAudit_Hybrid_Flood_Platform\data\raw\cnrfc_qpf")
PRODUCTS = {"RNOHD0RSA": "hd0", "RNOHD2RSA": "hd2"}
PRESETS = {
    "storms": [
        (dt.date(2024, 11, 19), dt.date(2024, 11, 24)),
        (dt.date(2025, 2, 1), dt.date(2025, 2, 7)),
        (dt.date(2026, 1, 3), dt.date(2026, 1, 7)),
    ],
    # Split full period into yearly chunks so each server-side batch stays fast
    "full": [
        (dt.date(2024, 10, 1), dt.date(2025, 9, 30)),
        (dt.date(2025, 10, 1), dt.date(2026, 11, 7)),
    ],
}


def request_batch(prod_code: str, start: dt.date, end: dt.date, timeout: int = 180) -> str:
    payload = urlencode({
        "prod": prod_code,
        "startDate": start.isoformat(),
        "endDate": end.isoformat(),
        "type": "webArchive",
    }).encode("utf-8")
    req = Request(
        f"{BASE}/includes/handleDownload.php",
        data=payload,
        headers={
            "User-Agent": UA,
            "Content-Type": "application/x-www-form-urlencoded",
            "Referer": f"{BASE}/arc_search.php",
            "X-Requested-With": "XMLHttpRequest",
        },
        method="POST",
    )
    with urlopen(req, timeout=timeout) as r:
        out = r.read().decode("utf-8", "replace").strip()
    parts = out.split(";")
    if parts[0] != "SUCCESS" or len(parts) < 2:
        raise RuntimeError(f"CNRFC batch error for {prod_code} ({start}..{end}): {out}")
    return parts[1].strip()


def download_and_extract(remote_file: str, out_dir: Path, timeout: int = 180) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    req = Request(f"{BASE}/export/{remote_file}", headers={"User-Agent": UA})
    with urlopen(req, timeout=timeout) as r:
        data = r.read()

    saved: list[str] = []
    bio = io.BytesIO(data)
    if zipfile.is_zipfile(bio):
        bio.seek(0)
        with zipfile.ZipFile(bio) as zf:
            for member in zf.namelist():
                if member.endswith("/"):
                    continue
                name = Path(member).name
                content = zf.read(member)
                if len(content) >= 40:
                    (out_dir / name).write_bytes(content)
                    saved.append(name)
    else:
        bio.seek(0)
        try:
            with tarfile.open(fileobj=bio, mode="r:*") as tf:
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    content = f.read()
                    if len(content) >= 40:
                        name = Path(m.name).name
                        (out_dir / name).write_bytes(content)
                        saved.append(name)
        except tarfile.TarError:
            # Single plain-text file fallback
            name = Path(remote_file).name
            (out_dir / name).write_bytes(data)
            saved.append(name)
    return saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="storms")
    ap.add_argument("--start", help="YYYY-MM-DD (overrides --preset)")
    ap.add_argument("--end", help="YYYY-MM-DD")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    ranges = [(dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end or args.start))] if args.start else PRESETS[args.preset]
    report = []
    total_files = 0

    for prod_name, prod_code in PRODUCTS.items():
        for a, b in ranges:
            print(f"[{prod_name} / {prod_code}] Requesting {a} .. {b} ...")
            try:
                remote = request_batch(prod_code, a, b)
                files = download_and_extract(remote, args.out)
                total_files += len(files)
                print(f"  -> extracted {len(files)} files from {remote}")
                report.append({"product": prod_name, "start": str(a), "end": str(b), "remote": remote, "n_files": len(files), "status": "ok"})
            except Exception as e:
                print(f"  -> ERROR: {e}")
                report.append({"product": prod_name, "start": str(a), "end": str(b), "status": "error", "error": str(e)})
            time.sleep(1.0)

    (args.out / "download_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Done. Extracted {total_files} files into: {args.out}")


if __name__ == "__main__":
    main()