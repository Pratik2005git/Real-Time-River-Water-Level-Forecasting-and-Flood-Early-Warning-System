#!/usr/bin/env python3
"""
Data layer: USGS NWIS RDB parsing, SHA-256 manifest verification, hourly dataset assembly.

Everything downstream (features, models, audits, dashboard) is computed from these files.
Timestamps are converted to UTC from the tz_cd column in each RDB.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

# gauge key -> (file, USGS id, display name, role). Order = downstream -> upstream.
STATIONS = {
    "gue": ("usgs_11467000_guerneville_iv_15min.rdb", "11467000", "Guerneville (Target GUEC1)", "target"),
    "hea": ("usgs_11464000_healdsburg_iv_15min.rdb", "11464000", "Healdsburg (Middle HEAC1)", "mainstem"),
    "hop": ("usgs_11462500_hopland_iv_15min.rdb", "11462500", "Hopland (Upper HOPC1)", "mainstem"),
    "cal": ("usgs_11461500_calpella_iv_15min.rdb", "11461500", "Calpella (Headwaters)", "headwater"),
    "lag": ("usgs_11465750_laguna_santa_rosa_iv_15min.rdb", "11465750", "Laguna de Santa Rosa", "tributary"),
    "dry": ("usgs_11465200_dry_creek_iv_15min.rdb", "11465200", "Dry Creek", "tributary"),
}
ASOS_FILE = "iem_asos_sts_uki_hourly_precip_met_2015_2026.csv"
TZ_OFFSET_H = {"PST": 8, "PDT": 7, "UTC": 0, "GMT": 0}  # hours to ADD to local time to get UTC


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(raw_dir: Path = RAW_DIR) -> dict:
    """Recompute SHA-256 for every file listed in source_manifest.json."""
    manifest = json.loads((raw_dir / "source_manifest.json").read_text(encoding="utf-8"))
    results = []
    for rec in manifest["files"]:
        p = raw_dir / rec["filename"]
        if not p.exists():
            results.append({"filename": rec["filename"], "status": "MISSING", "ok": False})
            continue
        actual = sha256_file(p)
        results.append({
            "filename": rec["filename"], "category": rec.get("category"), "expected_sha256": rec["sha256"],
            "actual_sha256": actual, "size_bytes": p.stat().st_size, "ok": actual == rec["sha256"],
            "status": "VERIFIED" if actual == rec["sha256"] else "HASH_MISMATCH",
        })
    return {"manifest_generated_at_utc": manifest.get("generated_at_utc"), "files": results,
            "n_ok": sum(r["ok"] for r in results), "n_total": len(results),
            "all_ok": all(r["ok"] for r in results)}


def parse_usgs_iv_rdb(path: Path) -> pd.DataFrame:
    """Parse a USGS instantaneous-values RDB file -> UTC-indexed DataFrame."""
    df = pd.read_csv(path, sep="\t", comment="#", dtype=str)
    df = df.iloc[1:]  # drop the RDB column-format row (5s 15s 20d ...)
    tz = df["tz_cd"].map(TZ_OFFSET_H)
    if tz.isna().any():
        raise ValueError(f"Unknown tz_cd values in {path.name}: {sorted(df.loc[tz.isna(), 'tz_cd'].unique())}")
    ts = pd.to_datetime(df["datetime"], errors="coerce") + pd.to_timedelta(tz.astype(float), unit="h")
    q_col = [c for c in df.columns if c.endswith("_00060")][0]
    h_col = [c for c in df.columns if c.endswith("_00065")][0]
    out = pd.DataFrame({
        "timestamp_utc": ts,
        "discharge_cfs": pd.to_numeric(df[q_col], errors="coerce"),
        "stage_ft": pd.to_numeric(df[h_col], errors="coerce"),
        "stage_cd": df[h_col + "_cd"],
        "discharge_cd": df[q_col + "_cd"],
    })
    out = out.dropna(subset=["timestamp_utc"]).drop_duplicates("timestamp_utc").sort_values("timestamp_utc")
    return out.set_index("timestamp_utc")


def load_gauges_15min(raw_dir: Path = RAW_DIR) -> dict:
    return {k: parse_usgs_iv_rdb(raw_dir / v[0]) for k, v in STATIONS.items()}


def load_asos_hourly_rain(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Hourly rainfall (mm) for STS (Santa Rosa) and UKI (Ukiah) plus their mean.

    ASOS routine reports at ~hh:53 carry the past-hour accumulation (p01i, inches). A report at hh:53 is
    assigned to the NEXT top-of-hour so that the value is available at (or before) the hour it is indexed
    to. Up to a few special reports within the same hour are collapsed with max().
    """
    m = pd.read_csv(raw_dir / ASOS_FILE, parse_dates=["valid"])
    m["p01i"] = pd.to_numeric(m["p01i"], errors="coerce")
    m["hour"] = m["valid"].dt.ceil("1h")
    p = m.groupby(["hour", "station"])["p01i"].max().unstack() * 25.4
    p.columns = [f"rain_{c.lower()}_mm" for c in p.columns]
    p["rain_mm"] = p.mean(axis=1, skipna=True)
    return p


def build_hourly_dataset(raw_dir: Path = RAW_DIR, gauges: dict | None = None) -> pd.DataFrame:
    """Hourly top-of-hour dataset.

    *_h_raw / *_q_raw keep gaps (used for targets and evaluation). *_h / *_q are forward-filled for at most
    6 hours (causal, never uses future values) and are the only columns used as model inputs.
    """
    gauges = gauges or load_gauges_15min(raw_dir)
    idx = pd.date_range("2018-01-01 08:00", "2026-11-07 23:00", freq="1h")
    cols = {}
    for k in ("gue", "hea", "hop", "cal", "lag"):
        g = gauges[k]
        cols[f"{k}_h_raw"] = g["stage_ft"].resample("1h").first().reindex(idx)
        cols[f"{k}_q_raw"] = g["discharge_cfs"].resample("1h").first().reindex(idx)
    df = pd.DataFrame(cols, index=idx)
    for k in ("gue", "hea", "hop", "cal", "lag"):
        df[f"{k}_h"] = df[f"{k}_h_raw"].ffill(limit=6)
        df[f"{k}_q"] = df[f"{k}_q_raw"].ffill(limit=6)
    rain = load_asos_hourly_rain(raw_dir).reindex(idx)
    df["rain_mm"] = rain["rain_mm"].fillna(0.0)
    df["rain_missing"] = rain["rain_mm"].isna().astype(int)
    df.index.name = "time_utc"
    return df
