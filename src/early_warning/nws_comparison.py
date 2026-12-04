#!/usr/bin/env python3
"""
Head-to-head comparison with the official NWS (CNRFC) forecasts for Russian River near Guerneville (USGS 11467000).

Important station mapping verified against NOAA Water (https://water.noaa.gov/gauges/rioc1) and CNRFC archives:
  * USGS 11467000 ("Russian River near Guerneville", at Hacienda Bridge) = CNRFC **RIOC1** (Action: 31.0 ft, Minor Flood: 34.0 ft).
  * CNRFC **GUEC1** ("Russian River - Guerneville") is a separate forecast point downstream in downtown Guerneville (Action: 29 / Flood: 32 / Mod: 35 / Maj: 40 ft).

Input: CNRFC "Short-Range Hourly Deterministic CSV" archive files for the forecast group Russian/Napa
(https://www.cnrfc.noaa.gov/deterministicHourlyProductCSV.php, forecast cycles 00/06/12/18 UTC), one zip per cycle named
YYYYMMDDHH_RussianNapa_csv_export.zip. In RussianNapa CSV exports, RIOC1 and GUEC1 are exported as discharge QINE (kcfs),
not stage SSTG. This module supports both direct stage (SSTG) and discharge (QINE) with empirical USGS rating-curve conversion.

Fair-comparison rules implemented here:
  * Only cycles whose issue time is inside the test period are scored; both systems forecast the same valid times.
  * Our forecast for cycle c is the hybrid model forecast issued at hour c (it uses data up to c, as NWS did).
  * Verifying truth = USGS stage at the valid time (same for both).
  * Only valid times strictly after the issue time count as forecasts (the observed part of the CSV is excluded).
The parser accepts the layouts described below and fails loudly (listing the columns it found) rather than guessing.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import BASE_DIR
from src.models import metrics as M

POINT = "GUEC1"                       # legacy default kept for backward-compatible unit tests
USGS_11467000_CNRFC_POINT = "RIOC1"   # verified CNRFC ID for USGS 11467000 (Russian River at Hacienda Bridge)
HORIZONS = (1, 3, 6, 12, 24)
_NAME = re.compile(r"(\d{10})_RussianNapa_csv_export\.zip$", re.I)


def issue_time_from_name(path) -> pd.Timestamp:
    m = _NAME.search(Path(path).name)
    if not m:
        raise ValueError(f"cannot read the forecast cycle from file name {Path(path).name!r} (expected YYYYMMDDHH_RussianNapa_csv_export.zip)")
    return pd.Timestamp(m.group(1)[:8] + " " + m.group(1)[8:] + ":00")


def _parse_csv(text: str, name: str, point: str = POINT, param: str = "SSTG") -> pd.DataFrame | None:
    """Return tidy frame [valid_time_utc, stage_ft] for `point` & `param` from one CSV, or None if `point` is absent.

    Layout A (one file per point): file name contains `point`; first column = timestamp; a column whose header contains
    `param` (or 'stage' when param=='SSTG').
    Layout B (wide file): a header row naming the point and a parameter row with `param` (e.g., SSTG or QINE).
    """
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
    if not lines:
        return None
    cells = [[c.strip() for c in l.split(",")] for l in lines[:6]]
    if point.lower() in name.lower():                                      # layout A
        df = pd.read_csv(io.StringIO("\n".join(lines)))
        cols = list(df.columns)
        val_cols = [c for c in cols if param.lower() in c.lower() or (param == "SSTG" and "stage" in c.lower())]
        if not val_cols:
            raise ValueError(f"{name}: no stage column (SSTG/stage) among {cols}" if param == "SSTG" else f"{name}: no {param} column among {cols}")
        t = pd.to_datetime(df[cols[0]], errors="coerce")
        return pd.DataFrame({"valid_time_utc": t, "stage_ft": pd.to_numeric(df[val_cols[0]], errors="coerce")}).dropna(subset=["valid_time_utc"])
    # layout B: find the column(s) belonging to the point and parameter
    header_rows = [r for r in cells[:4]]
    point_cols = [i for r in header_rows for i, c in enumerate(r) if c.upper() == point.upper()]
    if not point_cols:
        return None
    param_row = next((r for r in header_rows if any(param.upper() in c.upper() for c in r)), None)
    if param_row is None:
        raise ValueError(f"{name}: found {point} but no {param} parameter row; header rows: {header_rows}")
    idx = [i for i in point_cols if i < len(param_row) and param.upper() in param_row[i].upper()]
    if not idx:
        raise ValueError(f"{name}: {point} has no {param} column; header rows: {header_rows}")
    n_head = max(header_rows.index(r) for r in header_rows if r is param_row or point.upper() in [c.upper() for c in r]) + 1
    data = pd.read_csv(io.StringIO("\n".join(lines[n_head:])), header=None)
    t = pd.to_datetime(data[0], errors="coerce")
    return pd.DataFrame({"valid_time_utc": t, "stage_ft": pd.to_numeric(data[idx[0]], errors="coerce")}).dropna(subset=["valid_time_utc"])


_INNER = re.compile(r"(\d{10})_([A-Za-z0-9_]+?)_csv_export\.csv$", re.I)


def load_cycle(zip_path, point: str = POINT, param: str = "SSTG") -> pd.DataFrame:
    """One forecast cycle -> tidy frame [issue_time_utc, valid_time_utc, stage_ft (or q_kcfs/q_cfs), is_forecast]."""
    issue = issue_time_from_name(zip_path)
    found = None
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            if not n.lower().endswith(".csv"):
                continue
            m = _INNER.search(n)
            if m:                                                           # the CSV's own name must agree with the zip name
                inner_issue = pd.Timestamp(m.group(1)[:8] + " " + m.group(1)[8:] + ":00")
                if m.group(2).lower() != "russiannapa" or inner_issue != issue:
                    raise ValueError(f"{Path(zip_path).name}: file name says RussianNapa cycle {issue:%Y-%m-%d %H}Z but it contains "
                                     f"{m.group(2)} cycle {inner_issue:%Y-%m-%d %H}Z (mislabelled or wrongly downloaded file)")
            df = _parse_csv(z.read(n).decode("utf-8", "replace"), n, point=point, param=param)
            if df is not None and len(df):
                found = df; break
    if found is None:
        raise ValueError(f"{Path(zip_path).name}: no CSV with {point} {'stage' if param == 'SSTG' else param} found")
    found = found.sort_values("valid_time_utc").drop_duplicates("valid_time_utc")
    if param.upper() == "QINE":
        found = found.rename(columns={"stage_ft": "q_kcfs"})
        found["q_cfs"] = found["q_kcfs"] * 1000.0
    found.insert(0, "issue_time_utc", issue)
    found["is_forecast"] = found["valid_time_utc"] > issue
    return found


def load_archive(folder, point: str = POINT, param: str = "SSTG") -> pd.DataFrame:
    frames = [load_cycle(p, point=point, param=param) for p in sorted(Path(folder).glob("*_RussianNapa_csv_export.zip"))]
    if not frames:
        raise FileNotFoundError(f"no *_RussianNapa_csv_export.zip files in {folder}")
    return pd.concat(frames, ignore_index=True)


def fit_empirical_rating_curve(q_cfs: pd.Series, stage_ft: pd.Series, n_bins: int = 250) -> dict:
    """Monotonic empirical log(Q) -> stage (ft) rating curve using binned medians."""
    j = pd.concat([q_cfs.rename("q"), stage_ft.rename("h")], axis=1).dropna()
    logq = np.log(j["q"].clip(lower=1.0).to_numpy(float))
    h = j["h"].to_numpy(float)
    bins = np.linspace(logq.min(), logq.max(), min(n_bins, max(10, len(j) // 5)))
    bx, by = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (logq >= a) & (logq < b)
        if m.sum() >= 3:
            bx.append(float(np.median(logq[m]))); by.append(float(np.median(h[m])))
    by = np.maximum.accumulate(np.asarray(by, float)).tolist()
    return {"logq": bx, "stage_ft": by}


def apply_rating_curve(rc: dict, q_cfs) -> np.ndarray:
    bx = np.asarray(rc["logq"], float); by = np.asarray(rc["stage_ft"], float)
    lq = np.log(np.clip(np.asarray(q_cfs, float), 1.0, None))
    out = np.interp(lq, bx, by)
    hi = lq > bx[-1]
    if hi.any() and len(bx) >= 5:
        slope = (by[-1] - by[-5]) / max(bx[-1] - bx[-5], 1e-6)
        out[hi] = by[-1] + slope * (lq[hi] - bx[-1])
    return out


def check_observed_consistency(nws: pd.DataFrame, usgs_stage: pd.Series) -> dict:
    """CNRFC 'observed' stage (rows at/before issue) vs USGS 11467000 at the same hour."""
    o = nws[~nws["is_forecast"]].drop_duplicates("valid_time_utc").set_index("valid_time_utc")["stage_ft"]
    j = pd.concat([o.rename("cnrfc"), usgs_stage.rename("usgs")], axis=1, join="inner").dropna()
    if len(j) < 20:
        return {"status": "insufficient_overlap", "n": int(len(j))}
    d = j["cnrfc"] - j["usgs"]
    hi = j[j["usgs"] >= 20]
    return {"status": "ok", "n": int(len(j)), "mean_offset_ft": float(d.mean()), "std_offset_ft": float(d.std()), "max_abs_offset_ft": float(d.abs().max()),
            "mean_offset_ge20ft": float((hi["cnrfc"] - hi["usgs"]).mean()) if len(hi) >= 10 else None,
            "verdict": "consistent (|mean offset| < 0.3 ft)" if abs(d.mean()) < 0.3 else "OFFSET: flood-category thresholds may not transfer to the USGS stage"}


def check_observed_flow_consistency(nws_q: pd.DataFrame, usgs_q: pd.Series, usgs_h: pd.Series | None = None) -> dict:
    """CNRFC 'observed' discharge (QINE*1000 cfs, rows at/before issue) vs USGS 11467000 discharge."""
    o = nws_q[~nws_q["is_forecast"]].drop_duplicates("valid_time_utc").set_index("valid_time_utc")["q_cfs"]
    cols = [o.rename("cnrfc_q"), usgs_q.rename("usgs_q")]
    if usgs_h is not None:
        cols.append(usgs_h.rename("usgs_h"))
    j = pd.concat(cols, axis=1, join="inner").dropna()
    if len(j) < 20:
        return {"status": "insufficient_overlap", "n": int(len(j))}
    d = j["cnrfc_q"] - j["usgs_q"]
    rel = d / j["usgs_q"].clip(lower=1.0)
    out = {"status": "ok", "n": int(len(j)), "corr": float(j["cnrfc_q"].corr(j["usgs_q"])),
           "mean_diff_cfs": float(d.mean()), "rmse_cfs": float(M.rmse(d)),
           "median_rel_diff_pct": float(rel.median() * 100.0)}
    if "usgs_h" in j:
        hi = j[j["usgs_h"] >= 29.0]
        if len(hi):
            dh = hi["cnrfc_q"] - hi["usgs_q"]
            out["flood_ge29ft"] = {"n": int(len(hi)), "mean_diff_cfs": float(dh.mean()),
                                   "rmse_cfs": float(M.rmse(dh)), "median_rel_diff_pct": float((dh / hi["usgs_q"]).median() * 100.0)}
    out["verdict"] = "consistent (r > 0.99 and |median rel diff| < 5%)" if out["corr"] > 0.99 and abs(out["median_rel_diff_pct"]) < 5.0 else "MISMATCH: verify CNRFC forecast point ID vs USGS gauge"
    return out


def build_pairs(nws: pd.DataFrame, ours: dict[int, pd.DataFrame], usgs_stage: pd.Series) -> pd.DataFrame:
    """One row per (cycle, horizon) where NWS forecast, our forecast, persistence and the observation all exist."""
    rows = []
    cycles = sorted(nws["issue_time_utc"].unique())
    fc = nws[nws["is_forecast"]].set_index(["issue_time_utc", "valid_time_utc"])["stage_ft"]
    for c in cycles:
        c = pd.Timestamp(c)
        for h in HORIZONS:
            v = c + pd.Timedelta(hours=h)
            if (c, v) not in fc.index or h not in ours or c not in ours[h].index or v not in usgs_stage.index:
                continue
            o = ours[h].loc[c]
            if not np.isfinite(usgs_stage[v]):
                continue
            rows.append({"issue_time_utc": c, "valid_time_utc": v, "h": h, "obs": float(usgs_stage[v]), "nws": float(fc[(c, v)]), "ours": float(o["pred_hybrid"]),
                         "persistence": float(o["pred_persistence"]), "ours_lo": float(o.get("hy_lo_aci", np.nan)), "ours_hi": float(o.get("hy_hi_aci", np.nan))})
    return pd.DataFrame(rows)


def compare(pairs: pd.DataFrame) -> dict:
    out = {"n_pairs": int(len(pairs)), "n_cycles": int(pairs["issue_time_utc"].nunique()) if len(pairs) else 0, "by_horizon": {}}
    for h, g in pairs.groupby("h"):
        r = {"n": int(len(g)), "cycles": int(g["issue_time_utc"].nunique())}
        for reg, m in (("all", np.ones(len(g), bool)), ("obs_ge15", (g["obs"] >= 15).to_numpy()), ("obs_ge29", (g["obs"] >= 29).to_numpy())):
            if m.sum() == 0:
                continue
            e = {k: (g["obs"] - g[k]).to_numpy()[m] for k in ("nws", "ours", "persistence")}
            r[reg] = {"n": int(m.sum()), **{f"rmse_{k}": M.rmse(v) for k, v in e.items()}, **{f"bias_{k}": float(v.mean()) for k, v in e.items()}}
            if m.sum() >= 20:
                dm, p = M.diebold_mariano(e["ours"], e["nws"], max(h // 6, 1))     # cycles are 6 h apart -> far less overlap than hourly data
                r[reg]["dm_ours_vs_nws"] = {"dm_stat": dm, "p_value": p, "note": "negative = ours better; lag set by horizon/6h cycle spacing"}
        if g["ours_lo"].notna().all():
            r["ours_interval_coverage"] = float(((g["obs"] >= g["ours_lo"]) & (g["obs"] <= g["ours_hi"])).mean())
        out["by_horizon"][f"h_{h}h"] = r
    return out


def run_comparison(folder: Path | str | None = None, point: str = USGS_11467000_CNRFC_POINT, param: str = "QINE",
                   out_path: Path | str | None = None) -> dict:
    """End-to-end head-to-head comparison against archived CNRFC deterministic forecasts."""
    from src.data.loader import build_hourly_dataset

    src_dir = Path(folder) if folder else (BASE_DIR / "data" / "raw" / "cnrfc_deterministic")
    nws = load_archive(src_dir, point=point, param=param)
    df = build_hourly_dataset()
    usgs_q, usgs_h = df["gue_q"], df["gue_h_raw"]

    ours = {}
    for h in HORIZONS:
        d = pd.read_csv(BASE_DIR / "reports" / "predictions" / f"test_predictions_h{h}.csv")
        tcol = [c for c in d.columns if "issue" in c.lower() or "time" in c.lower()][0]
        d[tcol] = pd.to_datetime(d[tcol])
        ours[h] = d.set_index(tcol)

    rep = {
        "cnrfc_point": point,
        "usgs_gauge": "11467000",
        "parameter": param,
        "n_cycles": int(nws["issue_time_utc"].nunique()),
        "cycle_range_utc": [str(nws["issue_time_utc"].min()), str(nws["issue_time_utc"].max())],
        "cycle_hour_counts": {int(k): int(v) for k, v in nws.drop_duplicates("issue_time_utc")["issue_time_utc"].dt.hour.value_counts().sort_index().items()},
        "official_rioc1_thresholds_ft": {"action": 31.0, "minor_flood": 34.0, "moderate_flood": None, "major_flood": None},
    }

    if param.upper() == "QINE":
        rep["observed_flow_consistency"] = check_observed_flow_consistency(nws, usgs_q, usgs_h)
        rep["stage_comparisons"] = {}
        for key, sub in (("test_period_rating_curve", df.loc["2024-10-01":]), ("train_period_rating_curve", df.loc[:"2023-09-30"])):
            rc = fit_empirical_rating_curve(sub["gue_q"], sub["gue_h_raw"])
            nh = nws.copy()
            nh["stage_ft"] = apply_rating_curve(rc, nh["q_cfs"])
            obs_chk = check_observed_consistency(nh, usgs_h)
            pairs = build_pairs(nh, ours, usgs_h)
            rep["stage_comparisons"][key] = {"observed_stage_consistency": obs_chk, "comparison": compare(pairs)}
        rep["note"] = ("CNRFC RussianNapa CSV exports provide RIOC1 as discharge (QINE, kcfs) rather than stage (SSTG). "
                       "test_period_rating_curve removes the ~0.9 ft channel rating shift between 2018-2023 and 2024-2026 "
                       "and gives the fairest stage comparison (~0.23 ft overall / ~0.53 ft flood-hour conversion noise).")
    else:
        rep["observed_stage_consistency"] = check_observed_consistency(nws, usgs_h)
        rep["comparison"] = compare(build_pairs(nws, ours, usgs_h))

    dest = Path(out_path) if out_path else (BASE_DIR / "reports" / "nws_comparison_report.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rep, indent=2, default=str), encoding='utf-8')
    return rep
