#!/usr/bin/env python3
"""Dataset analysis computed from the raw files: distributions, wave travel-time, seasonality, long-record context."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.data.loader import BASE_DIR, RAW_DIR, STATIONS, build_hourly_dataset, load_gauges_15min
from src.diagnostics.generate_diagnostic_data import load_station_metadata
from src.models import metrics as M
from src.models.train_and_evaluate import save_json

OUT = BASE_DIR / "reports" / "analysis"
# River distances are NOT in the data package; these are the values assumed by the project (river-km, approximate).
ASSUMED_RIVER_KM = {("hea", "gue"): 32.5, ("hop", "gue"): 88.0, ("hop", "hea"): 55.5}
LAG_GRID = list(range(0, 31))


def station_distributions(gauges) -> pd.DataFrame:
    rows = []
    for k, g in gauges.items():
        q = g["discharge_cfs"].dropna(); h = g["stage_ft"].dropna()
        rows.append({"station": k, "name": STATIONS[k][2], "stage_mean": h.mean(), "stage_median": h.median(), "stage_p95": h.quantile(.95), "stage_p99": h.quantile(.99),
                     "stage_max": h.max(), "Q_median_cfs": q.median(), "Q_p95_cfs": q.quantile(.95), "Q_p99_cfs": q.quantile(.99), "Q_max_cfs": q.max(),
                     "Q_skew": stats.skew(q), "Q_log_skew": stats.skew(np.log1p(q.clip(lower=0)))})
    return pd.DataFrame(rows)


def lag_analysis(df: pd.DataFrame, q_thresh_cfs: float = 2000.0) -> dict:
    out = {}
    names = {"hea": "Healdsburg (11464000)", "hop": "Hopland (11462500)", "gue": "Guerneville (11467000)"}
    for (a, b), km in ASSUMED_RIVER_KM.items():
        qa, qb = df[f"{a}_q_raw"], df[f"{b}_q_raw"]
        hi = qb > q_thresh_cfs
        prof = {l: qa.shift(l)[hi].corr(qb[hi]) for l in LAG_GRID}
        best = max(prof, key=lambda l: prof[l] if np.isfinite(prof[l]) else -1)
        out[f"{a}_to_{b}"] = {"pair": f"{names[a]} -> {names[b]}", "river_distance_km_assumed": km, "optimal_lag_hours": int(best),
                              "max_cross_correlation_r": float(prof[best]), "wave_celerity_m_s": float(km * 1000 / (best * 3600)) if best else None,
                              "lag_profile_0_to_24h": {str(l): float(prof[l]) for l in (0, 4, 8, 10, 12, 16, 20, 24)},
                              "selection": f"hours where {names[b].split(' ')[0]} Q > {q_thresh_cfs:.0f} cfs; lag 0..30 h", "n_hours": int(hi.sum())}
    return out


def run(gauges=None, df=None) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    gauges = gauges or load_gauges_15min(); df = build_hourly_dataset(gauges=gauges) if df is None else df
    dist = station_distributions(gauges); dist.to_csv(OUT / "station_statistical_distributions.csv", index=False, float_format="%.3f")
    lags = lag_analysis(df)
    g = df["gue_h_raw"].dropna()
    fl = g[g >= 29]
    monthly = fl.groupby(fl.index.month).size().reindex(range(1, 13), fill_value=0)
    eps = M.episodes(g, 29.0)
    # Laguna negative discharge vs Guerneville stage (backwater?)
    lag15 = gauges["lag"]; neg = lag15[lag15["discharge_cfs"] < 0].index
    gue15 = gauges["gue"]["stage_ft"]
    gstage_at_neg = gue15.reindex(neg, method="nearest", tolerance=pd.Timedelta("20min"))
    # long daily record (1980-2026)
    dv = pd.read_csv(RAW_DIR / "usgs_russian_river_all_stations_daily_1980_2026.rdb", sep="\t", comment="#", dtype=str)
    dv = dv[dv["site_no"].str.fullmatch(r"\d+", na=False)]          # file repeats header rows per station block
    qcol = [c for c in dv.columns if c.endswith("_00003")][0]
    dv["q"] = pd.to_numeric(dv[qcol], errors="coerce"); dv["date"] = pd.to_datetime(dv["datetime"])
    gd = dv[dv["site_no"] == "11467000"].set_index("date")["q"].dropna()
    ann = gd.groupby(gd.index.year).max()
    res = {"lag_analysis": lags, "flood_hours_ge_29ft_by_month": {int(k): int(v) for k, v in monthly.items()},
           "n_episodes_ge_29ft_full_record": len(eps), "episodes_ge_29ft": [{"crest_time": str(e["crest_time"]), "crest_ft": e["crest_value"], "hours": e["hours_above"]} for e in eps],
           "laguna_negative_discharge": {"rows": int(len(neg)), "median_guerneville_stage_ft_at_those_times": float(gstage_at_neg.median()) if len(neg) else None,
                                         "share_with_guerneville_stage_ge_20ft": float((gstage_at_neg >= 20).mean()) if len(neg) else None},
           "daily_record": {"first": str(gd.index.min().date()), "last": str(gd.index.max().date()), "n_days": int(len(gd)),
                            "annual_max_daily_cfs_top5": {int(y): float(v) for y, v in ann.sort_values(ascending=False).head(5).items()}}}
    save_json(res, OUT / "dataset_analysis.json")
    top = dist.set_index("station")
    md = ["# Dataset analysis (computed from data/raw)", "",
          f"Hourly records: {len(df):,} (2018-01-01 .. {df.index[-1]:%Y-%m-%d} UTC). Daily record: {res['daily_record']['n_days']:,} days at Guerneville ({res['daily_record']['first']} .. {res['daily_record']['last']}).", "",
          "## Wave travel time (cross-correlation of discharge on high-flow hours)", ""]
    for k, v in lags.items():
        c = f"{v['wave_celerity_m_s']:.2f} m/s" if v["wave_celerity_m_s"] else "n/a"
        md.append(f"- {v['pair']}: best lag {v['optimal_lag_hours']} h, r = {v['max_cross_correlation_r']:.4f}, implied celerity {c} "
                  f"(assuming {v['river_distance_km_assumed']} km of river; distances are project assumptions, not in the data package).")
    md += ["", "## Flood episodes (observed Guerneville stage >= 29 ft, hourly, 2018-2026)", "",
           f"{len(eps)} episodes, {int(monthly.sum())} hours in total. Hours by month: " + ", ".join(f"{m}: {n}" for m, n in monthly.items() if n) + ".", ""]
    md += [f"- {e['crest_time']:%Y-%m-%d}: crest {e['crest_value']:.2f} ft, {e['hours_above']} h above 29 ft" for e in eps]
    md += ["", "## Laguna de Santa Rosa negative discharge", "",
           f"{res['laguna_negative_discharge']['rows']} negative readings. Guerneville stage at those times: median {res['laguna_negative_discharge']['median_guerneville_stage_ft_at_those_times']:.1f} ft; "
           f"{(res['laguna_negative_discharge']['share_with_guerneville_stage_ge_20ft'] or 0)*100:.0f}% when Guerneville stage >= 20 ft. Laguna is therefore not used as a model input (flow can reverse; hydraulic backwater is a plausible cause, not tested here).",
           "", "## Station distributions", "", top[["stage_p99", "stage_max", "Q_p99_cfs", "Q_max_cfs"]].round(1).to_markdown() if hasattr(top, "to_markdown") else top.to_string(), ""]
    (BASE_DIR / "docs").mkdir(exist_ok=True)
    (BASE_DIR / "docs" / "DATASET_ANALYSIS_AND_INTERPRETATION.md").write_text("\n".join(md), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    for k, v in r["lag_analysis"].items(): print(k, v["optimal_lag_hours"], round(v["max_cross_correlation_r"], 4), v["wave_celerity_m_s"])
    print(r["n_episodes_ge_29ft_full_record"], r["laguna_negative_discharge"], r["daily_record"]["annual_max_daily_cfs_top5"])
