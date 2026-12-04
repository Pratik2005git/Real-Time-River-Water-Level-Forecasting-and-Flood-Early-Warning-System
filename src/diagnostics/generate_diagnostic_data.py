#!/usr/bin/env python3
"""Sensor-health, residual and system diagnostics, all computed from the raw data and saved predictions."""
from __future__ import annotations

import platform

import numpy as np
import pandas as pd
from scipy import stats

from src.data.loader import BASE_DIR, RAW_DIR, STATIONS, load_gauges_15min, sha256_file
from src.models import metrics as M
from src.models.train_and_evaluate import save_json

OUT = BASE_DIR / "reports" / "diagnostics"
SPIKE_FT_15MIN = 2.0          # |stage change| in one 15-min step treated as a suspect spike
FLATLINE_STEPS = 192          # 48 h of identical stage values


def load_station_metadata() -> pd.DataFrame:
    m = pd.read_csv(RAW_DIR / "usgs_russian_river_station_metadata.rdb", sep="\t", comment="#", dtype=str).iloc[1:]
    m["drain_area_sqmi"] = pd.to_numeric(m["drain_area_va"], errors="coerce")
    m["lat"] = pd.to_numeric(m["dec_lat_va"], errors="coerce"); m["lon"] = pd.to_numeric(m["dec_long_va"], errors="coerce")
    return m.set_index("site_no")


def sensor_health(gauges=None) -> pd.DataFrame:
    gauges = gauges or load_gauges_15min()
    meta = load_station_metadata()
    grid = pd.date_range("2018-01-01 08:00", "2026-11-08 07:45", freq="15min")
    rows = []
    for k, g in gauges.items():
        s = g["stage_ft"].reindex(grid)
        d = s.diff().abs()
        same = (s.diff() == 0).astype(int)
        run = same.groupby((same == 0).cumsum()).cumsum()
        miss = s.isna().mean() * 100
        last_valid = s.dropna().index.max()
        status = "QUARANTINED" if (last_valid < pd.Timestamp("2024-01-01")) else ("DEGRADED" if miss > 2 else "HEALTHY")
        rows.append({"station_key": k, "usgs_id": STATIONS[k][1], "name": STATIONS[k][2], "drain_area_sqmi": float(meta.loc[STATIONS[k][1], "drain_area_sqmi"]),
                     "stage_missing_pct": round(miss, 3), "last_valid_stage_utc": str(last_valid), "approved_pct": round((g["stage_cd"] == "A").mean() * 100, 2),
                     "max_stage_ft": float(s.max()), "max_discharge_cfs": float(g["discharge_cfs"].max()), "negative_discharge_rows": int((g["discharge_cfs"] < 0).sum()),
                     "suspect_spikes_gt_2ft_per_15min": int((d > SPIKE_FT_15MIN).sum()), "flatline_runs_ge_48h": int(((run == FLATLINE_STEPS) & (same == 1)).sum()), "status": status})
    return pd.DataFrame(rows)


def residual_diagnostics(h: int) -> pd.DataFrame:
    P = pd.read_csv(BASE_DIR / "reports" / "predictions" / f"test_predictions_h{h}.csv", index_col=0, parse_dates=True)
    P = P.dropna(subset=["obs_target_ft", "pred_hybrid", "pred_persistence"])
    rows = []
    for reg, m in M.regime_masks(P["obs_target_ft"].to_numpy()).items():
        if m.sum() < 10:
            continue
        e = (P["obs_target_ft"] - P["pred_hybrid"]).to_numpy()[m]
        ep = (P["obs_target_ft"] - P["pred_persistence"]).to_numpy()[m]
        rows.append({"horizon_h": h, "regime": reg, "n": int(m.sum()), "bias_ft": e.mean(), "mae_ft": M.mae(e), "rmse_ft": M.rmse(e), "p95_abs_error_ft": np.percentile(np.abs(e), 95),
                     "max_abs_error_ft": np.abs(e).max(), "skew": stats.skew(e), "excess_kurtosis": stats.kurtosis(e),
                     "lag1_autocorr": float(pd.Series(e).autocorr(1)), "pss_vs_persistence": M.pss(e, ep)})
    return pd.DataFrame(rows)


def run(gauges=None) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    sh = sensor_health(gauges)
    sh.to_csv(OUT / "sensor_telemetry_health_diagnostics.csv", index=False)
    rd = pd.concat([residual_diagnostics(h) for h in (1, 3, 6, 12, 24)])
    rd.to_csv(OUT / "residual_error_diagnostics_by_regime.csv", index=False, float_format="%.4f")
    import sklearn, scipy
    sysd = {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
            "raw_file_sha256": {p.name: sha256_file(p) for p in sorted(RAW_DIR.iterdir()) if p.is_file()}}
    save_json(sysd, OUT / "system_and_model_diagnostics.json")
    return {"sensor_health": sh, "residuals": rd}


if __name__ == "__main__":
    r = run(); print(r["sensor_health"].to_string(index=False))
