#!/usr/bin/env python3
"""
Zero-leakage ablation for gridded ERA5 coastal precipitation & soil moisture
(Cazadero Coastal Range, Guerneville, Healdsburg, Hopland) vs. locked v8 production.

1. Loads data/processed/era5_russian_river_hourly.csv and builds strictly causal trailing
   features (coastal Cazadero 6h/12h/24h/72h rain, basin mean 6h/24h/72h rain,
   coastal-minus-valley rain gradient, and surface/root-zone soil moisture + 24h change).
2. Verifies zero look-ahead leakage via future-perturbation check (max diff == 0.0).
3. Benchmarks locked v8 production (+6h HeteroStack, +12h FixedTreeStack, +24h QPF HistGBDT)
   against v8 + Gridded Coastal Rain & Soil Moisture on exact purged splits.
4. Saves reports/gridded_precip_soil_experiment.json without overwriting production models/.

Usage:
    python tools/download_gridded_precip_soil.py
    python -m src.models.gridded_precip_soil_experiment
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import qpf as QPF
from src.data.features import FEATURE_SETS, add_physics_features, build_base_features, make_target
from src.data.loader import BASE_DIR, build_hourly_dataset
from src.hydrology.routing import PhysicalRoutingModel
from src.models import conformal as cf
from src.models import metrics as M
from src.models import train_and_evaluate as T
from src.models.config import load_active
from src.models.stacking import FixedTreeStackRegressor

HORIZONS = (6, 12, 24)
ERA5_CSV = BASE_DIR / "data" / "processed" / "era5_russian_river_hourly.csv"


def build_gridded_features(era5: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Strictly causal trailing gridded coastal rainfall & soil-moisture features."""
    e = era5.reindex(index)
    X = pd.DataFrame(index=index)
    # Shift by 1h so only completed hourly ERA5 accumulations <= t are ever used
    r_caz = e["era5_rain_caz_mm"].shift(1).fillna(0.0)
    r_bas = e["era5_rain_basin_mm"].shift(1).fillna(0.0)
    r_hop = e["era5_rain_hop_mm"].shift(1).fillna(0.0)
    for w in (6, 12, 24, 72):
        X[f"era5_caz_sum_{w}h"] = r_caz.rolling(w, min_periods=w).sum()
        X[f"era5_bas_sum_{w}h"] = r_bas.rolling(w, min_periods=w).sum()
    X["era5_coastal_grad_24h"] = X["era5_caz_sum_24h"] - r_hop.rolling(24, min_periods=24).sum()
    sm07 = e["era5_sm07_basin"].shift(1).ffill(limit=6)
    sm28 = e["era5_sm28_basin"].shift(1).ffill(limit=6)
    X["era5_sm07_basin"] = sm07
    X["era5_sm28_basin"] = sm28
    X["era5_sm07_caz"] = e["era5_sm07_caz"].shift(1).ffill(limit=6)
    X["era5_sm07_d24h"] = sm07 - sm07.shift(24)
    return X


def run(csv_path: Path | str | None = None, out_path: Path | str | None = None) -> dict:
    t0 = time.time()
    p_csv = Path(csv_path) if csv_path else ERA5_CSV
    if not p_csv.exists():
        raise FileNotFoundError(f"missing {p_csv}; run `python tools/download_gridded_precip_soil.py` first")
    era5 = pd.read_csv(p_csv, index_col="time_utc", parse_dates=True)
    df = build_hourly_dataset()
    idx = df.index
    gf = build_gridded_features(era5, idx)
    cov = float(gf["era5_sm07_basin"].notna().mean() * 100.0)
    print(f"Loaded gridded ERA5 precip & soil moisture ({len(gf.columns)} features, valid={cov:.1f}%, {time.time()-t0:.1f}s)")

    # Zero-leakage causality check
    probe_t = pd.Timestamp("2025-02-05 00:00:00")
    era5_pert = era5.copy()
    era5_pert.loc[era5_pert.index > probe_t, :] = 9999.0
    gf_pert = build_gridded_features(era5_pert, idx)
    sl = (idx >= probe_t - pd.Timedelta(hours=24)) & (idx <= probe_t)
    max_leak = float(np.nanmax(np.abs(gf.loc[sl].fillna(-1).to_numpy() - gf_pert.loc[sl].fillna(-1).to_numpy())))
    assert max_leak == 0.0, f"ERA5 causality check failed: max diff = {max_leak}"
    print("Gridded ERA5 causality check PASSED (future-perturbation max diff = 0.0)")

    cfg = load_active()
    Xb = build_base_features(df)
    qf = QPF.load_or_build_qpf_features(idx, BASE_DIR)
    phys = PhysicalRoutingModel.load(BASE_DIR / "models" / "physical_model.json")
    base_cols = FEATURE_SETS["M5_Full_Physics_Informed"]

    rep = {"valid_coverage_pct": round(cov, 2), "causality_max_abs_diff": max_leak, "horizons": {}}
    print("\n=== GRIDDED COASTAL RAIN & SOIL MOISTURE ABLATION VS. v8 (2024-10-01 .. 2026-11-07) ===")

    for h in HORIZONS:
        Xp = add_physics_features(Xb, df, phys, h)
        use_qpf = (qf is not None) and (h in QPF.QPF_PROMOTED_HORIZONS)
        X_v8 = pd.concat([Xp[base_cols], qf], axis=1) if use_qpf else Xp[base_cols]
        X_ext = pd.concat([X_v8, gf], axis=1)
        y = make_target(df, h)
        mk = T._split_masks(idx, y, h)
        cur = df["gue_h"].to_numpy()
        obs = df["gue_h_raw"].shift(-h).to_numpy()
        tstage = (df["gue_h"] + y).to_numpy()
        tr, va = mk["train"], mk["val"]
        te = mk["test"] & np.isfinite(obs) & np.isfinite(cur)
        y_te = obs[te]

        def _fit_v8_arch(Xmat):
            if h in T.STACK_HORIZONS:
                return T._fit_production(Xmat, y, tr, cfg, tstage)
            if h in T.TREE_STACK_HORIZONS:
                return FixedTreeStackRegressor(cfg=cfg, random_state=0).fit(
                    Xmat[tr], y[tr], sample_weight=cfg.sample_weight(tstage[tr])
                )
            return T._fit(Xmat, y, tr, cfg, tstage)

        m_v8 = _fit_v8_arch(X_v8)
        m_ext = _fit_v8_arch(X_ext)
        p_v8 = cur[te] + m_v8.predict(X_v8[te])
        p_ext = cur[te] + m_ext.predict(X_ext[te])

        hr = {}
        for reg, m in (("all", np.ones(len(y_te), bool)), ("obs_ge15", y_te >= 15.0), ("obs_ge29", y_te >= 29.0)):
            eb, ec = y_te[m] - p_v8[m], y_te[m] - p_ext[m]
            rb, rc = M.rmse(eb), M.rmse(ec)
            dm, pv = M.diebold_mariano(ec, eb, h) if m.sum() >= 20 else (float("nan"), float("nan"))
            hr[reg] = {
                "n": int(m.sum()), "rmse_v8": round(rb, 4), "rmse_with_era5": round(rc, 4),
                "change_pct": round((rc - rb) / rb * 100.0, 2),
                "dm_p_value": None if not np.isfinite(pv) else round(float(pv), 4),
            }
        if h == 24:
            pv_ext = cur[va] + m_ext.predict(X_ext[va])
            ok_v = np.isfinite(obs[va]) & np.isfinite(pv_ext)
            mond = cf.MondrianConformal().fit(obs[va][ok_v], pv_ext[ok_v])
            lo_a, hi_a, _ = cf.aci_intervals(mond, y_te, p_ext, h, 0.10)
            hr["sym_aci_cov"] = {
                "all": round(cf.coverage(y_te, lo_a, hi_a), 4),
                "ge29": round(cf.coverage(y_te[y_te >= 29.0], lo_a[y_te >= 29.0], hi_a[y_te >= 29.0]), 4),
            }
        rep["horizons"][f"h_{h}h"] = hr
        ra, r15, r29 = hr["all"], hr["obs_ge15"], hr["obs_ge29"]
        extra = f" | SymACI >=29={hr['sym_aci_cov']['ge29']:.3f}" if "sym_aci_cov" in hr else ""
        print(f"  +{h:2d}h {'[QPF]' if use_qpf else '     '} | all: {ra['rmse_v8']:.3f}->{ra['rmse_with_era5']:.3f} ({ra['change_pct']:+.1f}%) | "
              f">=15ft: {r15['rmse_v8']:.3f}->{r15['rmse_with_era5']:.3f} ({r15['change_pct']:+.1f}%, p={r15['dm_p_value']}) | "
              f">=29ft: {r29['rmse_v8']:.3f}->{r29['rmse_with_era5']:.3f} ({r29['change_pct']:+.1f}%, p={r29['dm_p_value']}){extra}")

    dest = Path(out_path) if out_path else (BASE_DIR / "reports" / "gridded_precip_soil_experiment.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nwrote {dest} ({time.time() - t0:.1f}s)")
    return rep


if __name__ == "__main__":
    run()
