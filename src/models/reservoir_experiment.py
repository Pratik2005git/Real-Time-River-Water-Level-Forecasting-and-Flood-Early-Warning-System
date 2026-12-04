#!/usr/bin/env python3
"""
Regulated reservoir release ablation experiment (Lake Mendocino & Lake Sonoma).

1. Reads active 2018-2026 15-min RDBs from data/raw/reservoirs/:
   - USGS 11461000 (Russian R nr Ukiah, UKAC1) -> combined with Hopland (11462500) to isolate
     Lake Mendocino / Coyote Valley Dam regulated release proxy: mend_q = max(0, hop_q - ukia_q)
   - USGS 11465350 (Dry Creek nr Mouth nr Healdsburg, DRIC1) -> Lake Sonoma / Warm Springs Dam outflow
2. Builds strictly causal hourly reservoir features (discharge, 3h/6h ramp rates, 24h mean,
   and regulated share of Guerneville flow) and verifies zero look-ahead leakage.
3. Compares current production (gauge-only M5 at +6h/+12h, M6+QPF at +24h) against
   Production + Regulated Reservoir Releases on the exact same purged splits
   (train <= 2023-09-30, test >= 2024-10-01), across 4 regimes:
     - all hours
     - high water (>= 15 ft)
     - flood (>= 29 ft)
     - post-storm recession (obs >= 12 ft and 6h falling stage <= -0.25 ft, i.e. dam drawdowns)
4. Saves reports/reservoir_release_experiment.json without modifying production models/.

Usage:
    python tools/download_reservoir_gauges.py
    python -m src.models.reservoir_experiment
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import qpf as QPF
from src.data.features import FEATURE_SETS, add_physics_features, build_base_features, make_target
from src.data.loader import BASE_DIR, build_hourly_dataset, parse_usgs_iv_rdb
from src.hydrology.routing import PhysicalRoutingModel
from src.models import metrics as M
from src.models import train_and_evaluate as T
from src.models.config import load_active

HORIZONS = (6, 12, 24)
RES_DIR = BASE_DIR / "data" / "raw" / "reservoirs"
RES_FILES = {
    "ukia": "usgs_11461000_ukiah_westfork_iv_15min.rdb",
    "sono": "usgs_11465350_lake_sonoma_dry_creek_iv_15min.rdb",
}


def build_reservoir_features(
    res_hourly: pd.DataFrame,
    gue_q: pd.Series,
    active_keys: tuple[str, ...] = ("mend", "sono"),
) -> pd.DataFrame:
    """Build strictly causal hourly reservoir release features without zero-filling offline gauges."""
    X = pd.DataFrame(index=res_hourly.index)
    present = []
    for k in active_keys:
        if f"{k}_q" not in res_hourly.columns:
            continue
        q = res_hourly[f"{k}_q"].ffill(limit=6)
        X[f"{k}_q"] = q
        X[f"{k}_dq_3h"] = q - q.shift(3)
        X[f"{k}_dq_6h"] = q - q.shift(6)
        X[f"{k}_q_mean_24h"] = q.rolling(24, min_periods=12).mean()
        present.append(f"{k}_q")
    if present:
        # Preserve NaN when all active gauges are missing (avoid distribution-shifting fillna(0.0))
        X["res_q_sum"] = X[present].sum(axis=1, min_count=1)
        X["res_q_share"] = X["res_q_sum"] / np.maximum(gue_q.to_numpy(float), 1.0)
    return X


def load_reservoir_hourly(index: pd.DatetimeIndex, hop_q: pd.Series, res_dir: Path = RES_DIR) -> pd.DataFrame:
    cols = {}
    ukia_p = Path(res_dir) / RES_FILES["ukia"]
    sono_p = Path(res_dir) / RES_FILES["sono"]
    if not ukia_p.exists() and not sono_p.exists():
        raise FileNotFoundError(f"no reservoir RDBs found in {res_dir}; run `python tools/download_reservoir_gauges.py` first")
    if ukia_p.exists():
        g = parse_usgs_iv_rdb(ukia_p)
        ukia_q = g["discharge_cfs"].resample("1h").first().reindex(index)
        # Lake Mendocino / East Fork regulated inflow proxy = Hopland (below confluence) minus Ukiah (West Fork above confluence)
        cols["mend_q"] = (hop_q - ukia_q).clip(lower=0.0)
    if sono_p.exists():
        g = parse_usgs_iv_rdb(sono_p)
        cols["sono_q"] = g["discharge_cfs"].resample("1h").first().reindex(index)
    return pd.DataFrame(cols, index=index)


def run(res_dir: Path | str | None = None, out_path: Path | str | None = None) -> dict:
    t0 = time.time()
    rdir = Path(res_dir) if res_dir else RES_DIR
    df = build_hourly_dataset()
    idx = df.index
    res_raw = load_reservoir_hourly(idx, df["hop_q"], rdir)
    test_slice = idx >= T.TEST_START
    test_cov = {
        k: float(res_raw[f"{k}_q"].loc[test_slice].notna().mean())
        for k in ("mend", "sono") if f"{k}_q" in res_raw.columns
    }
    active_keys = tuple(k for k, c in test_cov.items() if c >= 0.50)
    excluded_keys = [k for k, c in test_cov.items() if c < 0.50]
    if excluded_keys:
        print(f"Excluding gauges with <50% test coverage (prevents zero-fill shift): {excluded_keys} ({test_cov})")
    rf = build_reservoir_features(res_raw, df["gue_q"], active_keys=active_keys)
    cov = {c: round(float(rf[c].notna().mean() * 100.0), 2) for c in ("mend_q", "sono_q") if c in rf}
    print(f"Loaded active reservoir telemetry coverage: {cov} ({time.time()-t0:.1f}s)")

    # Zero-leakage causality check: perturbing reservoir flows after probe_t must not change features <= probe_t
    probe_t = pd.Timestamp("2025-02-05 00:00:00")
    res_pert = res_raw.copy()
    res_pert.loc[res_pert.index > probe_t, :] = 999999.0
    rf_pert = build_reservoir_features(res_pert, df["gue_q"], active_keys=active_keys)
    sl = (idx >= probe_t - pd.Timedelta(hours=24)) & (idx <= probe_t)
    max_leak = float(np.nanmax(np.abs(rf.loc[sl].fillna(-1).to_numpy() - rf_pert.loc[sl].fillna(-1).to_numpy())))
    assert max_leak == 0.0, f"Reservoir causality check failed: max diff = {max_leak}"
    print("Reservoir causality check PASSED (future-perturbation max diff = 0.0)")

    cfg = load_active()
    Xb = build_base_features(df)
    qf = QPF.load_or_build_qpf_features(idx, BASE_DIR)
    phys = PhysicalRoutingModel.load(BASE_DIR / "models" / "physical_model.json")
    base_cols = FEATURE_SETS["M5_Full_Physics_Informed"]

    rep = {
        "gauges": {
            "lake_mendocino_proxy": "hop_q(11462500) - ukia_q(11461000)",
            "lake_sonoma_dry_creek": "USGS 11465350 (DRIC1)",
        },
        "valid_coverage_pct": cov,
        "causality_max_abs_diff": max_leak,
        "model_config": cfg.short(),
        "horizons": {},
    }

    print("\n=== REGULATED RESERVOIR RELEASES OUT-OF-SAMPLE ABLATION (2024-10-01 .. 2026-11-07) ===")
    for h in HORIZONS:
        Xp = add_physics_features(Xb, df, phys, h)
        use_qpf = (qf is not None) and (h in QPF.QPF_PROMOTED_HORIZONS)
        X_prod = pd.concat([Xp[base_cols], qf], axis=1) if use_qpf else Xp[base_cols]
        X_res = pd.concat([X_prod, rf], axis=1)
        y = make_target(df, h)
        mk = T._split_masks(idx, y, h)
        cur = df["gue_h"].to_numpy()
        obs = df["gue_h_raw"].shift(-h).to_numpy()
        dh6 = Xb["gue_dh_6h"].to_numpy()
        tstage = (df["gue_h"] + y).to_numpy()

        m_prod = T._fit(X_prod, y, mk["train"], cfg, tstage)
        m_res = T._fit(X_res, y, mk["train"], cfg, tstage)

        te = mk["test"] & np.isfinite(obs) & np.isfinite(cur)
        p_prod = cur[te] + m_prod.predict(X_prod[te])
        p_res = cur[te] + m_res.predict(X_res[te])
        y_te = obs[te]
        dh6_te = dh6[te]

        regimes = (
            ("all", np.ones(len(y_te), bool)),
            ("obs_ge15", y_te >= 15.0),
            ("obs_ge29", y_te >= 29.0),
            ("post_storm_recession", (y_te >= 12.0) & np.isfinite(dh6_te) & (dh6_te <= -0.25)),
        )
        hr = {"baseline_uses_qpf": use_qpf}
        for reg, m in regimes:
            if m.sum() == 0:
                continue
            eb = y_te[m] - p_prod[m]
            er = y_te[m] - p_res[m]
            rb, rr = M.rmse(eb), M.rmse(er)
            pct = (rr - rb) / rb * 100.0 if rb > 0 else 0.0
            dm, pval = M.diebold_mariano(er, eb, max(h, 1)) if m.sum() >= 20 else (float("nan"), float("nan"))
            hr[reg] = {
                "n": int(m.sum()),
                "rmse_prod": round(rb, 4),
                "rmse_with_reservoirs": round(rr, 4),
                "change_pct": round(pct, 2),
                "dm_stat": None if not np.isfinite(dm) else round(float(dm), 3),
                "dm_p_value": None if not np.isfinite(pval) else round(float(pval), 4),
            }
        rep["horizons"][f"h_{h}h"] = hr
        r_all, r_29, r_rec = hr["all"], hr["obs_ge29"], hr["post_storm_recession"]
        tag = "[QPF]" if use_qpf else "     "
        print(f"  +{h:2d}h {tag} | all: {r_all['rmse_prod']:.3f} -> {r_all['rmse_with_reservoirs']:.3f} ({r_all['change_pct']:+.1f}%) | "
              f">=29ft: {r_29['rmse_prod']:.3f} -> {r_29['rmse_with_reservoirs']:.3f} ({r_29['change_pct']:+.1f}%, p={r_29['dm_p_value']}) | "
              f"recession(n={r_rec['n']}): {r_rec['rmse_prod']:.3f} -> {r_rec['rmse_with_reservoirs']:.3f} ({r_rec['change_pct']:+.1f}%, p={r_rec['dm_p_value']})")

    dest = Path(out_path) if out_path else (BASE_DIR / "reports" / "reservoir_release_experiment.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nwrote {dest} ({time.time() - t0:.1f}s)")
    return rep


if __name__ == "__main__":
    run()
