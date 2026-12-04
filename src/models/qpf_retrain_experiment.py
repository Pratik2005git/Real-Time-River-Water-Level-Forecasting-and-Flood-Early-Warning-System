#!/usr/bin/env python3
"""
Real-QPF retraining & ablation experiment (2018-2026 CNRFC RNOHD0RSA archives).

1. Parses all RNOHD0RSA.YYYYMMDD.HHMMz files from data/raw/cnrfc_qpf into data/processed/cnrfc_qpf_russian_river.csv.
2. Builds strictly causal hourly QPF features (issue_time_utc <= t) and verifies zero look-ahead leakage.
3. Trains M5_Full_Physics_Informed (baseline) vs. M6_Hybrid_Plus_Real_QPF on the exact same purged splits
   (train <= 2023-09-30, cal 2023-10-01..2024-09-30, test >= 2024-10-01) and active ModelConfig.
4. Evaluates out-of-sample RMSE (all / >=15 ft / >=29 ft) + Diebold-Mariano (HAC) p-values and saves
   reports/real_qpf_retrain_experiment.json without overwriting production models/.

Usage:
    python -m src.models.qpf_retrain_experiment
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import qpf
from src.data.features import FEATURE_SETS, add_physics_features, build_base_features, make_target
from src.data.loader import BASE_DIR, build_hourly_dataset
from src.hydrology.routing import PhysicalRoutingModel
from src.models import metrics as M
from src.models import train_and_evaluate as T
from src.models.config import load_active

HORIZONS = (6, 12, 24)


def run(qpf_dir: Path | str | None = None, out_path: Path | str | None = None) -> dict:
    t0 = time.time()
    src_dir = Path(qpf_dir) if qpf_dir else (BASE_DIR / "data" / "raw" / "cnrfc_qpf")
    print(f"Parsing all RNOHD0RSA files in {src_dir} ...")
    tbl = qpf.load_cnrfc_qpf_archive(src_dir, product_prefix="RNOHD0RSA")
    csv_out = BASE_DIR / "data" / "processed" / "cnrfc_qpf_russian_river.csv"
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    tbl.to_csv(csv_out, index=False)
    print(f"Parsed {len(tbl):,} tidy 6h rows across {tbl['issue_time_utc'].nunique():,} issuances "
          f"({tbl['issue_time_utc'].min()} .. {tbl['issue_time_utc'].max()})")

    df = build_hourly_dataset()
    idx = df.index
    qf = qpf.qpf_features(tbl, idx, horizons=HORIZONS)
    tr_cov = float(qf.loc[:T.TRAIN_END, "qpf_24h"].notna().mean() * 100.0)
    te_cov = float(qf.loc[T.TEST_START:, "qpf_24h"].notna().mean() * 100.0)
    print(f"QPF 24h valid coverage: train={tr_cov:.1f}%, test={te_cov:.1f}% ({time.time() - t0:.1f}s)")

    # Quick causality sanity check: perturbing all issuances after 2025-02-01 must not change features <= 2025-02-01
    probe_t = pd.Timestamp("2025-02-01 00:00:00")
    tbl_pert = tbl.copy()
    tbl_pert.loc[pd.to_datetime(tbl_pert["issue_time_utc"]) > probe_t, "qpf_mm"] = 9999.0
    qf_pert = qpf.qpf_features(tbl_pert, idx[(idx >= probe_t - pd.Timedelta(hours=12)) & (idx <= probe_t)], horizons=HORIZONS)
    max_leak = float(np.nanmax(np.abs(qf.loc[qf_pert.index].fillna(-1).to_numpy() - qf_pert.fillna(-1).to_numpy())))
    assert max_leak == 0.0, f"QPF causality check failed: max diff = {max_leak}"
    print("QPF causality check PASSED (future-perturbation max diff = 0.0)")

    cfg = load_active()
    Xb = build_base_features(df)
    phys = PhysicalRoutingModel.load(BASE_DIR / "models" / "physical_model.json")
    base_cols = FEATURE_SETS["M5_Full_Physics_Informed"]
    qpf_cols = list(qf.columns)

    rep = {
        "n_qpf_issuances": int(tbl["issue_time_utc"].nunique()),
        "qpf_range_utc": [str(tbl["issue_time_utc"].min()), str(tbl["issue_time_utc"].max())],
        "qpf_24h_coverage_pct": {"train": round(tr_cov, 2), "test": round(te_cov, 2)},
        "causality_max_abs_diff": max_leak,
        "model_config": cfg.short(),
        "horizons": {},
    }

    print("\n=== REAL CNRFC QPF OUT-OF-SAMPLE ABLATION (2024-10-01 .. 2026-11-07) ===")
    for h in HORIZONS:
        Xp = add_physics_features(Xb, df, phys, h)
        X_base = Xp[base_cols]
        X_qpf = pd.concat([X_base, qf], axis=1)
        y = make_target(df, h)
        mk = T._split_masks(idx, y, h)
        cur = df["gue_h"].to_numpy()
        obs = df["gue_h_raw"].shift(-h).to_numpy()
        tstage = (df["gue_h"] + y).to_numpy()

        m_base = T._fit(X_base, y, mk["train"], cfg, tstage)
        m_qpf = T._fit(X_qpf, y, mk["train"], cfg, tstage)

        te = mk["test"] & np.isfinite(obs) & np.isfinite(cur)
        p_base = cur[te] + m_base.predict(X_base[te])
        p_qpf = cur[te] + m_qpf.predict(X_qpf[te])
        y_te = obs[te]

        hr = {}
        for reg, m in (("all", np.ones(len(y_te), bool)), ("obs_ge15", y_te >= 15.0), ("obs_ge29", y_te >= 29.0)):
            if m.sum() == 0:
                continue
            eb = y_te[m] - p_base[m]
            eq = y_te[m] - p_qpf[m]
            rb, rq = M.rmse(eb), M.rmse(eq)
            pct = (rq - rb) / rb * 100.0 if rb > 0 else 0.0
            dm, pval = M.diebold_mariano(eq, eb, max(h, 1)) if m.sum() >= 20 else (float("nan"), float("nan"))
            hr[reg] = {
                "n": int(m.sum()),
                "rmse_hybrid_no_qpf": round(rb, 4),
                "rmse_hybrid_with_qpf": round(rq, 4),
                "change_pct": round(pct, 2),
                "dm_stat": None if not np.isfinite(dm) else round(float(dm), 3),
                "dm_p_value": None if not np.isfinite(pval) else round(float(pval), 4),
            }
        rep["horizons"][f"h_{h}h"] = hr
        r_all, r_15, r_29 = hr["all"], hr["obs_ge15"], hr["obs_ge29"]
        print(f"  +{h:2d}h | all: {r_all['rmse_hybrid_no_qpf']:.3f} -> {r_all['rmse_hybrid_with_qpf']:.3f} ({r_all['change_pct']:+.1f}%) | "
              f">=15ft: {r_15['rmse_hybrid_no_qpf']:.3f} -> {r_15['rmse_hybrid_with_qpf']:.3f} ({r_15['change_pct']:+.1f}%, p={r_15['dm_p_value']}) | "
              f">=29ft: {r_29['rmse_hybrid_no_qpf']:.3f} -> {r_29['rmse_hybrid_with_qpf']:.3f} ({r_29['change_pct']:+.1f}%, p={r_29['dm_p_value']})")

    dest = Path(out_path) if out_path else (BASE_DIR / "reports" / "real_qpf_retrain_experiment.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nwrote {dest} ({time.time() - t0:.1f}s)")
    return rep


if __name__ == "__main__":
    run()