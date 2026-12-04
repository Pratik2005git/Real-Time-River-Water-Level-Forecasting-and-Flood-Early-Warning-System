#!/usr/bin/env python3
"""
Zero-leakage v8 candidate ablation:
  Lever 1: CQR calibration tightening (+1/+3/+6/+12h) — tests raw 0.10/0.90 quantile base
           bounds and faster ACI gamma=0.025 against Gate 8 (>=0.85 flood floor) and
           exact scorer.py interval_calibration_score.
  Lever 2: Non-linear tree-only stacking (+12h, +24h [QPF]) — HistGBDT + ExtraTrees + XGBoost
           (zero linear Ridge) using in-train OOF weights vs. fixed 50/25/25 blend, checking
           both flood RMSE and +24h symmetric ACI flood coverage.

Does NOT overwrite production models/. Writes reports/v8_experiment.json.

Usage:
    python -m src.models.v8_calibration_and_treestack_experiment
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from src.data import qpf as QPF
from src.data.features import FEATURE_SETS, add_physics_features, build_base_features, make_target
from src.data.loader import BASE_DIR, build_hourly_dataset
from src.hydrology.routing import PhysicalRoutingModel
from src.improvement import scorer as SC
from src.models import conformal as cf
from src.models import metrics as M
from src.models import train_and_evaluate as T
from src.models.config import load_active
from src.models.stacking import _fit_convex_weights


def _make_tree_members(cfg):
    members = [
        ("HistGBDT", HistGradientBoostingRegressor(**{**cfg.hgb_params(), "random_state": 0})),
        ("ExtraTrees", make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesRegressor(n_estimators=120, max_depth=16, min_samples_leaf=15,
                                max_features=0.7, n_jobs=1, random_state=0),
        )),
    ]
    try:
        import xgboost as xgb
        members.append(("XGBoost", xgb.XGBRegressor(
            n_estimators=350, learning_rate=0.03, max_depth=5, min_child_weight=25,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=0, n_jobs=1, verbosity=0,
        )))
    except ImportError:
        pass
    return members


def _fit_member(name, mdl, X, y, sw):
    if sw is None:
        return mdl.fit(X, y)
    if name == "ExtraTrees":
        return mdl.fit(X, y, extratreesregressor__sample_weight=sw)
    return mdl.fit(X, y, sample_weight=sw)


def run(out_path: Path | str | None = None) -> dict:
    t0 = time.time()
    df = build_hourly_dataset()
    idx = df.index
    cfg = load_active()
    Xb = build_base_features(df)
    qf = QPF.load_or_build_qpf_features(idx, BASE_DIR)
    phys = PhysicalRoutingModel.load(BASE_DIR / "models" / "physical_model.json")
    base_cols = FEATURE_SETS["M5_Full_Physics_Informed"]

    rep = {"lever1_cqr_calibration": {}, "lever2_nonlinear_treestack": {}}

    # =========================================================================
    # LEVER 1: CQR calibration tightening on saved v7 test/cal predictions
    # =========================================================================
    print("=== LEVER 1: CQR CALIBRATION TIGHTENING (+1h, +3h, +6h, +12h) ===")
    cqr_variants = (
        ("v7_q05_95_g010", 0.05, 0.95, 0.010),
        ("q10_90_g010",    0.10, 0.90, 0.010),
        ("q10_90_g020",    0.10, 0.90, 0.020),
        ("q05_95_g025",    0.05, 0.95, 0.025),
    )
    cov_by_var = {v[0]: {"overall": {}, "flood": {}} for v in cqr_variants}
    for h in (1, 3, 6, 12):
        Xp = add_physics_features(Xb, df, phys, h)
        X = Xp[base_cols]
        y = make_target(df, h)
        mk = T._split_masks(idx, y, h)
        cur = df["gue_h"]
        obs_t = df["gue_h_raw"].shift(-h)
        tstage = (cur + y).to_numpy()
        # Load actual v7 saved point predictions for exact parity
        cal_df = pd.read_csv(BASE_DIR / "reports" / "predictions" / f"calibration_predictions_h{h}.csv", index_col=0, parse_dates=True)
        te_df = pd.read_csv(BASE_DIR / "reports" / "predictions" / f"test_predictions_h{h}.csv", index_col=0, parse_dates=True)
        cal_m = mk["val"]
        te_m = mk["test"]
        hy_cal = cal_df["pred_hybrid"].reindex(idx[cal_m]).to_numpy()
        y_cal = obs_t[cal_m].to_numpy()
        hy_te = te_df["pred_hybrid"].reindex(idx[te_m]).to_numpy()
        y_te = obs_t[te_m].to_numpy()
        ok_cal = np.isfinite(hy_cal) & np.isfinite(y_cal)
        ok_te = np.isfinite(hy_te) & np.isfinite(y_te)

        # Fit both quantile pairs once per horizon
        q_cache = {}
        for ql_lvl, qh_lvl in ((0.05, 0.95), (0.10, 0.90)):
            mlo = T._fit_quantile(X, y, mk["train"], ql_lvl, cfg, tstage)
            mhi = T._fit_quantile(X, y, mk["train"], qh_lvl, cfg, tstage)
            rlo, rhi = (cur + mlo.predict(X)).to_numpy(), (cur + mhi.predict(X)).to_numpy()
            q_cache[(ql_lvl, qh_lvl)] = (np.minimum(rlo, rhi), np.maximum(rlo, rhi))

        for vname, ql_lvl, qh_lvl, gamma in cqr_variants:
            qlo, qhi = q_cache[(ql_lvl, qh_lvl)]
            cqr = cf.ConformalizedQuantileRegression().fit(
                y_cal[ok_cal], qlo[cal_m][ok_cal], qhi[cal_m][ok_cal], stage_cal=hy_cal[ok_cal]
            )
            lo_a, hi_a, _ = cf.aci_cqr_intervals(
                cqr, y_te, np.nan_to_num(qlo[te_m], nan=0.0), np.nan_to_num(qhi[te_m], nan=0.0),
                h, stage_test=np.nan_to_num(hy_te, nan=0.0), alpha=0.10, gamma=gamma,
            )
            lo_a, hi_a = np.minimum(lo_a, hy_te), np.maximum(hi_a, hy_te)
            c_all = cf.coverage(y_te[ok_te], lo_a[ok_te], hi_a[ok_te])
            fl = ok_te & (y_te >= 29.0)
            c_fl = cf.coverage(y_te[fl], lo_a[fl], hi_a[fl])
            cov_by_var[vname]["overall"][h] = round(c_all, 4)
            cov_by_var[vname]["flood"][h] = round(c_fl, 4)

    # Evaluate Gate 8 and exact scorer.py calibration score (using v7 +24h sym 0.875 / 0.859)
    for vname, d in cov_by_var.items():
        g8_pass = all(0.85 <= d["overall"][h] <= 0.95 for h in (1, 3, 6, 12)) and all(d["flood"][h] >= 0.85 for h in (1, 3, 6, 12))
        cal_vals = [
            SC.calibration_component(d["overall"][6]), SC.calibration_component(d["overall"][12]), SC.calibration_component(0.875),
            SC.calibration_component(d["flood"][6]),   SC.calibration_component(d["flood"][12]),   SC.calibration_component(0.859),
        ]
        cal_score = 100.0 * float(np.mean(cal_vals))
        rep["lever1_cqr_calibration"][vname] = {"gate8_pass": g8_pass, "cal_score": round(cal_score, 2), **d}
        print(f"  {vname:<16} | Gate8={'PASS' if g8_pass else 'WARN'} | cal_score={cal_score:5.2f} | "
              f"flood +1/+3/+6/+12: {d['flood'][1]:.3f} / {d['flood'][3]:.3f} / {d['flood'][6]:.3f} / {d['flood'][12]:.3f}")

    # =========================================================================
    # LEVER 2: Non-linear tree-only stack (+12h, +24h [QPF], zero Ridge)
    # =========================================================================
    print("\n=== LEVER 2: NON-LINEAR TREE-ONLY STACK (+12h, +24h [QPF], NO RIDGE) ===")
    for h in (12, 24):
        Xp = add_physics_features(Xb, df, phys, h)
        use_qpf = (qf is not None) and (h in QPF.QPF_PROMOTED_HORIZONS)
        X = pd.concat([Xp[base_cols], qf], axis=1) if use_qpf else Xp[base_cols]
        y = make_target(df, h)
        mk = T._split_masks(idx, y, h)
        cur = df["gue_h"].to_numpy()
        obs = df["gue_h_raw"].shift(-h).to_numpy()
        tstage = (df["gue_h"] + y).to_numpy()
        tr, va = mk["train"], mk["val"]
        te = mk["test"] & np.isfinite(obs) & np.isfinite(cur)
        X_tr, y_tr = X[tr], y[tr].to_numpy()
        w_tr = cfg.sample_weight(tstage[tr])

        # Chronological in-train OOF weights (last 35% of train)
        n = len(y_tr); sp = int(n * 0.65)
        oof_m = _make_tree_members(cfg)
        names = [nm for nm, _ in oof_m]
        sw_a = None if w_tr is None else w_tr[:sp]
        P_oof = np.column_stack([_fit_member(nm, m, X_tr.iloc[:sp], y_tr[:sp], sw_a).predict(X_tr.iloc[sp:]) for nm, m in oof_m])
        w_oof = _fit_convex_weights(y_tr[sp:], P_oof, stage_true=tstage[tr][sp:])

        # Fit full train models
        full_m = _make_tree_members(cfg)
        P_va = np.column_stack([cur[va] + _fit_member(nm, m, X_tr, y_tr, w_tr).predict(X[va]) for nm, m in full_m])
        P_te = np.column_stack([cur[te] + m.predict(X[te]) for _, m in full_m])
        p_v7 = P_te[:, 0]  # HistGBDT alone
        p_oof = P_te @ w_oof
        w_eq = np.array([0.50, 0.25, 0.25]) if len(names) == 3 else np.array([0.65, 0.35])
        p_eq = P_te @ w_eq

        # Also check +24h symmetric ACI flood coverage for each candidate
        y_te = obs[te]
        y_va = obs[va]
        hr = {"members": names, "oof_weights": {n: round(float(w), 3) for n, w in zip(names, w_oof)}, "candidates": {}}
        print(f"\n--- Horizon +{h}h {'[QPF]' if use_qpf else ''} (members: {', '.join(names)} | OOF w={hr['oof_weights']}) ---")
        for cname, pv, pt in (("TreeStack_OOF", P_va @ w_oof, p_oof), ("TreeStack_Fixed", P_va @ w_eq, p_eq)):
            res = {}
            for reg, m in (("all", np.ones(len(y_te), bool)), ("obs_ge15", y_te >= 15.0), ("obs_ge29", y_te >= 29.0)):
                eb, ec = y_te[m] - p_v7[m], y_te[m] - pt[m]
                rb, rc = M.rmse(eb), M.rmse(ec)
                dm, pv_dm = M.diebold_mariano(ec, eb, h) if m.sum() >= 20 else (float("nan"), float("nan"))
                res[reg] = {"rmse_v7": round(rb, 4), "rmse_cand": round(rc, 4), "change_pct": round((rc - rb) / rb * 100, 2),
                            "dm_p": None if not np.isfinite(pv_dm) else round(float(pv_dm), 4)}
            # Symmetric Mondrian ACI coverage check
            ok_v = np.isfinite(y_va) & np.isfinite(pv)
            mond = cf.MondrianConformal().fit(y_va[ok_v], pv[ok_v])
            lo_a, hi_a, _ = cf.aci_intervals(mond, y_te, pt, h, 0.10)
            c_all = cf.coverage(y_te, lo_a, hi_a)
            c_fl = cf.coverage(y_te[y_te >= 29.0], lo_a[y_te >= 29.0], hi_a[y_te >= 29.0])
            res["aci_sym_cov"] = {"all": round(c_all, 4), "ge29": round(c_fl, 4)}
            hr["candidates"][cname] = res
            ra, r15, r29 = res["all"], res["obs_ge15"], res["obs_ge29"]
            print(f"  {cname:<16} | all: {ra['rmse_v7']:.3f}->{ra['rmse_cand']:.3f} ({ra['change_pct']:+.1f}%) | "
                  f">=15: {r15['rmse_v7']:.3f}->{r15['rmse_cand']:.3f} ({r15['change_pct']:+.1f}%, p={r15['dm_p']}) | "
                  f">=29: {r29['rmse_v7']:.3f}->{r29['rmse_cand']:.3f} ({r29['change_pct']:+.1f}%, p={r29['dm_p']}) | "
                  f"SymACI cov all={c_all:.3f} >=29={c_fl:.3f}")
        rep["lever2_nonlinear_treestack"][f"h_{h}h"] = hr

    dest = Path(out_path) if out_path else (BASE_DIR / "reports" / "v8_experiment.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nwrote {dest} ({time.time() - t0:.1f}s)")
    return rep


if __name__ == "__main__":
    run()
