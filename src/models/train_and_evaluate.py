#!/usr/bin/env python3
"""
Model training and evaluation, computed end-to-end from data/raw.

Time split (hourly, UTC):   train <= 2023-09-30 | calibration/validation 2023-10-01..2024-09-30 | test >= 2024-10-01.
Rows are purged so that no training or calibration target falls inside a later period.
No hyper-parameter is tuned on the test set (one fixed configuration, see HGB_PARAMS).
Production v7 architecture:
  * Cross-family HeteroStackRegressor (HistGBDT + ExtraTrees + Ridge + MLP_64x32) with
    chronological in-train OOF meta-weights (leaving WY2024 100% untouched for conformal calibration).
  * Horizon-selective QPF promotion: causal CNRFC RNOHD0RSA QPF features promoted at +24h only.
  * Horizon-selective uncertainty: +1h..+12h asymmetric Mondrian CQR + ACI-CQR; +24h symmetric Mondrian ACI.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from src.data import qpf as QPF
from src.data.features import (FEATURE_SETS, HORIZONS, RAIN, ANTECEDENT, add_physics_features, build_base_features, make_target)
from src.data.loader import BASE_DIR, build_hourly_dataset
from src.hydrology.routing import PhysicalRoutingModel
from src.models import conformal as cf
from src.models import metrics as M
from src.models.config import ModelConfig, load_active
from src.models.stacking import FixedTreeStackRegressor, HeteroStackRegressor

TRAIN_END = pd.Timestamp("2023-09-30 23:00")
VAL_START, VAL_END = pd.Timestamp("2023-10-01 00:00"), pd.Timestamp("2024-09-30 23:00")
TEST_START = pd.Timestamp("2024-10-01 00:00")
CQR_HORIZONS = (1, 3, 6, 12)
STACK_HORIZONS = (1, 3, 6)
TREE_STACK_HORIZONS = (12,)
CQR_ACI_GAMMA = 0.025
# Active hyperparameters are loaded from config/model_config.json via src.models.config.load_active().
MODEL_DIR, REPORT_DIR = BASE_DIR / "models", BASE_DIR / "reports"
NAMES = {"pers": "1_Persistence", "hist": "7_HistGBDT", "phys": "9_Physical_Muskingum", "hyb": "10_HydroAudit_Hybrid"}


def _split_masks(idx, y, h):
    ok = y.notna().to_numpy()
    td = pd.Timedelta(hours=h)
    return {
        "train": ok & (idx + td <= TRAIN_END),
        "val": ok & (idx >= VAL_START) & (idx + td <= VAL_END),
        "test": (idx >= TEST_START),
    }


def _fit(X, y, mask, cfg: ModelConfig | None = None, target_stage=None):
    """Fit one HistGBDT on the rows in `mask`. target_stage (stage at t+h, same length as y) enables storm weighting."""
    cfg = cfg or ModelConfig()
    w = cfg.sample_weight(np.asarray(target_stage)[mask]) if target_stage is not None else None
    return HistGradientBoostingRegressor(**cfg.hgb_params()).fit(X[mask], y[mask], sample_weight=w)


def _fit_production(X, y, mask, cfg: ModelConfig | None = None, target_stage=None):
    """Fit the production v7 HeteroStackRegressor on `mask` with in-train chronological OOF meta-weights."""
    cfg = cfg or ModelConfig()
    st = None if target_stage is None else np.asarray(target_stage)[mask]
    w = cfg.sample_weight(st) if st is not None else None
    return HeteroStackRegressor(cfg=cfg, oof_tail_frac=0.35, random_state=0).fit(
        X[mask], y[mask], sample_weight=w, target_stage=st
    )


def _fit_quantile(X, y, mask, quantile: float, cfg: ModelConfig | None = None, target_stage=None):
    """Fit one pinball-loss quantile HistGBDT on the rows in `mask` for asymmetric CQR intervals."""
    cfg = cfg or ModelConfig()
    w = cfg.sample_weight(np.asarray(target_stage)[mask]) if target_stage is not None else None
    params = {**cfg.hgb_params(), "loss": "quantile", "quantile": float(quantile)}
    return HistGradientBoostingRegressor(**params).fit(X[mask], y[mask], sample_weight=w)


def _latency_variant(X, lag=4):
    X = X.copy()
    for c in RAIN + ANTECEDENT:
        X[c] = X[c].shift(lag)
    return X


def train_all(df: pd.DataFrame | None = None, verbose=True):
    t0 = time.time()
    df = build_hourly_dataset() if df is None else df
    MODEL_DIR.mkdir(exist_ok=True); (REPORT_DIR / "predictions").mkdir(parents=True, exist_ok=True)
    idx = df.index
    cfg = load_active()
    if verbose:
        print("model config:", cfg.short(), "| production: HeteroStackRegressor (v7)")
    Xb = build_base_features(df)
    qf = QPF.load_or_build_qpf_features(idx, BASE_DIR)
    qpf_promoted: list[int] = []
    if verbose:
        if qf is not None:
            print(f"CNRFC QPF loaded (valid 24h cov: {qf['qpf_24h'].notna().mean()*100:.1f}%); promoting for horizons {QPF.QPF_PROMOTED_HORIZONS}")
        else:
            print("CNRFC QPF not found; all horizons using gauge-only features")
    tr_rows = (idx <= TRAIN_END)
    phys = PhysicalRoutingModel().fit(df.loc[tr_rows, "hea_q"], df.loc[tr_rows, "gue_q"], df.loc[tr_rows, "gue_h"],
                                      train_start=idx[0], train_end=TRAIN_END)
    phys.save(MODEL_DIR / "physical_model.json")
    if verbose:
        print("physical params:", phys.params, f"({time.time()-t0:.0f}s)")
    summary = {"meta": {}, "horizons": {}}
    perm = {}
    for h in HORIZONS:
        Xp = add_physics_features(Xb, df, phys, h)
        y = make_target(df, h)
        mk = _split_masks(idx, y, h)
        obs_t = df["gue_h_raw"].shift(-h)
        cur = df["gue_h"]
        tstage = (cur + y).to_numpy()
        models = {}
        fits = {name: cols for name, cols in FEATURE_SETS.items()}
        X_sets = {name: Xp[cols] for name, cols in fits.items()}
        X_sets["M5b_Full_with_4h_Rain_Latency"] = _latency_variant(Xp, 4)[FEATURE_SETS["M5_Full_Physics_Informed"]]
        use_qpf = (qf is not None) and (h in QPF.QPF_PROMOTED_HORIZONS)
        if use_qpf:
            X_sets["M6_Full_Physics_Plus_Real_QPF"] = pd.concat([Xp[FEATURE_SETS["M5_Full_Physics_Informed"]], qf], axis=1)
            qpf_promoted.append(h)
        preds = {}
        for name, X in X_sets.items():
            mdl = _fit(X, y, mk["train"], cfg, tstage); models[name] = mdl
            preds[name] = cur + mdl.predict(X)
        if h == 6:                                     # reference distribution of model inputs (training rows) for drift monitoring
            from src.monitoring.drift import build_reference_stats
            (MODEL_DIR / "reference_stats.json").write_text(json.dumps(build_reference_stats(X_sets["M5_Full_Physics_Informed"][mk["train"]])))

        # ---- production v8 (HeteroStackRegressor +1/+3/+6h; FixedTreeStackRegressor +12h; QPF HistGBDT +24h)
        feat_name = "M6_Full_Physics_Plus_Real_QPF" if use_qpf else "M5_Full_Physics_Informed"
        X_prod = X_sets[feat_name]
        use_stack = h in STACK_HORIZONS
        use_tree_stack = h in TREE_STACK_HORIZONS
        if use_stack:
            prod_mdl = _fit_production(X_prod, y, mk["train"], cfg, tstage)
            prod_name = "M7_HeteroStack_Plus_Real_QPF" if use_qpf else "M7_HeteroStack_Physics_Informed"
            preds[prod_name] = cur + prod_mdl.predict(X_prod)
            stack_w = prod_mdl.weights_dict()
        elif use_tree_stack:
            w_tr = cfg.sample_weight(tstage[mk["train"]])
            prod_mdl = FixedTreeStackRegressor(cfg=cfg, random_state=0).fit(X_prod[mk["train"]], y[mk["train"]], sample_weight=w_tr)
            prod_name = "M8_TreeStack_Fixed_Physics_Informed"
            preds[prod_name] = cur + prod_mdl.predict(X_prod)
            stack_w = prod_mdl.weights_dict()
        else:
            prod_mdl = models[feat_name]
            prod_name = feat_name
            stack_w = None
        joblib.dump(prod_mdl, MODEL_DIR / f"hybrid_h{h}.joblib", compress=3)
        joblib.dump(models["M2_Stage_Plus_Rain"], MODEL_DIR / f"fallback_stage_rain_h{h}.joblib", compress=3)

        preds["phys"] = cur + Xp["phys_dh"]
        preds["pers"] = cur
        # ---- conformal (calibrated on validation period only — 100% disjoint from stack meta-weights)
        hyb = preds[prod_name]
        cal_m = mk["val"] & hyb.notna().to_numpy()
        mond = cf.MondrianConformal().fit(obs_t[cal_m], hyb[cal_m])
        (MODEL_DIR / f"conformal_h{h}.json").write_text(json.dumps(mond.to_dict()))
        fb = preds["M2_Stage_Plus_Rain"]
        cal_fb = mk["val"] & fb.notna().to_numpy()
        mond_fb = cf.MondrianConformal().fit(obs_t[cal_fb], fb[cal_fb])
        (MODEL_DIR / f"conformal_fallback_h{h}.json").write_text(json.dumps(mond_fb.to_dict()))

        te = mk["test"]
        hy_te, y_te = hyb[te].to_numpy(), obs_t[te].to_numpy()
        use_cqr = h in CQR_HORIZONS
        if use_cqr:
            m_qlo = _fit_quantile(X_prod, y, mk["train"], 0.05, cfg, tstage)
            m_qhi = _fit_quantile(X_prod, y, mk["train"], 0.95, cfg, tstage)
            joblib.dump(m_qlo, MODEL_DIR / f"quantile_lo_h{h}.joblib", compress=3)
            joblib.dump(m_qhi, MODEL_DIR / f"quantile_hi_h{h}.joblib", compress=3)
            raw_qlo = cur + m_qlo.predict(X_prod)
            raw_qhi = cur + m_qhi.predict(X_prod)
            q_lo = pd.Series(np.minimum(raw_qlo.to_numpy(), raw_qhi.to_numpy()), index=idx)
            q_hi = pd.Series(np.maximum(raw_qlo.to_numpy(), raw_qhi.to_numpy()), index=idx)
            cqr = cf.ConformalizedQuantileRegression().fit(obs_t[cal_m], q_lo[cal_m], q_hi[cal_m], stage_cal=hyb[cal_m])
            (MODEL_DIR / f"conformal_cqr_h{h}.json").write_text(json.dumps(cqr.to_dict()))
            qlo_te, qhi_te = q_lo[te].to_numpy(), q_hi[te].to_numpy()
            lo_s, hi_s = cqr.intervals(np.nan_to_num(qlo_te, nan=0.0), np.nan_to_num(qhi_te, nan=0.0),
                                       stage=np.nan_to_num(hy_te, nan=0.0), alpha=0.10)
            lo_a, hi_a, a_path = cf.aci_cqr_intervals(cqr, y_te, np.nan_to_num(qlo_te, nan=0.0),
                                                      np.nan_to_num(qhi_te, nan=0.0), h,
                                                      stage_test=np.nan_to_num(hy_te, nan=0.0), alpha=0.10,
                                                      gamma=CQR_ACI_GAMMA, point_pred=hy_te)
            lo_s, hi_s = np.minimum(lo_s, hy_te), np.maximum(hi_s, hy_te)
        else:
            for stale in (f"quantile_lo_h{h}.joblib", f"quantile_hi_h{h}.joblib", f"conformal_cqr_h{h}.json"):
                (MODEL_DIR / stale).unlink(missing_ok=True)
            lo_s, hi_s = mond.intervals(np.nan_to_num(hy_te, nan=0.0), 0.10)
            lo_a, hi_a, a_path = cf.aci_intervals(mond, y_te, np.nan_to_num(hy_te, nan=0.0), h, 0.10)

        bad = ~np.isfinite(hy_te)
        for a in (lo_s, hi_s, lo_a, hi_a):
            a[bad] = np.nan
        # ---- predictions table
        T = pd.DataFrame({"stage_at_issue_ft": cur[te], "obs_target_ft": obs_t[te], "pred_persistence": preds["pers"][te],
                          "pred_histgbdt": preds["M4_Stage_Rain_Upstream_Antecedent"][te], "pred_physical": preds["phys"][te],
                          "pred_hybrid": hyb[te], "pred_M1": preds["M1_Stage_Only"][te], "pred_M2": preds["M2_Stage_Plus_Rain"][te],
                          "pred_M3": preds["M3_Stage_Rain_Upstream"][te], "pred_M5": preds["M5_Full_Physics_Informed"][te],
                          "pred_M5b_latency4h": preds["M5b_Full_with_4h_Rain_Latency"][te],
                          "hy_lo_static": lo_s, "hy_hi_static": hi_s, "hy_lo_aci": lo_a, "hy_hi_aci": hi_a, "aci_alpha": a_path,
                          "rain_6h_mm": Xp["rain_sum_6h"][te], "hea_h": df["hea_h"][te], "hop_h": df["hop_h"][te]})
        T.index.name = "issue_time_utc"
        T.to_csv(REPORT_DIR / "predictions" / f"test_predictions_h{h}.csv", float_format="%.4f")
        V = pd.DataFrame({"obs_target_ft": obs_t[cal_m], "pred_hybrid": hyb[cal_m]})
        V.to_csv(REPORT_DIR / "predictions" / f"calibration_predictions_h{h}.csv", float_format="%.4f")
        # ---- metrics
        ok = np.isfinite(T["obs_target_ft"]) & np.isfinite(T["pred_hybrid"]) & np.isfinite(T["pred_persistence"]) & np.isfinite(T["pred_physical"]) & np.isfinite(T["pred_histgbdt"])
        E = T[ok]
        obs, ref = E["obs_target_ft"].to_numpy(), E["pred_persistence"].to_numpy()
        hw = obs >= 15.0
        res = {"n_test_rows": int(ok.sum()), "n_ge15": int((obs >= 15).sum()), "n_ge29": int((obs >= 29).sum()),
               "production_model": prod_name, "stack_weights": stack_w, "models": {}}
        for key, col in (("pers", "pred_persistence"), ("hist", "pred_histgbdt"), ("phys", "pred_physical"), ("hyb", "pred_hybrid")):
            p = E[col].to_numpy()
            dm, pv = (0.0, 1.0) if key == "pers" else M.diebold_mariano(obs[hw] - p[hw], obs[hw] - ref[hw], h)
            res["models"][NAMES[key]] = {
                "regression_by_regime": M.regression_by_regime(obs, p, ref),
                "classification": {"NWS_Minor_Flood_32ft": M.contingency(obs, p, 32.0)},
                "diebold_mariano_vs_persistence_high_water": {"dm_stat": dm, "p_value": pv}}
        res["ablations"] = {}
        ablation_cols = {"M1_Stage_Only": "pred_M1", "M2_Stage_Plus_Rain": "pred_M2", "M3_Stage_Rain_Upstream": "pred_M3",
                         "M4_Stage_Rain_Upstream_Antecedent": "pred_histgbdt", "M5_Full_Physics_Informed": "pred_M5",
                         "M5b_Full_with_4h_Rain_Latency": "pred_M5b_latency4h"}
        for name, col in ablation_cols.items():
            res["ablations"][name] = M.regression_by_regime(obs, E[col].to_numpy(), ref)
        if use_qpf:
            res["ablations"]["M6_Full_Physics_Plus_Real_QPF"] = M.regression_by_regime(obs, preds["M6_Full_Physics_Plus_Real_QPF"][te][ok.to_numpy()].to_numpy(), ref)
        res["block_bootstrap_95ci"] = {"Overall": M.block_bootstrap_ci(obs, E["pred_hybrid"].to_numpy(), ref),
                                       "High_Water_ge_15ft": M.block_bootstrap_ci(obs[hw], E["pred_hybrid"].to_numpy()[hw], ref[hw], block=48)}
        cov = {}
        for lab, (lo, hi) in {"static_mondrian": ("hy_lo_static", "hy_hi_static"), "aci": ("hy_lo_aci", "hy_hi_aci")}.items():
            cov[lab] = {}
            for rn, m in M.regime_masks(obs).items():
                cov[lab][rn] = {"coverage": cf.coverage(obs[m], E[lo].to_numpy()[m], E[hi].to_numpy()[m]) if m.any() else None,
                                "mean_width_ft": float(np.nanmean((E[hi] - E[lo]).to_numpy()[m])) if m.any() else None, "n": int(m.sum())}
        res["conformal_90"] = {"nominal": 0.90, "method": "mondrian_cqr" if use_cqr else "mondrian_symmetric",
                               "calibration_n": int(cal_m.sum()), **cov}
        summary["horizons"][f"h_{h}h"] = res
        if h in (6, 12):
            sel = (T["obs_target_ft"] >= 15).to_numpy() & ok.reindex(T.index).to_numpy()
            Xte = X_sets["M5_Full_Physics_Informed"][te][sel]
            yte = (T["obs_target_ft"] - T["stage_at_issue_ft"]).to_numpy()[sel]
            pi = permutation_importance(models["M5_Full_Physics_Informed"], Xte, yte, scoring="neg_root_mean_squared_error", n_repeats=5, random_state=0)
            imp = pd.Series(np.maximum(pi.importances_mean, 0), index=Xte.columns)
            imp = (imp / imp.sum()).sort_values(ascending=False).head(8)
            perm[f"{h}h"] = [{"feature": k, "importance": float(v)} for k, v in imp.items()]
        if verbose:
            r = res["models"]
            tag = " [QPF]" if use_qpf else ""
            cmode = "ACI-CQR" if use_cqr else "ACI-Sym"
            fl_cov = cov["aci"]["Flood_Stages_ge_29ft"]["coverage"]
            print(f"h={h:>2}{tag:<6} RMSE all: pers {r[NAMES['pers']]['regression_by_regime']['Overall']['RMSE_ft']:.3f} hist {r[NAMES['hist']]['regression_by_regime']['Overall']['RMSE_ft']:.3f} "
                  f"phys {r[NAMES['phys']]['regression_by_regime']['Overall']['RMSE_ft']:.3f} hybrid {r[NAMES['hyb']]['regression_by_regime']['Overall']['RMSE_ft']:.3f} | "
                  f">=29: pers {r[NAMES['pers']]['regression_by_regime']['Flood_Stages_ge_29ft']['RMSE_ft']:.3f} hybrid {r[NAMES['hyb']]['regression_by_regime']['Flood_Stages_ge_29ft']['RMSE_ft']:.3f} "
                  f"| {cmode} cov all {cov['aci']['Overall']['coverage']:.3f} >=29 {fl_cov:.3f}" + (f" | w={stack_w}" if stack_w else "") + f" ({time.time()-t0:.0f}s)", flush=True)
    summary["feature_importance_by_horizon"] = perm
    summary["meta"] = {
        "train_period_utc": [str(df.index[0]), str(TRAIN_END)], "calibration_period_utc": [str(VAL_START), str(VAL_END)],
        "test_period_utc": [str(TEST_START), str(df.index[-1])], "hgb_params": cfg.hgb_params(), "model_config": cfg.to_dict(), "physical_params": json.loads(phys.params.to_json()),
        "horizons": list(HORIZONS), "qpf_promoted_horizons": qpf_promoted, "cqr_horizons": list(CQR_HORIZONS),
        "production_architecture": "horizon_selective_HeteroStack_and_HistGBDT", "stack_horizons": list(STACK_HORIZONS), "n_hourly_rows": int(len(df))}
    return summary


def rolling_origin(df: pd.DataFrame | None = None, horizons=(6, 12), first_wy=2021, verbose=True) -> dict:
    """Expanding-window evaluation by water year (Oct 1 - Sep 30): every fold trains only on data strictly before
    the fold, re-fitting the physical model too. Gives flood-regime skill across many more storms than the
    single test split."""
    df = build_hourly_dataset() if df is None else df
    idx = df.index
    Xb = build_base_features(df)
    cfg = load_active()
    out = {}
    last = idx[-1]
    for h in horizons:
        folds = []
        pooled = {"obs": [], "pers": [], "hist": [], "hyb": []}
        for wy in range(first_wy, last.year + 2):
            start = pd.Timestamp(f"{wy-1}-10-01 00:00"); end = min(pd.Timestamp(f"{wy}-09-30 23:00"), last)
            if start > last:
                break
            train_end = start - pd.Timedelta(hours=1)
            phys = PhysicalRoutingModel().fit(df.loc[idx <= train_end, "hea_q"], df.loc[idx <= train_end, "gue_q"],
                                              df.loc[idx <= train_end, "gue_h"], train_start=idx[0], train_end=train_end)
            Xp = add_physics_features(Xb, df, phys, h)
            y = make_target(df, h)
            tr = y.notna().to_numpy() & (idx + pd.Timedelta(hours=h) <= train_end)
            te = y.notna().to_numpy() & (idx >= start) & (idx <= end)
            cur = df["gue_h"]; obs = (cur + y)[te].to_numpy()
            if te.sum() == 0:
                continue
            tst = (cur + y).to_numpy()
            p_h = cur[te].to_numpy() + _fit(Xp[FEATURE_SETS["M4_Stage_Rain_Upstream_Antecedent"]], y, tr, cfg, tst).predict(Xp[FEATURE_SETS["M4_Stage_Rain_Upstream_Antecedent"]][te])
            p_y = cur[te].to_numpy() + _fit(Xp[FEATURE_SETS["M5_Full_Physics_Informed"]], y, tr, cfg, tst).predict(Xp[FEATURE_SETS["M5_Full_Physics_Informed"]][te])
            ref = cur[te].to_numpy()
            m = np.isfinite(obs) & np.isfinite(ref)
            fl = m & (obs >= 29)
            f = {"water_year": wy, "n": int(m.sum()), "n_ge29": int(fl.sum()),
                 "rmse_all": {"persistence": M.rmse((obs - ref)[m]), "histgbdt": M.rmse((obs - p_h)[m]), "hybrid": M.rmse((obs - p_y)[m])}}
            if fl.sum():
                f["rmse_ge29"] = {"persistence": M.rmse((obs - ref)[fl]), "histgbdt": M.rmse((obs - p_h)[fl]), "hybrid": M.rmse((obs - p_y)[fl])}
            folds.append(f)
            for k, v in (("obs", obs), ("pers", ref), ("hist", p_h), ("hyb", p_y)):
                pooled[k].append(v[m])
            if verbose:
                print(f"  WY{wy} h={h}: n={f['n']} flood_h={f['n_ge29']} rmse_all P/H/Y {f['rmse_all']['persistence']:.3f}/{f['rmse_all']['histgbdt']:.3f}/{f['rmse_all']['hybrid']:.3f}", flush=True)
        o = np.concatenate(pooled["obs"]); pr = {k: np.concatenate(v) for k, v in pooled.items() if k != "obs"}
        fl = o >= 29
        out[f"h_{h}h"] = {"folds": folds, "pooled": {
            "n": int(len(o)), "n_ge29": int(fl.sum()),
            "rmse_all": {k: M.rmse(o - v) for k, v in pr.items()},
            "rmse_ge29": {k: M.rmse((o - v)[fl]) for k, v in pr.items()},
            "dm_hybrid_vs_persistence_ge15": dict(zip(("dm_stat", "p_value"), M.diebold_mariano((o - pr["hyb"])[o >= 15], (o - pr["pers"])[o >= 15], h))),
            "dm_hybrid_vs_histgbdt_ge15": dict(zip(("dm_stat", "p_value"), M.diebold_mariano((o - pr["hyb"])[o >= 15], (o - pr["hist"])[o >= 15], h)))}}
    return out


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def save_json(obj, path):
    Path(path).write_text(json.dumps(_clean(obj), indent=1), encoding="utf-8")


if __name__ == "__main__":
    s = train_all()
    save_json(s, REPORT_DIR / "model_validation_summary.json")
    print("rolling-origin evaluation ...")
    save_json(rolling_origin(), REPORT_DIR / "rolling_origin_evaluation.json")
