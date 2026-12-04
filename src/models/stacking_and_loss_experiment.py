#!/usr/bin/env python3
"""
Zero-leakage accuracy improvement ablation suite for HydroAudit-Hybrid v6.

Tests three principled accuracy levers against the locked v6 production baseline
(gauge-only M5 at +6h/+12h, M6+QPF at +24h) on the exact same purged splits
(train <= 2023-09-30, val = WY2024 for meta-weights only, test >= 2024-10-01):

  1. Diverse_HGB_Bag:   5-model variance-reduced HistGBDT ensemble (varying max_leaf_nodes,
                        min_samples_leaf, l2_regularization, seeds).
  2. Hetero_Stack:      Cross-family convex stack of HistGBDT + ExtraTrees + Ridge + MLP
                        (+ LightGBM/XGBoost if installed), with non-negative meta-weights
                        fitted STRICTLY on the disjoint WY2024 validation year.
  3. LogStage_PeakWt:   Variance-stabilized log(stage + 5) residual target with boosted
                        high-water / flood-regime sample weights.

Does NOT overwrite production models/. Writes reports/stacking_and_loss_experiment.json.

Usage:
    python -m src.models.stacking_and_loss_experiment
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import qpf as QPF
from src.data.features import FEATURE_SETS, add_physics_features, build_base_features, make_target
from src.data.loader import BASE_DIR, build_hourly_dataset
from src.hydrology.routing import PhysicalRoutingModel
from src.models import metrics as M
from src.models import train_and_evaluate as T
from src.models.config import load_active

HORIZONS = (6, 12, 24)


def _fit_convex_weights(y_val: np.ndarray, preds_val: np.ndarray) -> np.ndarray:
    """Fit non-negative weights summing to 1 minimizing validation MSE (weighted toward high water)."""
    ok = np.isfinite(y_val) & np.all(np.isfinite(preds_val), axis=1)
    y = y_val[ok]
    P = preds_val[ok]
    m = P.shape[1]
    sw = np.where(y >= 29.0, 4.0, np.where(y >= 15.0, 2.0, 1.0))

    def loss(w):
        r = y - P @ w
        return float(np.mean(sw * (r ** 2)))

    res = minimize(
        loss,
        np.full(m, 1.0 / m),
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def _fit_diverse_hgb_bag(X_tr, y_tr, w_tr, cfg):
    """5-member HistGBDT bag spanning shallow/regularized to expressive leaf structures."""
    base = cfg.hgb_params()
    specs = [
        {"max_leaf_nodes": 15, "min_samples_leaf": 60, "l2_regularization": 3.0, "random_state": 0},
        {"max_leaf_nodes": 24, "min_samples_leaf": 40, "l2_regularization": 1.0, "random_state": 1},
        {"max_leaf_nodes": 31, "min_samples_leaf": 30, "l2_regularization": 0.5, "random_state": 2},
        {"max_leaf_nodes": 20, "min_samples_leaf": 50, "l2_regularization": 2.0, "max_features": 0.75, "random_state": 3},
        {"max_leaf_nodes": 28, "min_samples_leaf": 35, "l2_regularization": 1.0, "max_features": 0.80, "random_state": 4},
    ]
    models = []
    for sp in specs:
        p = {**base, **sp, "max_iter": 350}
        models.append(HistGradientBoostingRegressor(**p).fit(X_tr, y_tr, sample_weight=w_tr))
    return models


def _fit_hetero_base_models(X_tr, y_tr, w_tr, cfg):
    """Fit diverse model families (HistGBDT, ExtraTrees, Ridge, MLP, plus optional LightGBM/XGBoost)."""
    fitted = []

    # 1. Production-style HistGBDT
    m_hgb = HistGradientBoostingRegressor(**cfg.hgb_params()).fit(X_tr, y_tr, sample_weight=w_tr)
    fitted.append(("HistGBDT", m_hgb))

    # 2. ExtraTrees (high-bias/low-variance randomized splits on median-imputed features)
    m_et = make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesRegressor(n_estimators=120, max_depth=16, min_samples_leaf=15, max_features=0.7, n_jobs=-1, random_state=0),
    )
    m_et.fit(X_tr, y_tr, extratreesregressor__sample_weight=w_tr)
    fitted.append(("ExtraTrees", m_et))

    # 3. Regularized linear Ridge (extrapolates smoothly beyond tree max stage!)
    m_ridge = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=100.0),
    )
    m_ridge.fit(X_tr, y_tr, ridge__sample_weight=w_tr)
    fitted.append(("Ridge", m_ridge))

    # 4. Compact 2-layer MLP neural net (64 -> 32, early stopping)
    m_mlp = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.05, learning_rate_init=1e-3,
                     max_iter=150, early_stopping=True, n_iter_no_change=12, random_state=0),
    )
    m_mlp.fit(X_tr, y_tr)
    fitted.append(("MLP_64x32", m_mlp))

    # 5. Optional LightGBM / XGBoost if available in local environment
    try:
        import lightgbm as lgb
        m_lgb = lgb.LGBMRegressor(
            n_estimators=350, learning_rate=0.03, num_leaves=24, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=0, verbose=-1, n_jobs=-1
        ).fit(X_tr, y_tr, sample_weight=w_tr)
        fitted.append(("LightGBM", m_lgb))
    except ImportError:
        pass

    try:
        import xgboost as xgb
        m_xgb = xgb.XGBRegressor(
            n_estimators=350, learning_rate=0.03, max_depth=5, min_child_weight=20,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=0, n_jobs=-1, verbosity=0
        ).fit(X_tr, y_tr, sample_weight=w_tr)
        fitted.append(("XGBoost", m_xgb))
    except ImportError:
        pass

    return fitted


def _fit_log_stage_peak_weighted(X_tr, cur_tr, y_tr, cfg):
    """Predict delta log(stage + 5.0) with stronger flood-regime sample weights (3x >=29ft, 1.8x >=15ft)."""
    tstage = cur_tr + y_tr
    y_log = np.log(np.maximum(tstage + 5.0, 1.0)) - np.log(np.maximum(cur_tr + 5.0, 1.0))
    w = np.where(tstage >= 29.0, 3.0, np.where(tstage >= 15.0, 1.8, 1.0))
    mdl = HistGradientBoostingRegressor(**{**cfg.hgb_params(), "max_iter": 350}).fit(X_tr, y_log, sample_weight=w)
    return mdl


def _eval_candidate(y_te: np.ndarray, p_base: np.ndarray, p_cand: np.ndarray, h: int) -> dict:
    out = {}
    for reg, mask in (("all", np.ones(len(y_te), bool)), ("obs_ge15", y_te >= 15.0), ("obs_ge29", y_te >= 29.0)):
        if mask.sum() == 0:
            continue
        eb = y_te[mask] - p_base[mask]
        ec = y_te[mask] - p_cand[mask]
        rb, rc = M.rmse(eb), M.rmse(ec)
        pct = (rc - rb) / rb * 100.0 if rb > 0 else 0.0
        dm, pval = M.diebold_mariano(ec, eb, max(h, 1)) if mask.sum() >= 20 else (float("nan"), float("nan"))
        out[reg] = {
            "n": int(mask.sum()),
            "rmse_v6": round(rb, 4),
            "rmse_cand": round(rc, 4),
            "change_pct": round(pct, 2),
            "dm_stat": None if not np.isfinite(dm) else round(float(dm), 3),
            "dm_p_value": None if not np.isfinite(pval) else round(float(pval), 4),
        }
    return out


def run(out_path: Path | str | None = None) -> dict:
    t0 = time.time()
    df = build_hourly_dataset()
    idx = df.index
    cfg = load_active()
    Xb = build_base_features(df)
    qf = QPF.load_or_build_qpf_features(idx, BASE_DIR)
    phys = PhysicalRoutingModel.load(BASE_DIR / "models" / "physical_model.json")
    base_cols = FEATURE_SETS["M5_Full_Physics_Informed"]

    rep = {"model_config": cfg.short(), "horizons": {}}
    print("=== ACCURACY IMPROVEMENT ABLATION VS. LOCKED v6 BASELINE (2024-10-01 .. 2026-11-07) ===")

    for h in HORIZONS:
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
        X_va, cur_va, y_va_abs = X[va], cur[va], obs[va]
        X_te, cur_te, y_te = X[te], cur[te], obs[te]

        # Locked v6 baseline
        m_v6 = T._fit(X, y, tr, cfg, tstage)
        p_v6 = cur_te + m_v6.predict(X_te)

        # 1. Diverse 5-member HistGBDT bag
        bag = _fit_diverse_hgb_bag(X_tr, y_tr, w_tr, cfg)
        p_bag = cur_te + np.mean([m.predict(X_te) for m in bag], axis=0)

        # 2. Heterogeneous stack (meta-weights fit strictly on disjoint WY2024 val)
        hetero = _fit_hetero_base_models(X_tr, y_tr, w_tr, cfg)
        names = [nm for nm, _ in hetero]
        P_va = np.column_stack([cur_va + m.predict(X_va) for _, m in hetero])
        P_te = np.column_stack([cur_te + m.predict(X_te) for _, m in hetero])
        meta_w = _fit_convex_weights(y_va_abs, P_va)
        p_stack = P_te @ meta_w

        # 3. Log-stage transform + stronger flood-peak weighting
        m_log = _fit_log_stage_peak_weighted(X_tr, cur[tr], y_tr, cfg)
        dlog_te = m_log.predict(X_te)
        p_log = np.maximum(cur_te + 5.0, 1.0) * np.exp(dlog_te) - 5.0

        tag = "[QPF]" if use_qpf else "     "
        print(f"\n--- Horizon +{h}h {tag} (base models: {', '.join(names)}) ---")
        print("  Val meta-weights:", {n: round(float(w), 3) for n, w in zip(names, meta_w)})

        hr = {"meta_weights": {n: round(float(w), 4) for n, w in zip(names, meta_w)}, "candidates": {}}
        for cname, pc in (("Diverse_HGB_Bag", p_bag), ("Hetero_Stack", p_stack), ("LogStage_PeakWt", p_log)):
            ev = _eval_candidate(y_te, p_v6, pc, h)
            hr["candidates"][cname] = ev
            ra, r15, r29 = ev["all"], ev["obs_ge15"], ev["obs_ge29"]
            print(f"  {cname:<16} | all: {ra['rmse_v6']:.3f} -> {ra['rmse_cand']:.3f} ({ra['change_pct']:+.1f}%) | "
                  f">=15ft: {r15['rmse_v6']:.3f} -> {r15['rmse_cand']:.3f} ({r15['change_pct']:+.1f}%, p={r15['dm_p_value']}) | "
                  f">=29ft: {r29['rmse_v6']:.3f} -> {r29['rmse_cand']:.3f} ({r29['change_pct']:+.1f}%, p={r29['dm_p_value']})")
        rep["horizons"][f"h_{h}h"] = hr

    dest = Path(out_path) if out_path else (BASE_DIR / "reports" / "stacking_and_loss_experiment.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nwrote {dest} ({time.time() - t0:.1f}s)")
    return rep


if __name__ == "__main__":
    run()
