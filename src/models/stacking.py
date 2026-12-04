#!/usr/bin/env python3
"""
Deterministic, zero-leakage heterogeneous stacking regressor for HydroAudit-Hybrid v7.

Combines four complementary model families:
  1. HistGradientBoostingRegressor (boosted trees, native NaN splits)
  2. ExtraTreesRegressor           (variance-reduced randomized trees)
  3. Ridge                         (smooth linear extrapolation)
  4. MLPRegressor (64x32)          (smooth neural non-linearities)

Convex non-negative meta-weights summing to 1 are fitted strictly on a held-out
chronological tail inside the training window (last 35% of training rows, e.g. WY2022-2023),
leaving the external validation year (WY2024) 100% untouched for conformal calibration.
All base learners use fixed random_state=0 and n_jobs=1 for bit-for-bit reproducibility.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.config import ModelConfig


def _fit_convex_weights(
    y_true: np.ndarray,
    preds: np.ndarray,
    stage_true: np.ndarray | None = None,
    w15: float = 1.0,
    w29: float = 1.0,
) -> np.ndarray:
    """Fit non-negative weights summing to 1 minimizing config-weighted MSE (uniform when w15=w29=1.0)."""
    ok = np.isfinite(y_true) & np.all(np.isfinite(preds), axis=1)
    y = y_true[ok]
    P = preds[ok]
    m = P.shape[1]
    if len(y) < 50:
        return np.full(m, 1.0 / m)
    if stage_true is not None and (w15 != 1.0 or w29 != 1.0):
        st = stage_true[ok]
        sw = np.where(st >= 29.0, float(w29), np.where(st >= 15.0, float(w15), 1.0))
    else:
        sw = np.ones(len(y), float)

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
    s = float(w.sum())
    return (w / s) if s > 0 else np.full(m, 1.0 / m)


class HeteroStackRegressor(BaseEstimator, RegressorMixin):
    """Cross-family convex stack with chronological in-train OOF meta-weight fitting."""

    def __init__(self, cfg: ModelConfig | None = None, oof_tail_frac: float = 0.35, random_state: int = 0):
        self.cfg = cfg
        self.oof_tail_frac = float(oof_tail_frac)
        self.random_state = int(random_state)

    def _make_base_models(self) -> list[tuple[str, object]]:
        cfg = self.cfg or ModelConfig()
        hgb_p = {**cfg.hgb_params(), "random_state": self.random_state}
        return [
            ("HistGBDT", HistGradientBoostingRegressor(**hgb_p)),
            ("ExtraTrees", make_pipeline(
                SimpleImputer(strategy="median"),
                ExtraTreesRegressor(
                    n_estimators=100, max_depth=16, min_samples_leaf=15,
                    max_features=0.7, n_jobs=1, random_state=self.random_state,
                ),
            )),
            ("Ridge", make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                Ridge(alpha=100.0),
            )),
            ("MLP_64x32", make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(64, 32), alpha=0.05, learning_rate_init=1e-3,
                    max_iter=300, early_stopping=True, n_iter_no_change=12,
                    random_state=self.random_state,
                ),
            )),
        ]

    @staticmethod
    def _fit_one(name: str, mdl, X, y, sample_weight):
        if sample_weight is None or name == "MLP_64x32":
            return mdl.fit(X, y)
        if name == "ExtraTrees":
            return mdl.fit(X, y, extratreesregressor__sample_weight=sample_weight)
        if name == "Ridge":
            return mdl.fit(X, y, ridge__sample_weight=sample_weight)
        return mdl.fit(X, y, sample_weight=sample_weight)

    def fit(self, X, y, sample_weight=None, target_stage=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            X_arr = X
        else:
            X_arr = np.asarray(X, float)
        y_arr = np.asarray(y, float)
        sw = None if sample_weight is None else np.asarray(sample_weight, float)
        st = None if target_stage is None else np.asarray(target_stage, float)

        n = len(y_arr)
        split = int(n * (1.0 - self.oof_tail_frac))
        if split >= 200 and (n - split) >= 100:
            X_a = X_arr.iloc[:split] if isinstance(X_arr, pd.DataFrame) else X_arr[:split]
            X_b = X_arr.iloc[split:] if isinstance(X_arr, pd.DataFrame) else X_arr[split:]
            y_a, y_b = y_arr[:split], y_arr[split:]
            sw_a = None if sw is None else sw[:split]
            st_b = None if st is None else st[split:]
            oof_models = self._make_base_models()
            P_b = np.column_stack([
                self._fit_one(nm, m, X_a, y_a, sw_a).predict(X_b) for nm, m in oof_models
            ])
            cfg_eff = self.cfg or ModelConfig()
            self.meta_weights_ = _fit_convex_weights(y_b, P_b, stage_true=st_b, w15=cfg_eff.w15, w29=cfg_eff.w29)
        else:
            self.meta_weights_ = np.full(4, 0.25)

        self.estimators_ = []
        self.model_names_ = []
        for nm, m in self._make_base_models():
            self._fit_one(nm, m, X_arr, y_arr, sw)
            self.estimators_.append(m)
            self.model_names_.append(nm)
        return self

    def predict(self, X) -> np.ndarray:
        P = np.column_stack([m.predict(X) for m in self.estimators_])
        return P @ self.meta_weights_

    def weights_dict(self) -> dict[str, float]:
        return {n: round(float(w), 4) for n, w in zip(self.model_names_, self.meta_weights_)}


class FixedTreeStackRegressor(BaseEstimator, RegressorMixin):
    """Deterministic non-linear tree ensemble (HistGBDT + ExtraTrees + optional XGBoost) with fixed 50/25/25 weights.

    Avoids linear Ridge distortion on non-linear +12h rainfall-runoff regimes while cutting variance.
    """

    def __init__(self, cfg: ModelConfig | None = None, random_state: int = 0):
        self.cfg = cfg
        self.random_state = int(random_state)

    def fit(self, X, y, sample_weight=None, target_stage=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            X_arr = X
        else:
            X_arr = np.asarray(X, float)
        y_arr = np.asarray(y, float)
        sw = None if sample_weight is None else np.asarray(sample_weight, float)
        cfg = self.cfg or ModelConfig()

        members = [
            ("HistGBDT", HistGradientBoostingRegressor(**{**cfg.hgb_params(), "random_state": self.random_state})),
            ("ExtraTrees", make_pipeline(
                SimpleImputer(strategy="median"),
                ExtraTreesRegressor(
                    n_estimators=120, max_depth=16, min_samples_leaf=15,
                    max_features=0.7, n_jobs=1, random_state=self.random_state,
                ),
            )),
        ]
        try:
            import xgboost as xgb
            members.append(("XGBoost", xgb.XGBRegressor(
                n_estimators=350, learning_rate=0.03, max_depth=5, min_child_weight=25,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                random_state=self.random_state, n_jobs=1, verbosity=0,
            )))
            weights = np.array([0.50, 0.25, 0.25], float)
        except ImportError:
            weights = np.array([0.65, 0.35], float)

        self.estimators_ = []
        self.model_names_ = []
        for nm, m in members:
            if sw is None:
                m.fit(X_arr, y_arr)
            elif nm == "ExtraTrees":
                m.fit(X_arr, y_arr, extratreesregressor__sample_weight=sw)
            else:
                m.fit(X_arr, y_arr, sample_weight=sw)
            self.estimators_.append(m)
            self.model_names_.append(nm)
        self.meta_weights_ = weights
        return self

    def predict(self, X) -> np.ndarray:
        P = np.column_stack([m.predict(X) for m in self.estimators_])
        return P @ self.meta_weights_

    def weights_dict(self) -> dict[str, float]:
        return {n: round(float(w), 4) for n, w in zip(self.model_names_, self.meta_weights_)}
