#!/usr/bin/env python3
"""
Scorer: one transparent number (0-100) plus its components for any set of forecasts.

POINT-FORECAST SCORE (used as the objective of the improvement loop; no interval/calibration terms):
    skill_flood   0.35   RMSE skill vs persistence, observed stage >= 29 ft      (clipped to 0..1)
    skill_high    0.25   RMSE skill vs persistence, observed stage >= 15 ft
    skill_all     0.10   RMSE skill vs persistence, all hours
    detect_csi32  0.15   Critical Success Index for the 32 ft minor-flood threshold
    peak          0.15   crest accuracy: 1 - min(1, |forecast - observed at the crest hour| / 5 ft), mean over episodes
Components that cannot be computed (e.g. no flood in the data) are dropped and the remaining weights are renormalised.
Horizon weights: +6h, +12h, +24h equal.

FULL SCORECARD (reported at the end, never optimised): 0.70 point score + 0.15 interval calibration
(1 - min(1, |coverage - 0.90| / 0.10) for overall and flood-regime, ACI) + 0.15 audit gates (PASS = 1, WARN = 0.5, FAIL = 0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import metrics as M

WEIGHTS = {"skill_flood": 0.35, "skill_high": 0.25, "skill_all": 0.10, "detect_csi32": 0.15, "peak": 0.15}
HORIZON_WEIGHTS = {6: 1 / 3, 12: 1 / 3, 24: 1 / 3}
MIN_N_SKILL, MIN_EVENTS_CSI = 10, 5


def _skill(obs, pred, ref, mask):
    if mask.sum() < MIN_N_SKILL:
        return np.nan
    rr = M.rmse((obs - ref)[mask])
    return float(np.clip(1 - M.rmse((obs - pred)[mask]) / rr, 0, 1)) if rr > 0 else np.nan


def components(obs, pred, ref, target_times) -> dict:
    obs, pred, ref = (np.asarray(a, float) for a in (obs, pred, ref))
    ok = np.isfinite(obs) & np.isfinite(pred) & np.isfinite(ref)
    obs, pred, ref, tt = obs[ok], pred[ok], ref[ok], pd.DatetimeIndex(target_times)[ok]
    c = {"skill_flood": _skill(obs, pred, ref, obs >= 29), "skill_high": _skill(obs, pred, ref, obs >= 15),
         "skill_all": _skill(obs, pred, ref, np.ones(len(obs), bool))}
    c["detect_csi32"] = M.contingency(obs, pred, 32.0)["CSI"] if (obs >= 32).sum() >= MIN_EVENTS_CSI else np.nan
    s_obs, s_pred = pd.Series(obs, index=tt).sort_index(), pd.Series(pred, index=tt).sort_index()
    s_obs = s_obs[~s_obs.index.duplicated()]; s_pred = s_pred[~s_pred.index.duplicated()]
    eps = M.episodes(s_obs, 29.0)
    errs = [abs(s_pred.get(e["crest_time"], np.nan) - e["crest_value"]) for e in eps]
    errs = [e for e in errs if np.isfinite(e)]
    c["peak"] = float(np.mean([1 - min(1.0, e / 5.0) for e in errs])) if errs else np.nan
    return c


def composite(comp: dict, weights: dict = WEIGHTS) -> float:
    items = [(weights[k], v) for k, v in comp.items() if k in weights and v is not None and np.isfinite(v)]
    return float(100 * sum(w * v for w, v in items) / sum(w for w, _ in items)) if items else float("nan")


def horizon_composite(by_h: dict) -> float:
    vals = [(HORIZON_WEIGHTS[h], composite(c)) for h, c in by_h.items() if h in HORIZON_WEIGHTS and np.isfinite(composite(c))]
    return float(sum(w * v for w, v in vals) / sum(w for w, _ in vals)) if vals else float("nan")


def calibration_component(cov: float | None) -> float:
    return float("nan") if cov is None or not np.isfinite(cov) else float(1 - min(1.0, abs(cov - 0.90) / 0.10))


def full_scorecard(point_score: float, aci_cov: dict, gates: list) -> dict:
    """aci_cov: {'overall': [..per horizon..], 'flood': [..]}; gates: list of gate dicts with 'status'."""
    cal = [calibration_component(v) for k in ("overall", "flood") for v in aci_cov.get(k, [])]
    cal = [v for v in cal if np.isfinite(v)]
    cal_score = 100 * float(np.mean(cal)) if cal else float("nan")
    gate_score = 100 * float(np.mean([{"PASS": 1.0, "WARN": 0.5, "FAIL": 0.0}[g["status"]] for g in gates])) if gates else float("nan")
    total = 0.70 * point_score + 0.15 * cal_score + 0.15 * gate_score
    return {"point_forecast_score": point_score, "interval_calibration_score": cal_score, "audit_gate_score": gate_score, "overall_score": total,
            "formula": "0.70*point + 0.15*calibration + 0.15*gates"}
