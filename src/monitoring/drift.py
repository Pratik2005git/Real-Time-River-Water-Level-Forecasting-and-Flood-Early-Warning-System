#!/usr/bin/env python3
"""
Monitoring: input drift (PSI against training-period feature distributions), performance drift (logged forecasts vs
later observations), rating-curve drift (channel/datum shift detection), and service health (abstentions, errors, latency).

PSI thresholds (industry convention): < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 major shift.
All checks report "insufficient_data" instead of a verdict when too few samples exist.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.loader import BASE_DIR

REF_PATH = BASE_DIR / "models" / "reference_stats.json"
MIN_INPUT_SAMPLES, MIN_PERF_SAMPLES = 30, 50
PSI_MODERATE, PSI_MAJOR = 0.10, 0.25
PERF_ALERT_RATIO = 1.5
RATING_SHIFT_ALERT_FT = 0.50


def build_reference_stats(X: pd.DataFrame, n_bins: int = 10) -> dict:
    """Decile bin edges + reference bin proportions per feature, from training-period features."""
    ref = {}
    for c in X.columns:
        v = X[c].dropna().to_numpy(float)
        if len(v) < 100 or np.ptp(v) == 0:
            continue
        edges = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)[1:-1]))
        props = np.bincount(np.searchsorted(edges, v, side="right"), minlength=len(edges) + 1) / len(v)
        ref[c] = {"edges": edges.tolist(), "props": props.tolist(), "mean": float(v.mean()), "std": float(v.std()), "n": int(len(v))}
    return ref


def psi(ref: dict, values) -> float:
    v = np.asarray(values, float); v = v[np.isfinite(v)]
    edges = np.asarray(ref["edges"]); p = np.maximum(np.asarray(ref["props"]), 1e-4)
    q = np.maximum(np.bincount(np.searchsorted(edges, v, side="right"), minlength=len(edges) + 1) / len(v), 1e-4)
    return float(np.sum((q - p) * np.log(q / p)))


def input_drift(events: pd.DataFrame, ref: dict) -> dict:
    rows = [e for e in events.get("inputs", pd.Series(dtype=object)).dropna() if isinstance(e, dict)]
    if len(rows) < MIN_INPUT_SAMPLES:
        return {"status": "insufficient_data", "n": len(rows), "needed": MIN_INPUT_SAMPLES}
    df = pd.DataFrame(rows)
    out = {}
    for c, r in ref.items():
        if c in df and df[c].notna().sum() >= MIN_INPUT_SAMPLES:
            out[c] = psi(r, df[c])
    worst = sorted(out.items(), key=lambda kv: -kv[1])[:5]
    status = "major_shift" if any(v > PSI_MAJOR for v in out.values()) else ("moderate_shift" if any(v > PSI_MODERATE for v in out.values()) else "stable")
    return {"status": status, "n": len(rows), "features_checked": len(out), "top_psi": dict(worst), "thresholds": {"moderate": PSI_MODERATE, "major": PSI_MAJOR}}


def performance_drift(events: pd.DataFrame, obs_stage: pd.Series, reference_rmse: dict) -> dict:
    """Join logged OK forecasts with observed stage at target time; compare rolling RMSE with the validation RMSE."""
    rows = []
    for _, e in events.iterrows():
        if e.get("status") != "OK" or not isinstance(e.get("forecasts"), list):
            continue
        for f in e["forecasts"]:
            t = pd.Timestamp(f["target_time_utc"])
            if t in obs_stage.index and np.isfinite(obs_stage[t]):
                rows.append({"h": int(f["horizon_h"]), "err": float(obs_stage[t] - f["stage_ft"]), "in_interval": bool(f["lower_ft"] <= obs_stage[t] <= f["upper_ft"])})
    if not rows:
        return {"status": "insufficient_data", "n": 0, "needed": MIN_PERF_SAMPLES}
    R = pd.DataFrame(rows); out = {"horizons": {}}; alert = False; enough = False
    for h, g in R.groupby("h"):
        if len(g) < MIN_PERF_SAMPLES:
            out["horizons"][int(h)] = {"n": int(len(g)), "status": "insufficient_data"}; continue
        enough = True
        rm = float(np.sqrt(np.mean(g.err ** 2))); ref = reference_rmse.get(int(h)); ratio = rm / ref if ref else None
        bad = ratio is not None and ratio > PERF_ALERT_RATIO; alert |= bad
        out["horizons"][int(h)] = {"n": int(len(g)), "rmse_ft": rm, "reference_rmse_ft": ref, "ratio": ratio, "coverage": float(g.in_interval.mean()), "status": "ALERT" if bad else "ok"}
    out["status"] = "insufficient_data" if not enough else ("ALERT" if alert else "ok")
    return out


def rating_curve_drift(df: pd.DataFrame, train_end: str = "2023-09-30", recent_start: str = "2024-10-01",
                       alert_ft: float = RATING_SHIFT_ALERT_FT) -> dict:
    """Detect channel/rating-curve shift by comparing training-fitted Q->H curve against recent observed (Q, H)."""
    from src.early_warning.nws_comparison import apply_rating_curve, fit_empirical_rating_curve
    h_col = "gue_h_raw" if "gue_h_raw" in df.columns else "gue_h"
    if "gue_q" not in df.columns or h_col not in df.columns:
        return {"status": "insufficient_data"}
    tr = df.loc[:train_end, ["gue_q", h_col]].dropna()
    rec = df.loc[recent_start:, ["gue_q", h_col]].dropna()
    if len(tr) < 100 or len(rec) < 100:
        return {"status": "insufficient_data", "n_train": int(len(tr)), "n_recent": int(len(rec))}
    rc = fit_empirical_rating_curve(tr["gue_q"], tr[h_col])
    err = rec[h_col].to_numpy(float) - apply_rating_curve(rc, rec["gue_q"])
    hi = rec[h_col].to_numpy(float) >= 29.0
    bias_all = float(np.mean(err)); rmse_all = float(np.sqrt(np.mean(err ** 2)))
    bias_hi = float(np.mean(err[hi])) if hi.sum() >= 10 else None
    rmse_hi = float(np.sqrt(np.mean(err[hi] ** 2))) if hi.sum() >= 10 else None
    shifted = abs(bias_all) > alert_ft or (bias_hi is not None and abs(bias_hi) > alert_ft)
    return {
        "status": "SHIFT" if shifted else "stable",
        "n_recent": int(len(rec)),
        "mean_shift_all_ft": bias_all,
        "rmse_all_ft": rmse_all,
        "n_flood_ge29ft": int(hi.sum()),
        "mean_shift_ge29ft": bias_hi,
        "rmse_ge29ft": rmse_hi,
        "alert_threshold_ft": alert_ft,
    }


def service_health(events: pd.DataFrame) -> dict:
    if events.empty:
        return {"status": "no_requests", "n": 0}
    st = events.get("status", pd.Series(dtype=str)).value_counts().to_dict()
    n = int(len(events)); lat = events.get("latency_ms", pd.Series(dtype=float)).dropna()
    reasons = events.loc[events.get("status") == "ABSTAIN", "reason"].value_counts().head(5).to_dict() if "reason" in events else {}
    degraded = int((events.get("mode", pd.Series(dtype=str)).astype(str).str.startswith("DEGRADED")).sum())
    return {"status": "ok", "n": n, "by_status": st, "abstain_rate": st.get("ABSTAIN", 0) / n, "error_rate": (st.get("ERROR", 0) + st.get("REJECTED", 0)) / n,
            "degraded_mode_requests": degraded, "latency_ms_p50": float(lat.quantile(.5)) if len(lat) else None, "latency_ms_p95": float(lat.quantile(.95)) if len(lat) else None,
            "top_abstain_reasons": reasons}


def monitoring_report(events: pd.DataFrame, obs_stage: pd.Series | None = None,
                      obs_df: pd.DataFrame | None = None) -> dict:
    ref = json.loads(REF_PATH.read_text()) if REF_PATH.exists() else {}
    summ_path = BASE_DIR / "reports" / "model_validation_summary.json"
    ref_rmse = {}
    if summ_path.exists():
        S = json.loads(summ_path.read_text())
        for hk, v in S["horizons"].items():
            ref_rmse[int(hk.split("_")[1][:-1])] = v["models"]["10_HydroAudit_Hybrid"]["regression_by_regime"]["Overall"]["RMSE_ft"]
    rep = {
        "service": service_health(events),
        "input_drift": input_drift(events, ref) if ref else {"status": "no_reference_stats"},
        "performance": performance_drift(events, obs_stage, ref_rmse) if obs_stage is not None else {"status": "no_observations_supplied"},
        "rating_curve_drift": rating_curve_drift(obs_df) if obs_df is not None else {"status": "no_observations_supplied"},
    }
    alerts = []
    if rep["input_drift"].get("status") == "major_shift": alerts.append("input distribution has shifted (PSI > 0.25)")
    if rep["performance"].get("status") == "ALERT": alerts.append("forecast RMSE exceeds 1.5x validation RMSE")
    advisories = []
    if rep["rating_curve_drift"].get("status") == "SHIFT":
        sh = rep["rating_curve_drift"].get("mean_shift_ge29ft") or rep["rating_curve_drift"].get("mean_shift_all_ft") or 0.0
        advisories.append(f"USGS rating-curve shift ({sh:+.2f} ft at >=29 ft vs 2018-2023 training period; physical channel/rating shift)")
    s = rep["service"]
    if s.get("n", 0) >= 20 and s.get("abstain_rate", 0) > 0.2: alerts.append("abstention rate above 20%")
    if s.get("n", 0) >= 20 and s.get("error_rate", 0) > 0.05: alerts.append("error/reject rate above 5%")
    rep["alerts"] = alerts
    rep["advisories"] = advisories
    return rep


def init_reference() -> dict:
    """(Re)build models/reference_stats.json from the training period without retraining the models."""
    from src.data.features import FEATURE_SETS, add_physics_features, build_base_features
    from src.data.loader import build_hourly_dataset
    from src.hydrology.routing import PhysicalRoutingModel
    from src.models import train_and_evaluate as T
    df = build_hourly_dataset()
    ph = PhysicalRoutingModel.load(BASE_DIR / "models" / "physical_model.json")
    X = add_physics_features(build_base_features(df), df, ph, 6)[FEATURE_SETS["M5_Full_Physics_Informed"]]
    ref = build_reference_stats(X[df.index <= T.TRAIN_END])
    REF_PATH.write_text(json.dumps(ref))
    return ref


def run_monitor() -> dict:
    """CLI helper: logged requests + observed stage/discharge -> reports/monitoring_report.json (+ optional webhook alerts)."""
    from src.data.loader import build_hourly_dataset
    from src.monitoring.alerts import dispatch_alerts
    from src.monitoring.request_log import read_events
    df = build_hourly_dataset()
    rep = monitoring_report(read_events(), df["gue_h_raw"], obs_df=df)
    rep["alert_delivery"] = dispatch_alerts(rep)
    out = BASE_DIR / "reports" / "monitoring_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    return rep
