#!/usr/bin/env python3
"""Operational inference: load saved artifacts and issue forecasts from an hourly observation history."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.features import (FEATURE_SETS, HORIZONS, MIN_HISTORY_H, add_physics_features, build_base_features)
from src.data.loader import BASE_DIR
from src.data.qpf import QPF_COLS
from src.hydrology.routing import PhysicalRoutingModel
from src.models.conformal import ConformalizedQuantileRegression, MondrianConformal, OnlineACIState

MODEL_DIR = BASE_DIR / "models"
REQUIRED = ["gue_h", "gue_q", "hea_h", "hea_q", "hop_h", "hop_q", "cal_h", "rain_mm"]
STAGE_THRESHOLDS = (("MAJOR", 40.0), ("MODERATE", 35.0), ("MINOR", 32.0), ("ACTION", 29.0))   # legacy/GUEC1 thresholds kept for backward compatibility
RIOC1_THRESHOLDS = (("MINOR", 34.0), ("ACTION", 31.0))                                        # official CNRFC thresholds for USGS 11467000 (Hacienda Bridge / RIOC1)
TRAIN_MAX_STAGE_FT = 47.38                                                                    # historical training max (2019-02-28); tree models cannot extrapolate above this
MAX_STALENESS_H = 3
MAX_STAGE_RATE_FT_H = 5.0                                                                     # physical rate-of-rise spike guard (ft/h)
MIN_VALID_STAGE_FT, MAX_VALID_STAGE_FT = -2.0, 65.0


def nws_category(stage: float) -> str:
    """Legacy/GUEC1 flood category (29/32/35/40 ft)."""
    for name, t in STAGE_THRESHOLDS:
        if stage >= t:
            return name
    return "NONE"


def rioc1_category(stage: float) -> str:
    """Official CNRFC RIOC1 (USGS 11467000, Hacienda Bridge) flood category (Action 31.0 ft, Minor 34.0 ft)."""
    for name, t in RIOC1_THRESHOLDS:
        if stage >= t:
            return name
    return "NONE"


def check_ood_stage(current_stage_ft: float, predicted_stage_ft: float | None = None,
                    train_max_ft: float = TRAIN_MAX_STAGE_FT) -> bool:
    """True when current or predicted stage exceeds the training-period maximum (tree extrapolation regime)."""
    if current_stage_ft > train_max_ft:
        return True
    if predicted_stage_ft is not None and predicted_stage_ft > train_max_ft:
        return True
    return False


def detect_sensor_anomalies(
    df: pd.DataFrame,
    max_rate_ft_h: float = MAX_STAGE_RATE_FT_H,
    min_stage_ft: float = MIN_VALID_STAGE_FT,
    max_stage_ft: float = MAX_VALID_STAGE_FT,
) -> dict:
    """Causal sensor-spike & bounds detector at issue time (last row vs previous valid row).

    Returns {'target_anomaly': str | None, 'upstream_anomalies': list[str], 'quarantined_columns': list[str]}.
    """
    out = {"target_anomaly": None, "upstream_anomalies": [], "quarantined_columns": []}
    if len(df) < 2:
        return out
    for col in ("gue_h", "hea_h", "hop_h", "cal_h"):
        if col not in df.columns:
            continue
        cur = df[col].iloc[-1]
        if not np.isfinite(cur):
            continue
        reason = None
        if cur < min_stage_ft or cur > max_stage_ft:
            reason = f"{col}={cur:.2f} ft outside physical bounds [{min_stage_ft}, {max_stage_ft}]"
        else:
            prev = df[col].iloc[-2]
            if np.isfinite(prev) and abs(cur - prev) > max_rate_ft_h:
                reason = f"{col} jumped {cur - prev:+.2f} ft in 1h (limit {max_rate_ft_h:.1f} ft/h)"
        if reason:
            if col == "gue_h":
                out["target_anomaly"] = reason
            else:
                out["upstream_anomalies"].append(reason)
                out["quarantined_columns"].append(col)
    return out


class ForecastService:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.dir = Path(model_dir)
        self.available = (self.dir / "physical_model.json").exists() and all((self.dir / f"hybrid_h{h}.joblib").exists() for h in HORIZONS)
        if not self.available:
            return
        self.phys = PhysicalRoutingModel.load(self.dir / "physical_model.json")
        self.hybrid = {h: joblib.load(self.dir / f"hybrid_h{h}.joblib") for h in HORIZONS}
        self.fallback = {h: joblib.load(self.dir / f"fallback_stage_rain_h{h}.joblib") for h in HORIZONS}
        self.conf = {h: MondrianConformal.from_dict(json.loads((self.dir / f"conformal_h{h}.json").read_text())) for h in HORIZONS}
        self.conf_fallback = {
            h: MondrianConformal.from_dict(json.loads((self.dir / f"conformal_fallback_h{h}.json").read_text()))
            for h in HORIZONS if (self.dir / f"conformal_fallback_h{h}.json").exists()
        }
        # Optional asymmetric CQR quantile models & calibration tables (horizon-selective: +1h..+12h)
        self.q_lo = {h: joblib.load(self.dir / f"quantile_lo_h{h}.joblib") for h in HORIZONS if (self.dir / f"quantile_lo_h{h}.joblib").exists()}
        self.q_hi = {h: joblib.load(self.dir / f"quantile_hi_h{h}.joblib") for h in HORIZONS if (self.dir / f"quantile_hi_h{h}.joblib").exists()}
        self.cqr = {
            h: ConformalizedQuantileRegression.from_dict(json.loads((self.dir / f"conformal_cqr_h{h}.json").read_text()))
            for h in HORIZONS
            if h in self.q_lo and h in self.q_hi and (self.dir / f"conformal_cqr_h{h}.json").exists()
        }
        self.version = hashlib.sha256(b"".join((self.dir / f"hybrid_h{h}.joblib").read_bytes() for h in HORIZONS)).hexdigest()[:16]

    def _model_expects_qpf(self, h: int) -> list[str] | None:
        """Return the ordered feature list if hybrid[h] was trained with QPF_COLS, else None."""
        names = getattr(self.hybrid[h], "feature_names_in_", None)
        if names is None:
            return None
        name_list = [str(c) for c in names]
        return name_list if any(c in name_list for c in QPF_COLS) else None

    def issue(self, hist: pd.DataFrame, now: pd.Timestamp | None = None, horizons=HORIZONS, alpha: float = 0.10,
              aci_state: OnlineACIState | None = None) -> dict:
        """hist: hourly UTC-indexed frame with REQUIRED columns (and optional QPF_COLS; NaN = missing), most recent row = issue time."""
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}")
        if not self.available:
            return {"status": "ABSTAIN", "reason": "model artifacts not found; run `python run_pipeline.py train`"}
        hist = hist.sort_index().apply(pd.to_numeric, errors="coerce")     # None / strings -> NaN
        t = hist.index[-1]
        if now is not None and (pd.Timestamp(now) - t) > pd.Timedelta(hours=MAX_STALENESS_H):
            return {"status": "ABSTAIN", "reason": f"latest observation {t} is more than {MAX_STALENESS_H} h old", "issue_time_utc": str(t)}
        if len(hist) < MIN_HISTORY_H:
            return {"status": "ABSTAIN", "reason": f"need >= {MIN_HISTORY_H} trailing hourly rows, got {len(hist)}", "issue_time_utc": str(t)}
        for c in REQUIRED:
            if c not in hist:
                hist = hist.assign(**{c: np.nan})
        if not np.isfinite(hist["gue_h"].iloc[-1]):        # check BEFORE any forward-fill: never forecast from a stale target value
            return {"status": "ABSTAIN", "reason": "no valid Guerneville stage at issue time", "issue_time_utc": str(t)}
        # Causal sensor-spike / physical-bounds anomaly check before feature construction
        anom = detect_sensor_anomalies(hist)
        if anom["target_anomaly"]:
            return {"status": "ABSTAIN", "reason": f"sensor anomaly at target gauge: {anom['target_anomaly']}", "issue_time_utc": str(t)}
        df = hist.copy()
        for col in anom["quarantined_columns"]:
            df.iloc[-1, df.columns.get_loc(col)] = np.nan  # quarantine spiked upstream sensor -> triggers degraded fallback
        for k in ("gue", "hea", "hop", "cal"):
            if f"{k}_h" not in anom["quarantined_columns"]:
                df[f"{k}_h"] = df[f"{k}_h"].ffill(limit=6)
        for k in ("gue", "hea", "hop"):
            df[f"{k}_q"] = df[f"{k}_q"].ffill(limit=6)
        df["rain_mm"] = df["rain_mm"].fillna(0.0)
        upstream_ok = bool(np.isfinite(df[["hea_h", "hop_h", "hea_q"]].iloc[-1]).all()) and not anom["quarantined_columns"]
        Xb = build_base_features(df)
        cur = float(df["gue_h"].iloc[-1])
        ood = check_ood_stage(cur)
        if aci_state is not None:
            obs_map = {str(ts): float(v) for ts, v in hist["gue_h"].dropna().items()}
            aci_state.update_from_observations(obs_map, str(t))
        cqr_hs = [h for h in horizons if upstream_ok and h in self.cqr]
        sym_hs = [h for h in horizons if h not in cqr_hs]
        pct = int(round((1 - alpha) * 100))
        aci_tag = "stateful ACI" if aci_state is not None else "static calibration"
        if cqr_hs and not sym_hs:
            interval_label = f"{pct}% Mondrian CQR ({aci_tag})"
        elif cqr_hs and sym_hs:
            cqr_s = ",".join(f"+{h}h" for h in cqr_hs)
            sym_s = ",".join(f"+{h}h" for h in sym_hs)
            interval_label = f"{pct}% horizon-selective conformal (CQR {cqr_s}; Mondrian symmetric {sym_s}; {aci_tag})"
        else:
            interval_label = f"{pct}% Mondrian split-conformal ({aci_tag})"
        out = {
            "status": "OK",
            "issue_time_utc": str(t),
            "current_stage_ft": cur,
            "current_category": nws_category(cur),
            "current_rioc1_category": rioc1_category(cur),
            "threshold_station": "RIOC1",
            "mode": "full_hybrid" if upstream_ok else "DEGRADED_stage_plus_rain_fallback",
            "interval_mode": "aci_stateful" if aci_state is not None else "static_calibration",
            "model_version": self.version,
            "ood_extrapolation_warning": ood,
            "sensor_anomalies": anom["upstream_anomalies"],
            "interval": interval_label,
            "forecasts": [],
            "_inputs": None,
        }
        for h in horizons:
            qpf_used = False
            if upstream_ok:
                Xp = add_physics_features(Xb, df, self.phys, h)
                x = Xp[FEATURE_SETS["M5_Full_Physics_Informed"]].iloc[[-1]].copy()
                expected_qpf_cols = self._model_expects_qpf(h)
                if expected_qpf_cols is not None:
                    qpf_age = float(hist["qpf_age_h"].iloc[-1]) if "qpf_age_h" in hist.columns and np.isfinite(hist["qpf_age_h"].iloc[-1]) else np.nan
                    qpf_stale = np.isfinite(qpf_age) and (qpf_age > 18.0 or qpf_age < 0.0)
                    for qc in QPF_COLS:
                        val = np.nan if qpf_stale else (float(hist[qc].iloc[-1]) if qc in hist.columns and np.isfinite(hist[qc].iloc[-1]) else np.nan)
                        x[qc] = val
                    x = x[expected_qpf_cols]
                    qpf_used = bool(any(np.isfinite(x[qc].iloc[0]) for qc in QPF_COLS if qc in x.columns))
                d = float(self.hybrid[h].predict(x)[0])
            else:
                x = Xb[FEATURE_SETS["M2_Stage_Plus_Rain"]].iloc[[-1]]
                d = float(self.fallback[h].predict(x)[0])
            if out["_inputs"] is None or h == 6:              # model-input vector kept for drift monitoring (stripped by the API)
                out["_inputs"] = {k: (None if not np.isfinite(v) else float(v)) for k, v in x.iloc[0].items()}
            p = cur + d
            step_ood = check_ood_stage(cur, p)
            ood = ood or step_ood
            eff_alpha = aci_state.current_alpha(h) if aci_state is not None else alpha
            if upstream_ok and h in self.cqr:
                interval_method = "mondrian_cqr_aci" if aci_state is not None else "mondrian_cqr"
                ql = cur + float(self.q_lo[h].predict(x)[0])
                qh = cur + float(self.q_hi[h].predict(x)[0])
                ql, qh = min(ql, qh), max(ql, qh)
                lo_arr, hi_arr = self.cqr[h].intervals(np.array([ql]), np.array([qh]), stage=np.array([p]), alpha=eff_alpha)
                lo, hi = min(float(lo_arr[0]), p), max(float(hi_arr[0]), p)
                if step_ood:
                    lo = p - 1.5 * (p - lo)
                    hi = p + 1.5 * (hi - p)
            else:
                interval_method = "mondrian_symmetric_aci" if aci_state is not None else "mondrian_symmetric"
                if not upstream_ok and h in self.conf_fallback:
                    hw = float(self.conf_fallback[h].half_width(np.array([p]), eff_alpha)[0])
                else:
                    hw = float(self.conf[h].half_width(np.array([p]), eff_alpha)[0]) * (1.0 if upstream_ok else 1.5)
                if step_ood:
                    hw *= 1.5
                lo, hi = p - hw, p + hw
            if aci_state is not None:
                aci_state.record_forecast(h, str(t + pd.Timedelta(hours=h)), lo, hi)
            out["forecasts"].append({
                "horizon_h": h,
                "target_time_utc": str(t + pd.Timedelta(hours=h)),
                "stage_ft": round(p, 2),
                "lower_ft": round(lo, 2),
                "upper_ft": round(hi, 2),
                "category": nws_category(p),
                "upper_bound_category": nws_category(hi),
                "rioc1_category": rioc1_category(p),
                "rioc1_upper_bound_category": rioc1_category(hi),
                "qpf_used": qpf_used,
                "interval_method": interval_method,
            })
        out["ood_extrapolation_warning"] = ood
        if ood:
            out["warning"] = (f"Stage exceeds training maximum ({TRAIN_MAX_STAGE_FT:.2f} ft); tree models cannot extrapolate. "
                              "Intervals widened 1.5x; cross-check physical routing and official CNRFC RIOC1 guidance.")
        return out
