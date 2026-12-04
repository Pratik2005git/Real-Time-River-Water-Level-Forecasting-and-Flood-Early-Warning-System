#!/usr/bin/env python3
"""
Causal feature engineering.

Every feature at time t is a function of observations with timestamp <= t (trailing windows,
positive shifts, forward-fill only). tests/test_features_causal.py and the leakage audit verify this by
perturbing all data after t and checking that the features at t do not change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (1, 3, 6, 12, 24)
API_WINDOW_H = 336      # antecedent-precipitation kernel length (14 days), identical in training and inference
API_HALF_LIFE_H = 48.0
MIN_HISTORY_H = API_WINDOW_H  # inference needs at least this many trailing hours

_API_KERNEL = 0.5 ** (np.arange(API_WINDOW_H) / API_HALF_LIFE_H)


def _antecedent_index(rain: pd.Series) -> pd.Series:
    """Exponentially-weighted trailing rainfall (mm) over a fixed 14-day window (exact, finite kernel)."""
    vals = rain.fillna(0.0).to_numpy()
    out = np.convolve(vals, _API_KERNEL)[: len(vals)]
    out[: API_WINDOW_H - 1] = np.nan                     # not enough history yet
    return pd.Series(out, index=rain.index)


def build_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features that need no fitted parameters. Returns a DataFrame indexed like df."""
    X = pd.DataFrame(index=df.index)
    g = df["gue_h"]
    X["gue_h"] = g
    for l in (1, 2, 3, 6, 12):
        X[f"gue_dh_{l}h"] = g - g.shift(l)
    X["gue_roll_std_6h"] = g.rolling(6).std()
    X["gue_roll_max_24h"] = g.rolling(24).max() - g
    X["gue_q"] = df["gue_q"]
    X["gue_dq_6h"] = df["gue_q"] - df["gue_q"].shift(6)
    # rainfall (basin mean of STS + UKI)
    r = df["rain_mm"]
    for w in (3, 6, 12, 24):
        X[f"rain_sum_{w}h"] = r.rolling(w, min_periods=w).sum()
    # upstream gauges
    for k in ("hea", "hop", "cal"):
        h = df[f"{k}_h"]
        X[f"{k}_h"] = h
        for l in (1, 3, 6):
            X[f"{k}_dh_{l}h"] = h - h.shift(l)
    X["hea_q"] = df["hea_q"]
    X["hop_q"] = df["hop_q"]
    X["hea_dq_3h"] = df["hea_q"] - df["hea_q"].shift(3)
    # antecedent wetness proxies (no soil-moisture sensor exists in the data package)
    X["rain_sum_72h"] = r.rolling(72, min_periods=72).sum()
    X["rain_sum_168h"] = r.rolling(168, min_periods=168).sum()
    X["rain_api_14d"] = _antecedent_index(r)
    X["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    X["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
    return X


# Ablation ladder (RQ1..RQ6). Feature names refer to build_base_features() columns + physics columns.
STAGE_ONLY = ["gue_h", "gue_dh_1h", "gue_dh_2h", "gue_dh_3h", "gue_dh_6h", "gue_dh_12h",
              "gue_roll_std_6h", "gue_roll_max_24h", "gue_q", "gue_dq_6h", "month_sin", "month_cos"]
RAIN = ["rain_sum_3h", "rain_sum_6h", "rain_sum_12h", "rain_sum_24h"]
UPSTREAM = ["hea_h", "hea_dh_1h", "hea_dh_3h", "hea_dh_6h", "hop_h", "hop_dh_1h", "hop_dh_3h", "hop_dh_6h",
            "cal_h", "cal_dh_1h", "cal_dh_3h", "cal_dh_6h", "hea_q", "hop_q", "hea_dq_3h"]
ANTECEDENT = ["rain_sum_72h", "rain_sum_168h", "rain_api_14d"]
PHYSICS = ["phys_dh", "phys_q_hat_ratio"]

FEATURE_SETS = {
    "M1_Stage_Only": STAGE_ONLY,
    "M2_Stage_Plus_Rain": STAGE_ONLY + RAIN,
    "M3_Stage_Rain_Upstream": STAGE_ONLY + RAIN + UPSTREAM,
    "M4_Stage_Rain_Upstream_Antecedent": STAGE_ONLY + RAIN + UPSTREAM + ANTECEDENT,
    "M5_Full_Physics_Informed": STAGE_ONLY + RAIN + UPSTREAM + ANTECEDENT + PHYSICS,
}


def add_physics_features(X: pd.DataFrame, df: pd.DataFrame, phys_model, horizon: int) -> pd.DataFrame:
    """Append physics-derived features for the given horizon (uses data <= t only)."""
    X = X.copy()
    stage_hat = phys_model.forecast_stage(df["hea_q"].to_numpy(), df["gue_q"].to_numpy(), df["gue_h"].to_numpy(), horizon)
    X["phys_dh"] = stage_hat - df["gue_h"].to_numpy()
    p = phys_model.params
    mod_now = p.alpha * _route_now(df, p) + p.beta
    X["phys_q_hat_ratio"] = (df["gue_q"].to_numpy() / np.maximum(mod_now, 1.0))
    return X


def _route_now(df, p) -> np.ndarray:
    from src.hydrology.routing import muskingum_route, _ffill
    hea = _ffill(df["hea_q"].to_numpy())
    I = np.roll(hea, p.tau_h); I[: p.tau_h] = hea[0]
    return muskingum_route(I, p.K_h, p.x)


def make_target(df: pd.DataFrame, horizon: int) -> pd.Series:
    """Future stage change (ft): h_raw(t+horizon) - h(t). NaN where the future observation is missing."""
    return df["gue_h_raw"].shift(-horizon) - df["gue_h"]
