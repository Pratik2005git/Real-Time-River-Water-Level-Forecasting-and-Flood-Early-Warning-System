#!/usr/bin/env python3
"""
Causal horizon-weighted blending of HydroAudit Hybrid and official CNRFC RIOC1 forecasts.

Motivation from the 1,015-cycle CNRFC RIOC1 benchmark (reports/nws_comparison_report.json):
  * HydroAudit Hybrid beats CNRFC significantly at +1h, +3h, and +6h (short-range gauge dynamics).
  * CNRFC RIOC1 beats HydroAudit at +12h (>=15 ft) and +24h because CNRFC incorporates QPF rainfall forecasts.

This module computes a strictly causal expanding-window convex blend:
    y_blend(t, h) = w_h(t) * y_hybrid(t, h) + (1 - w_h(t)) * y_nws(t, h),   w_h(t) in [0, 1]
where w_h(t) is fitted ONLY on past cycles whose target valid_time_utc <= t (zero look-ahead leakage).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import BASE_DIR
from src.models import metrics as M


def fit_convex_weight(obs: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    """Closed-form weight w in [0, 1] minimizing ||obs - (w*pred_a + (1-w)*pred_b)||^2."""
    obs = np.asarray(obs, float)
    a = np.asarray(pred_a, float)
    b = np.asarray(pred_b, float)
    diff = a - b
    denom = float(np.dot(diff, diff))
    if denom < 1e-12:
        return 0.5
    w = float(np.dot(obs - b, diff) / denom)
    return float(np.clip(w, 0.0, 1.0))


def causal_expanding_blend(pairs: pd.DataFrame, min_warmup: int = 30) -> tuple[pd.DataFrame, dict]:
    """Evaluate causal expanding-window convex blending on paired (Hybrid, NWS, Obs) rows."""
    out_rows = []
    summary = {"method": "causal_expanding_convex_blend", "min_warmup_cycles": min_warmup, "by_horizon": {}}

    for h, g in pairs.groupby("h"):
        g = g.sort_values("issue_time_utc").reset_index(drop=True)
        preds = np.full(len(g), np.nan)
        weights = np.full(len(g), np.nan)
        for i in range(len(g)):
            t_issue = g.loc[i, "issue_time_utc"]
            past = g.iloc[:i]
            past = past[past["valid_time_utc"] <= t_issue]
            if len(past) < min_warmup:
                # Before warmup completes, default to domain prior: trust Hybrid at <=6h, 50/50 at 12h, NWS at 24h
                w = 1.0 if h <= 6 else (0.5 if h == 12 else 0.0)
            else:
                w = fit_convex_weight(past["obs"].to_numpy(), past["ours"].to_numpy(), past["nws"].to_numpy())
            weights[i] = w
            preds[i] = w * g.loc[i, "ours"] + (1.0 - w) * g.loc[i, "nws"]
        g["blend_weight_hybrid"] = weights
        g["blend"] = preds
        out_rows.append(g)

        # Score post-warmup cycles only so every evaluated point uses a learned causal weight
        ev = g.iloc[min_warmup:].copy() if len(g) > min_warmup else g.copy()
        hr = {
            "n_eval": int(len(ev)),
            "mean_weight_hybrid": float(ev["blend_weight_hybrid"].mean()),
            "final_weight_hybrid": float(ev["blend_weight_hybrid"].iloc[-1]),
        }
        for reg, m in (("all", np.ones(len(ev), bool)), ("obs_ge15", (ev["obs"] >= 15).to_numpy()), ("obs_ge29", (ev["obs"] >= 29).to_numpy())):
            if m.sum() == 0:
                continue
            e = {k: (ev["obs"] - ev[k]).to_numpy()[m] for k in ("ours", "nws", "blend", "persistence")}
            hr[reg] = {
                "n": int(m.sum()),
                "rmse_hybrid": M.rmse(e["ours"]),
                "rmse_nws": M.rmse(e["nws"]),
                "rmse_blend": M.rmse(e["blend"]),
                "rmse_persistence": M.rmse(e["persistence"]),
            }
            if m.sum() >= 20:
                dm_h, p_h = M.diebold_mariano(e["blend"], e["ours"], max(int(h) // 6, 1))
                dm_n, p_n = M.diebold_mariano(e["blend"], e["nws"], max(int(h) // 6, 1))
                hr[reg]["dm_blend_vs_hybrid_p"] = float(p_h)
                hr[reg]["dm_blend_vs_nws_p"] = float(p_n)
        summary["by_horizon"][f"h_{int(h)}h"] = hr

    return pd.concat(out_rows, ignore_index=True), summary


def run_blend_evaluation(
    folder: Path | str | None = None,
    out_path: Path | str | None = None,
    rating_curve_period: str = "train",
) -> dict:
    """Run causal Hybrid + CNRFC RIOC1 blend evaluation and save reports/nws_blend_evaluation.json.

    `rating_curve_period` defaults to "train" (<= 2023-09-30) to avoid look-ahead leakage when
    converting CNRFC QINE discharge to stage; pass "test" only for rating-shift sensitivity audits.
    """
    from src.data.loader import build_hourly_dataset
    from src.early_warning import nws_comparison as NC

    src_dir = Path(folder) if folder else (BASE_DIR / "data" / "raw" / "cnrfc_deterministic")
    nws = NC.load_archive(src_dir, point=NC.USGS_11467000_CNRFC_POINT, param="QINE")
    df = build_hourly_dataset()
    if rating_curve_period == "train":
        rc_slice = df.loc[:"2023-09-30 23:00"]
    elif rating_curve_period == "test":
        rc_slice = df.loc["2024-10-01":]
    else:
        raise ValueError(f"rating_curve_period must be 'train' or 'test', got {rating_curve_period!r}")
    rc = NC.fit_empirical_rating_curve(rc_slice["gue_q"], rc_slice["gue_h_raw"])
    nws["stage_ft"] = NC.apply_rating_curve(rc, nws["q_cfs"])

    ours = {}
    for h in NC.HORIZONS:
        d = pd.read_csv(BASE_DIR / "reports" / "predictions" / f"test_predictions_h{h}.csv")
        tcol = [c for c in d.columns if "issue" in c.lower() or "time" in c.lower()][0]
        d[tcol] = pd.to_datetime(d[tcol])
        ours[h] = d.set_index(tcol)

    pairs = NC.build_pairs(nws, ours, df["gue_h_raw"])
    _, summary = causal_expanding_blend(pairs)
    summary['rating_curve_period'] = rating_curve_period
    dest = Path(out_path) if out_path else (BASE_DIR / "reports" / "nws_blend_evaluation.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
