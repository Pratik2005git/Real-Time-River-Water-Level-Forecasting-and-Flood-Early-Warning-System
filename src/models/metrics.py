#!/usr/bin/env python3
"""Forecast verification metrics (all computed from arrays of observations and predictions)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def rmse(e) -> float:
    e = np.asarray(e, float)
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan")


def mae(e) -> float:
    e = np.asarray(e, float)
    return float(np.mean(np.abs(e))) if len(e) else float("nan")


def kge(obs, sim) -> float:
    """Kling-Gupta efficiency (Gupta et al., 2009)."""
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    if len(obs) < 3 or np.std(obs) == 0 or np.std(sim) == 0:
        return float("nan")
    r = np.corrcoef(obs, sim)[0, 1]
    return float(1 - np.sqrt((r - 1) ** 2 + (np.std(sim) / np.std(obs) - 1) ** 2 + (np.mean(sim) / np.mean(obs) - 1) ** 2))


def pss(err_model, err_ref) -> float:
    """RMSE-based skill score relative to a reference (persistence): 1 - RMSE_model / RMSE_ref."""
    r = rmse(err_ref)
    return float(1 - rmse(err_model) / r) if r and np.isfinite(r) else float("nan")


def contingency(obs, pred, threshold: float) -> dict:
    o, p = np.asarray(obs) >= threshold, np.asarray(pred) >= threshold
    tp, fp, fn = int(np.sum(o & p)), int(np.sum(~o & p)), int(np.sum(o & ~p))
    pod = tp / (tp + fn) if (tp + fn) else float("nan")
    far = fp / (tp + fp) if (tp + fp) else 0.0
    csi = tp / (tp + fp + fn) if (tp + fp + fn) else float("nan")
    return {"POD_Recall": pod, "FAR": far, "CSI": csi, "hits": tp, "false_alarms": fp, "misses": fn}


def diebold_mariano(e1, e2, h: int) -> tuple[float, float]:
    """DM test on squared-error loss differential, Newey-West HAC variance (lag h-1), Harvey-Leybourne-Newbold
    small-sample correction. Negative statistic => model 1 has lower loss than model 2."""
    d = np.asarray(e1, float) ** 2 - np.asarray(e2, float) ** 2
    n = len(d)
    if n < 10 or np.allclose(d, 0):
        return float("nan"), float("nan")
    dbar = d.mean()
    dc = d - dbar
    lag = max(h - 1, 0)
    gamma0 = np.dot(dc, dc) / n
    var = gamma0
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        var += 2 * w * np.dot(dc[k:], dc[:-k]) / n
    var = max(var / n, 1e-18)
    dm = dbar / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_c = dm * hln
    p = 2 * stats.t.sf(abs(dm_c), df=n - 1)
    return float(dm_c), float(p)


def block_bootstrap_ci(obs, pred, ref_pred, block: int = 72, n_boot: int = 300, seed: int = 0) -> dict:
    """Moving-block bootstrap 95% CIs for RMSE, PSS vs reference, KGE."""
    obs, pred, ref = (np.asarray(a, float) for a in (obs, pred, ref_pred))
    n = len(obs)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    rm, ps, kg = [], [], []
    for _ in range(n_boot):
        starts = rng.integers(0, max(n - block, 1), nb)
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]
        o, p, r = obs[idx], pred[idx], ref[idx]
        rm.append(rmse(o - p)); ps.append(pss(o - p, o - r)); kg.append(kge(o, p))
    q = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    return {"RMSE_ft": q(rm), "PSS_Skill": q(ps), "KGE": q(kg), "block_hours": block, "n_boot": n_boot}


def regime_masks(obs_target) -> dict:
    o = np.asarray(obs_target, float)
    return {"Overall": np.ones(len(o), bool), "High_Water_ge_15ft": o >= 15.0, "Flood_Stages_ge_29ft": o >= 29.0}


def regression_by_regime(obs, pred, ref_pred) -> dict:
    out = {}
    for name, m in regime_masks(obs).items():
        e, er = obs[m] - pred[m], obs[m] - ref_pred[m]
        out[name] = {"n": int(m.sum()), "MAE_ft": mae(e), "RMSE_ft": rmse(e), "bias_ft": float(np.mean(e)) if m.any() else float("nan"),
                     "PSS_Skill": pss(e, er), "KGE": kge(obs[m], pred[m]) if name == "Overall" else None}
    return out


def episodes(series, threshold: float, min_gap_h: int = 48):
    """Split a (time-indexed) stage series into flood episodes: runs >= threshold separated by > min_gap_h hours.
    Returns list of dicts (start, end, crest_time, crest_value, hours_above)."""
    s = series.dropna()
    above = s[s >= threshold]
    out = []
    if above.empty:
        return out
    t = above.index
    start = prev = t[0]
    for ts in t[1:]:
        if (ts - prev) > np.timedelta64(min_gap_h, "h"):
            seg = above[start:prev]
            out.append({"start": start, "end": prev, "crest_time": seg.idxmax(), "crest_value": float(seg.max()), "hours_above": int(len(seg))})
            start = ts
        prev = ts
    seg = above[start:prev]
    out.append({"start": start, "end": prev, "crest_time": seg.idxmax(), "crest_value": float(seg.max()), "hours_above": int(len(seg))})
    return out
