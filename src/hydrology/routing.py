#!/usr/bin/env python3
"""
Physical component: Muskingum channel routing + empirical rating curve.

Replaces the earlier `gr4j_muskingum.py`, which (a) only implemented routing despite its name and
(b) used K=6.12 h, x=0.217, dt=1 h, which violates the Muskingum stability condition
2*K*x <= dt <= 2*K*(1-x) and produced a negative coefficient (c1 ~ -0.16).

Model (all parameters fitted on the TRAINING period only):
    inflow(t)   = Q_healdsburg(t - tau)                      [cfs]
    outflow     = Muskingum(inflow; K, x, dt=1h)             [cfs]
    Q_gue_model = alpha * outflow + beta                      (alpha>1 absorbs lateral inflow)
    stage       = h(t) + R(Q_forecast) - R(Q_observed(t))     [ft], R = isotonic rating curve
A forecast issued at t for t+h uses only data observed at or before t:
    inflow samples with index <= t are real, later ones are held at Q_healdsburg(t),
    and the model bias (observed - modelled Q at t) is added as an error correction.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict

import numpy as np
from scipy.signal import lfilter, lfilter_zi
from sklearn.isotonic import IsotonicRegression


def stable_x_max(K: float, dt: float = 1.0) -> float:
    """Largest x with non-negative Muskingum coefficients: x <= dt/(2K) and x <= 1 - dt/(2K)."""
    if K < dt / 2:
        raise ValueError("K must be >= dt/2 for a non-negative-coefficient Muskingum scheme")
    return float(min(dt / (2 * K), 1 - dt / (2 * K)))


def muskingum_coeffs(K: float, x: float, dt: float = 1.0, strict: bool = True):
    denom = 2 * K * (1 - x) + dt
    c1 = (dt - 2 * K * x) / denom
    c2 = (dt + 2 * K * x) / denom
    c3 = (2 * K * (1 - x) - dt) / denom
    if strict and min(c1, c2, c3) < -1e-12:
        raise ValueError(f"Unstable Muskingum parameters K={K}, x={x}, dt={dt}: coefficients {c1:.4f},{c2:.4f},{c3:.4f}")
    return c1, c2, c3


def muskingum_route(inflow, K: float, x: float, dt: float = 1.0) -> np.ndarray:
    """Route an inflow hydrograph (no NaNs). The filter starts at steady state (O = I[0])."""
    inflow = np.asarray(inflow, dtype=float)
    c1, c2, c3 = muskingum_coeffs(K, x, dt)
    b, a = [c1, c2], [1.0, -c3]
    out, _ = lfilter(b, a, inflow, zi=lfilter_zi(b, a) * inflow[0])
    return np.maximum(out, 0.0)


@dataclass
class PhysicalParams:
    tau_h: int
    K_h: float
    x: float
    alpha: float
    beta: float
    train_rmse_cfs: float
    train_kge_q: float
    train_start: str
    train_end: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def _kge(obs, sim) -> float:
    r = np.corrcoef(obs, sim)[0, 1]
    a = np.std(sim) / np.std(obs)
    b = np.mean(sim) / np.mean(obs)
    return float(1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2))


class PhysicalRoutingModel:
    """Healdsburg -> Guerneville Muskingum routing with a fitted rating curve."""

    def __init__(self, params: PhysicalParams | None = None, rating: IsotonicRegression | None = None):
        self.params = params
        self.rating = rating

    # ------------------------------------------------------------------ fit
    def fit(self, hea_q, gue_q, gue_h, train_start="", train_end=""):
        hea_q = np.asarray(hea_q, float); gue_q = np.asarray(gue_q, float); gue_h = np.asarray(gue_h, float)
        inflow_full = _ffill(hea_q)
        best = None
        for tau in range(0, 13):
            I = np.roll(inflow_full, tau); I[:tau] = inflow_full[0]
            for K in (0.75, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24):
                xmax = stable_x_max(K)
                for x in np.linspace(0.0, xmax, 5):
                    O = muskingum_route(I, K, float(x))
                    ok = np.isfinite(gue_q)
                    A = np.vstack([O[ok], np.ones(ok.sum())]).T
                    (alpha, beta), *_ = np.linalg.lstsq(A, gue_q[ok], rcond=None)
                    sim = alpha * O[ok] + beta
                    rmse = float(np.sqrt(np.mean((sim - gue_q[ok]) ** 2)))
                    if best is None or rmse < best[0]:
                        best = (rmse, tau, K, float(x), float(alpha), float(beta), _kge(gue_q[ok], sim))
        rmse, tau, K, x, alpha, beta, kge = best
        self.params = PhysicalParams(tau, K, x, alpha, beta, rmse, kge, str(train_start), str(train_end))
        ok = np.isfinite(gue_q) & np.isfinite(gue_h)
        self.rating = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(gue_q[ok][::3], gue_h[ok][::3])
        return self

    # ------------------------------------------------------------- forecast
    def forecast_stage(self, hea_q, gue_q, gue_h, horizon: int) -> np.ndarray:
        """Stage forecast for t+horizon issued at every t; uses data with index <= t only."""
        p = self.params
        hea = _ffill(np.asarray(hea_q, float)); gq = np.asarray(gue_q, float)
        n = len(hea)
        I_full = np.roll(hea, p.tau_h); I_full[:p.tau_h] = hea[0]       # I_n = Q_hea(n - tau)
        O = muskingum_route(I_full, p.K_h, p.x)                           # O_t uses inflow <= t
        c1, c2, c3 = muskingum_coeffs(p.K_h, p.x)
        o_prev, i_prev = O.copy(), I_full.copy()
        for k in range(1, horizon + 1):
            if k <= p.tau_h:
                I_k = _shift_past(hea, p.tau_h - k)                      # Q_hea(t + k - tau), index <= t
            else:
                I_k = hea                                                # held at Q_hea(t)
            o_new = c1 * I_k + c2 * i_prev + c3 * o_prev
            o_prev, i_prev = o_new, I_k
        modelled_now = p.alpha * O + p.beta
        bias = np.where(np.isfinite(gq), gq - modelled_now, 0.0)         # observed - modelled at t (known at t)
        q_hat = np.maximum(p.alpha * o_prev + p.beta + bias, 0.0)
        # stage = current stage + change implied by the rating curve between observed-now and forecast flow;
        # differencing removes rating-curve scatter/hysteresis that an absolute Q->h conversion would carry as bias.
        q_now = np.where(np.isfinite(gq), gq, 0.0)
        return np.asarray(gue_h, float) + self.rating.predict(q_hat) - self.rating.predict(q_now)

    # --------------------------------------------------------------- persist
    def save(self, path):
        d = asdict(self.params)
        d["rating_x"] = self.rating.X_thresholds_.tolist()
        d["rating_y"] = self.rating.y_thresholds_.tolist()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        rx, ry = d.pop("rating_x"), d.pop("rating_y")
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(rx, ry)
        return cls(PhysicalParams(**d), iso)


def _ffill(a: np.ndarray) -> np.ndarray:
    a = a.copy()
    idx = np.where(np.isfinite(a), np.arange(len(a)), 0)
    np.maximum.accumulate(idx, out=idx)
    a = a[idx]
    first = np.argmax(np.isfinite(a)) if np.isfinite(a).any() else 0
    a[:first] = a[first]
    return np.nan_to_num(a, nan=0.0)


def _shift_past(a: np.ndarray, s: int) -> np.ndarray:
    """value at index t-s (past), edge-padded with the first value."""
    if s == 0:
        return a
    out = np.empty_like(a); out[s:] = a[:-s]; out[:s] = a[0]
    return out
