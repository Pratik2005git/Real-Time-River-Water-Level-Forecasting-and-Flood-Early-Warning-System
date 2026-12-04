#!/usr/bin/env python3
"""
Conformal prediction intervals for stage forecasts.

* MondrianConformal: split-conformal absolute-residual quantiles, calibrated per predicted-stage bin
  (finite-sample corrected quantile level ceil((n+1)(1-alpha))/n). Calibration residuals come from a period
  that is disjoint from (and earlier than) the test period.
* ConformalizedQuantileRegression (CQR): Romano et al. (2019) split-conformal calibration over quantile
  regression bounds [q_lo, q_hi] using conformity score E_i = max(q_lo - y, y - q_hi), stratified by
  predicted-stage regime so intervals widen dynamically on steep rising flood limbs.
* aci_intervals / aci_cqr_intervals: Adaptive Conformal Inference (Gibbs & Candes, 2021) with delayed feedback:
  the outcome of the forecast issued at t-h becomes known at t, so alpha_t is updated with errors that are
  actually observable.
"""
from __future__ import annotations

import numpy as np

DEFAULT_BINS = (-np.inf, 8.0, 18.0, 29.0, np.inf)   # predicted-stage regimes (ft)


class MondrianConformal:
    def __init__(self, bins=DEFAULT_BINS, min_bin_n: int = 30):
        self.bins = np.asarray(bins, float)
        self.min_bin_n = min_bin_n
        self.scores: list[np.ndarray] = []
        self.all_scores = np.array([])

    def _bin(self, pred):
        return np.clip(np.digitize(pred, self.bins[1:-1]), 0, len(self.bins) - 2)

    def fit(self, y_cal, pred_cal):
        y_cal, pred_cal = np.asarray(y_cal, float), np.asarray(pred_cal, float)
        s = np.abs(y_cal - pred_cal)
        self.all_scores = np.sort(s)
        b = self._bin(pred_cal)
        self.scores = []
        for k in range(len(self.bins) - 1):
            sk = np.sort(s[b == k])
            # sparse bins fall back to the pooled scores of this bin and all higher-stage bins' parent (global)
            self.scores.append(sk if len(sk) >= self.min_bin_n else self.all_scores)
        return self

    @staticmethod
    def _q(sorted_scores: np.ndarray, alpha: float) -> float:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}")
        n = len(sorted_scores)
        if n == 0:
            return 0.0
        level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
        return float(np.quantile(sorted_scores, level, method="higher"))

    def half_width(self, pred, alpha: float = 0.10) -> np.ndarray:
        pred = np.asarray(pred, float)
        b = self._bin(pred)
        qs = np.array([self._q(s, alpha) for s in self.scores])
        return qs[b]

    def intervals(self, pred, alpha: float = 0.10):
        hw = self.half_width(pred, alpha)
        return pred - hw, pred + hw

    def to_dict(self) -> dict:
        return {"bins": [None if not np.isfinite(b) else float(b) for b in self.bins], "min_bin_n": self.min_bin_n,
                "scores": [s.tolist() for s in self.scores], "all_scores": self.all_scores.tolist(),
                "n_cal": int(len(self.all_scores))}

    @classmethod
    def from_dict(cls, d: dict):
        bins = [(-np.inf if i == 0 else np.inf) if b is None else b for i, b in enumerate(d["bins"])]
        obj = cls(bins=bins, min_bin_n=d["min_bin_n"])
        obj.scores = [np.asarray(s, float) for s in d["scores"]]
        if "all_scores" in d:
            obj.all_scores = np.sort(np.asarray(d["all_scores"], float))
        else:
            # Backward-compatible deduplication when sparse bins fell back to pooled scores
            n_cal = int(d.get("n_cal", 0))
            fallback = [s for s in obj.scores if len(s) == n_cal and n_cal > 0]
            obj.all_scores = np.sort(fallback[0]) if fallback else (np.sort(np.concatenate(obj.scores)) if obj.scores else np.array([]))
        return obj


class ConformalizedQuantileRegression:
    """Mondrian-stratified Conformalized Quantile Regression (CQR) for heteroscedastic flood limbs.

    Conformity score: E_i = max(q_lo_i - y_i, y_i - q_hi_i) (can be negative when raw quantile bounds
    already cover y_i with margin). Adjusted interval: [q_lo - Q_{1-alpha}(E), q_hi + Q_{1-alpha}(E)].
    """
    def __init__(self, bins=DEFAULT_BINS, min_bin_n: int = 30):
        self.bins = np.asarray(bins, float)
        self.min_bin_n = min_bin_n
        self.scores: list[np.ndarray] = []
        self.all_scores = np.array([])

    def _bin(self, stage):
        return np.clip(np.digitize(stage, self.bins[1:-1]), 0, len(self.bins) - 2)

    def fit(self, y_cal, q_lo_cal, q_hi_cal, stage_cal=None):
        y_cal = np.asarray(y_cal, float)
        q_lo = np.asarray(q_lo_cal, float)
        q_hi = np.asarray(q_hi_cal, float)
        stage = 0.5 * (q_lo + q_hi) if stage_cal is None else np.asarray(stage_cal, float)
        e = np.maximum(q_lo - y_cal, y_cal - q_hi)
        self.all_scores = np.sort(e)
        b = self._bin(stage)
        self.scores = []
        for k in range(len(self.bins) - 1):
            sk = np.sort(e[b == k])
            self.scores.append(sk if len(sk) >= self.min_bin_n else self.all_scores)
        return self

    def margin(self, stage, alpha: float = 0.10) -> np.ndarray:
        stage = np.asarray(stage, float)
        b = self._bin(stage)
        qs = np.array([MondrianConformal._q(s, alpha) for s in self.scores])
        return qs[b]

    def intervals(self, q_lo, q_hi, stage=None, alpha: float = 0.10):
        q_lo = np.asarray(q_lo, float)
        q_hi = np.asarray(q_hi, float)
        st = 0.5 * (q_lo + q_hi) if stage is None else np.asarray(stage, float)
        m = self.margin(st, alpha)
        lo, hi = q_lo - m, q_hi + m
        # Guarantee valid non-inverted intervals even if a negative margin exceeds raw width
        mid = 0.5 * (lo + hi)
        return np.minimum(lo, mid), np.maximum(hi, mid)

    def to_dict(self) -> dict:
        return {"type": "cqr", "bins": [None if not np.isfinite(b) else float(b) for b in self.bins],
                "min_bin_n": self.min_bin_n, "scores": [s.tolist() for s in self.scores],
                "all_scores": self.all_scores.tolist(), "n_cal": int(len(self.all_scores))}

    @classmethod
    def from_dict(cls, d: dict):
        bins = [(-np.inf if i == 0 else np.inf) if b is None else b for i, b in enumerate(d["bins"])]
        obj = cls(bins=bins, min_bin_n=d["min_bin_n"])
        obj.scores = [np.asarray(s, float) for s in d["scores"]]
        if "all_scores" in d:
            obj.all_scores = np.sort(np.asarray(d["all_scores"], float))
        else:
            n_cal = int(d.get("n_cal", 0))
            fallback = [s for s in obj.scores if len(s) == n_cal and n_cal > 0]
            obj.all_scores = np.sort(fallback[0]) if fallback else (np.sort(np.concatenate(obj.scores)) if obj.scores else np.array([]))
        return obj


def aci_intervals(model: MondrianConformal, y_test, pred_test, horizon: int, alpha: float = 0.10,
                  gamma: float = 0.01, alpha_floor: float = 0.005, alpha_ceil: float = 0.5):
    """Online ACI over a chronologically ordered test sequence of hourly forecast issues.

    y_test[i] is the verifying observation of the forecast issued at hour i (target time i+horizon).
    At issue hour i, the miss indicator of the forecast issued at hour i-horizon is observable.
    Returns lower, upper, alpha_path.
    """
    y_test, pred_test = np.asarray(y_test, float), np.asarray(pred_test, float)
    n = len(y_test)
    lo, hi, a_path = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    a_t = alpha
    bins = model._bin(pred_test)
    for i in range(n):
        j = i - horizon
        if j >= 0 and np.isfinite(y_test[j]) and np.isfinite(lo[j]):
            err = 0.0 if (lo[j] <= y_test[j] <= hi[j]) else 1.0
            a_t = float(np.clip(a_t + gamma * (alpha - err), alpha_floor, alpha_ceil))
        q = model._q(model.scores[bins[i]], a_t)
        lo[i], hi[i], a_path[i] = pred_test[i] - q, pred_test[i] + q, a_t
    return lo, hi, a_path


def aci_cqr_intervals(model: ConformalizedQuantileRegression, y_test, q_lo_test, q_hi_test, horizon: int,
                      stage_test=None, alpha: float = 0.10, gamma: float = 0.015,
                      alpha_floor: float = 0.005, alpha_ceil: float = 0.5, point_pred=None):
    """Online delayed-feedback ACI over CQR quantile intervals.

    If `point_pred` is provided, clamping [lo, hi] to enclose `point_pred` is performed
    inside the ACI loop so miscoverage feedback tracks the exact served/evaluated intervals.
    """
    y_test = np.asarray(y_test, float)
    q_lo = np.asarray(q_lo_test, float)
    q_hi = np.asarray(q_hi_test, float)
    st = 0.5 * (q_lo + q_hi) if stage_test is None else np.asarray(stage_test, float)
    pt = None if point_pred is None else np.asarray(point_pred, float)
    n = len(y_test)
    lo, hi, a_path = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    a_t = alpha
    bins = model._bin(st)
    for i in range(n):
        j = i - horizon
        if j >= 0 and np.isfinite(y_test[j]) and np.isfinite(lo[j]) and np.isfinite(hi[j]):
            err = 0.0 if (lo[j] <= y_test[j] <= hi[j]) else 1.0
            a_t = float(np.clip(a_t + gamma * (alpha - err), alpha_floor, alpha_ceil))
        m = MondrianConformal._q(model.scores[bins[i]], a_t)
        l_i, u_i = q_lo[i] - m, q_hi[i] + m
        mid = 0.5 * (l_i + u_i)
        l_i, u_i = min(l_i, mid), max(u_i, mid)
        if pt is not None and np.isfinite(pt[i]):
            l_i, u_i = min(l_i, pt[i]), max(u_i, pt[i])
        lo[i], hi[i], a_path[i] = l_i, u_i, a_t
    return lo, hi, a_path


class OnlineACIState:
    """Causal per-horizon delayed-feedback ACI state with FIFO maturity queue for live serving (H4)."""

    def __init__(self, alpha: float = 0.10, gamma_by_horizon: dict[int, float] | None = None,
                 alpha_floor: float = 0.005, alpha_ceil: float = 0.5):
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}")
        self.alpha = float(alpha)
        self.gamma_by_horizon = dict(gamma_by_horizon or {1: 0.025, 3: 0.025, 6: 0.025, 12: 0.025, 24: 0.010})
        self.alpha_floor = float(alpha_floor)
        self.alpha_ceil = float(alpha_ceil)
        self.alpha_t: dict[int, float] = {}
        self.pending: dict[int, list[tuple[str, float, float]]] = {}

    def current_alpha(self, h: int) -> float:
        return self.alpha_t.get(int(h), self.alpha)

    def update_from_observations(self, obs_by_time: dict[str, float], issue_time_iso: str) -> None:
        """Mature any pending forecasts whose target_time_utc <= issue_time_iso and update alpha_t."""
        for h, queue in list(self.pending.items()):
            remaining = []
            gamma = float(self.gamma_by_horizon.get(h, 0.015))
            a_t = self.current_alpha(h)
            for target_iso, lo_v, hi_v in queue:
                if target_iso <= issue_time_iso:
                    y_obs = obs_by_time.get(target_iso)
                    if y_obs is not None and np.isfinite(y_obs) and np.isfinite(lo_v) and np.isfinite(hi_v):
                        err = 0.0 if (lo_v <= float(y_obs) <= hi_v) else 1.0
                        a_t = float(np.clip(a_t + gamma * (self.alpha - err), self.alpha_floor, self.alpha_ceil))
                else:
                    remaining.append((target_iso, lo_v, hi_v))
            self.alpha_t[h] = a_t
            self.pending[h] = remaining

    def record_forecast(self, h: int, target_time_iso: str, lo_v: float, hi_v: float) -> None:
        self.pending.setdefault(int(h), []).append((str(target_time_iso), float(lo_v), float(hi_v)))


def coverage(y, lo, hi) -> float:
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    return float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok]))) if ok.any() else float("nan")
