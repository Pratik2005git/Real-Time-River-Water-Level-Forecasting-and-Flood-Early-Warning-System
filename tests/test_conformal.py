import numpy as np
from src.models import conformal as cf


def _data(n, seed):
    rng = np.random.default_rng(seed)
    pred = rng.uniform(0, 40, n)
    return pred, pred + rng.normal(0, 0.3 + 0.03 * pred)


def test_split_conformal_coverage_near_nominal():
    p, y = _data(8000, 0)
    m = cf.MondrianConformal().fit(y[:4000], p[:4000])
    lo, hi = m.intervals(p[4000:], 0.10)
    assert abs(cf.coverage(y[4000:], lo, hi) - 0.90) < 0.03


def test_finite_sample_quantile_is_conservative():
    s = np.sort(np.arange(1, 20, dtype=float))
    assert cf.MondrianConformal._q(s, 0.10) >= np.quantile(s, 0.9)


def test_aci_restores_coverage_under_shift():
    p, y = _data(6000, 1)
    m = cf.MondrianConformal().fit(y[:2000], p[:2000])
    p_t, y_t = p[2000:], y[2000:].copy()
    y_t[1000:] += np.random.default_rng(3).normal(0, 0.6, len(y_t) - 1000)       # moderate variance shift (ACI cannot exceed the largest calibration residual)
    lo0, hi0 = m.intervals(p_t, 0.10)
    lo, hi, _ = cf.aci_intervals(m, y_t, p_t, horizon=6, alpha=0.10, gamma=0.02)
    assert cf.coverage(y_t, lo, hi) > cf.coverage(y_t, lo0, hi0) + 0.03
    assert cf.coverage(y_t[2500:], lo[2500:], hi[2500:]) > 0.86      # after adaptation


def test_aci_only_uses_observable_feedback():
    p, y = _data(1500, 4)
    m = cf.MondrianConformal().fit(y[:500], p[:500])
    p_t, y_t = p[500:], y[500:]
    lo1, hi1, _ = cf.aci_intervals(m, y_t, p_t, horizon=12)
    y2 = y_t.copy(); y2[600:] = 1e6                                               # future outcomes corrupted
    lo2, hi2, _ = cf.aci_intervals(m, y2, p_t, horizon=12)
    assert np.allclose(lo1[:612], lo2[:612])                                      # intervals before t=612 cannot depend on y[>=600]
