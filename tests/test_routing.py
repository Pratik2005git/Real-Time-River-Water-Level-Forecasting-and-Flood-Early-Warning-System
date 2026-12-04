import numpy as np
import pytest
from src.hydrology import routing as R


def test_old_unstable_parameters_rejected():
    with pytest.raises(ValueError):
        R.muskingum_coeffs(6.12, 0.217, 1.0)


def test_coefficients_sum_to_one_and_nonnegative():
    K = 6.0
    c = R.muskingum_coeffs(K, R.stable_x_max(K) * 0.9, 1.0)
    assert abs(sum(c) - 1) < 1e-12 and min(c) >= 0


def test_steady_state_and_volume_conservation():
    q = np.r_[np.full(20, 500.0), np.linspace(500, 9000, 30), np.linspace(9000, 500, 60), np.full(300, 500.0)]
    out = R.muskingum_route(q, 5.0, 0.05)
    assert np.allclose(out[:20], 500.0)
    assert abs(out.sum() - q.sum()) / q.sum() < 0.01
    assert out.max() < q.max()                     # attenuation


def test_forecast_uses_no_future_inflow():
    rng = np.random.default_rng(0)
    n = 400
    hea = 800 + 400 * np.sin(np.arange(n) / 20.0) ** 2 + rng.normal(0, 5, n)
    gue = 1.4 * hea + 30
    gh = 5 + gue / 1000
    m = R.PhysicalRoutingModel().fit(hea[:300], gue[:300], gh[:300])
    a = m.forecast_stage(hea, gue, gh, 6)
    hea2, gue2, gh2 = hea.copy(), gue.copy(), gh.copy()
    hea2[251:] = 99999; gue2[251:] = 99999; gh2[251:] = 99
    b = m.forecast_stage(hea2, gue2, gh2, 6)
    assert np.allclose(a[:251], b[:251], equal_nan=True)


def test_fitted_parameters_are_stable():
    rng = np.random.default_rng(2)
    hea = np.abs(np.cumsum(rng.normal(0, 30, 800))) + 500
    gue = R.muskingum_route(np.roll(hea, 3), 6.0, 0.05) * 1.3 + 20
    m = R.PhysicalRoutingModel().fit(hea, gue, 5 + gue / 1000)
    c = R.muskingum_coeffs(m.params.K_h, m.params.x, 1.0)
    assert min(c) >= 0
