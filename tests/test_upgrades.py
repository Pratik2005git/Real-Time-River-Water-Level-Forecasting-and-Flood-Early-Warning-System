import numpy as np
import pandas as pd

from src.early_warning.nws_blend import causal_expanding_blend, fit_convex_weight
from src.models.conformal import ConformalizedQuantileRegression, aci_cqr_intervals, coverage


def test_cqr_achieves_nominal_coverage_and_roundtrips():
    rng = np.random.default_rng(42)
    n_cal, n_te = 600, 600
    stage_cal = rng.uniform(5.0, 38.0, n_cal)
    stage_te = rng.uniform(5.0, 38.0, n_te)
    # Heteroscedastic noise: wider on flood limbs (>= 25 ft)
    sig_cal = np.where(stage_cal >= 25.0, 1.5, 0.25)
    sig_te = np.where(stage_te >= 25.0, 1.5, 0.25)
    y_cal = stage_cal + rng.normal(0, sig_cal)
    y_te = stage_te + rng.normal(0, sig_te)
    # Intentionally slightly narrow raw quantile predictions (e.g., +/- 1.0 sigma)
    q_lo_cal, q_hi_cal = stage_cal - sig_cal, stage_cal + sig_cal
    q_lo_te, q_hi_te = stage_te - sig_te, stage_te + sig_te

    cqr = ConformalizedQuantileRegression().fit(y_cal, q_lo_cal, q_hi_cal, stage_cal=stage_cal)
    lo, hi = cqr.intervals(q_lo_te, q_hi_te, stage=stage_te, alpha=0.10)
    assert (lo <= hi).all()
    cov = coverage(y_te, lo, hi)
    assert 0.85 <= cov <= 0.96
    # Flood-limb intervals should be strictly wider than low-flow intervals
    w_flood = np.mean(hi[stage_te >= 25.0] - lo[stage_te >= 25.0])
    w_low = np.mean(hi[stage_te < 15.0] - lo[stage_te < 15.0])
    assert w_flood > 3.0 * w_low

    # Serialization roundtrip
    cqr2 = ConformalizedQuantileRegression.from_dict(cqr.to_dict())
    lo2, hi2 = cqr2.intervals(q_lo_te, q_hi_te, stage=stage_te, alpha=0.10)
    assert np.allclose(lo, lo2) and np.allclose(hi, hi2)

    # Delayed-feedback ACI-CQR
    lo_a, hi_a, a_path = aci_cqr_intervals(cqr, y_te, q_lo_te, q_hi_te, horizon=6, stage_test=stage_te)
    assert np.isfinite(lo_a).all() and 0.85 <= coverage(y_te, lo_a, hi_a) <= 0.96


def test_cqr_quantile_trainer_helper_exists():
    try:
        from src.models import train_and_evaluate as T
    except ModuleNotFoundError:
        import pytest
        pytest.skip("scikit-learn/joblib not installed in this environment")
    assert callable(T._fit_quantile)
    assert T.CQR_HORIZONS == (1, 3, 6, 12)


def test_sensor_anomaly_detector_flags_target_and_upstream_spikes():
    try:
        from src.models.inference import detect_sensor_anomalies
    except ModuleNotFoundError:
        import pytest
        pytest.skip("joblib not installed in this environment")
    idx = pd.date_range("2025-02-01", periods=5, freq="h")
    clean = pd.DataFrame({"gue_h": [10.0, 10.4, 10.9, 11.5, 12.2], "hea_h": [8.0, 8.2, 8.5, 8.8, 9.1]}, index=idx)
    r0 = detect_sensor_anomalies(clean)
    assert r0["target_anomaly"] is None and r0["quarantined_columns"] == []

    # Target spike (+9 ft in 1h) -> must flag target_anomaly
    bad_tgt = clean.copy(); bad_tgt.iloc[-1, 0] = 21.0
    r1 = detect_sensor_anomalies(bad_tgt)
    assert r1["target_anomaly"] is not None and "gue_h" in r1["target_anomaly"]

    # Upstream spike (+8 ft in 1h) -> quarantine hea_h without failing target
    bad_up = clean.copy(); bad_up.iloc[-1, 1] = 17.5
    r2 = detect_sensor_anomalies(bad_up)
    assert r2["target_anomaly"] is None and r2["quarantined_columns"] == ["hea_h"]


def test_causal_expanding_blend_beats_worse_component():
    rng = np.random.default_rng(7)
    n = 120
    idx = pd.date_range("2025-01-01", periods=n, freq="6h")
    obs = 20.0 + 10.0 * np.sin(np.arange(n) / 10.0)
    # At +6h Hybrid is much better; at +24h NWS is much better
    rows = []
    for h, s_hyb, s_nws in ((6, 0.3, 1.5), (24, 3.0, 0.8)):
        for i, t in enumerate(idx):
            rows.append({
                "issue_time_utc": t,
                "valid_time_utc": t + pd.Timedelta(hours=h),
                "h": h,
                "obs": obs[i],
                "ours": obs[i] + rng.normal(0, s_hyb),
                "nws": obs[i] + rng.normal(0, s_nws),
                "persistence": obs[max(0, i - 1)],
            })
    pairs = pd.DataFrame(rows)
    assert 0.0 <= fit_convex_weight(obs, obs + 0.1, obs + 2.0) <= 1.0
    _, summ = causal_expanding_blend(pairs, min_warmup=20)
    assert summ["by_horizon"]["h_6h"]["final_weight_hybrid"] > 0.75
    assert summ["by_horizon"]["h_24h"]["final_weight_hybrid"] < 0.25
    assert summ["by_horizon"]["h_24h"]["all"]["rmse_blend"] < summ["by_horizon"]["h_24h"]["all"]["rmse_hybrid"]


def test_hetero_stack_is_deterministic_and_convex():
    try:
        from src.models.stacking import HeteroStackRegressor
    except ModuleNotFoundError:
        import pytest
        pytest.skip("scikit-learn not installed in this environment")
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(360, 5)), columns=[f"f{i}" for i in range(5)])
    y = 2.0 * X["f0"] - 1.5 * X["f1"] + 0.5 * (X["f2"] ** 2) + rng.normal(0, 0.2, 360)
    m1 = HeteroStackRegressor(oof_tail_frac=0.35, random_state=0).fit(X, y)
    m2 = HeteroStackRegressor(oof_tail_frac=0.35, random_state=0).fit(X, y)
    p1, p2 = m1.predict(X.iloc[-20:]), m2.predict(X.iloc[-20:])
    assert np.allclose(p1, p2, atol=0.0)
    assert abs(sum(m1.weights_dict().values()) - 1.0) < 1e-3
    assert list(m1.feature_names_in_) == list(X.columns)
