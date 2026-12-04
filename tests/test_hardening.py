import numpy as np
import pandas as pd

from src.monitoring.alerts import dispatch_alerts
from src.monitoring.drift import rating_curve_drift


def test_rioc1_categories_and_ood_guard():
    # Pure functions in src/models/inference.py (import guarded against optional joblib in minimal envs)
    try:
        from src.models.inference import TRAIN_MAX_STAGE_FT, check_ood_stage, rioc1_category
    except ModuleNotFoundError:
        import pytest
        pytest.skip("joblib not installed in this environment")
    assert rioc1_category(30.9) == "NONE"
    assert rioc1_category(31.0) == "ACTION"
    assert rioc1_category(33.9) == "ACTION"
    assert rioc1_category(34.0) == "MINOR"
    assert not check_ood_stage(40.0, 42.0)
    assert check_ood_stage(TRAIN_MAX_STAGE_FT + 0.5)
    assert check_ood_stage(45.0, TRAIN_MAX_STAGE_FT + 1.0)


def test_rating_curve_drift_detects_shift():
    idx_tr = pd.date_range("2022-01-01", periods=300, freq="h")
    idx_re = pd.date_range("2025-01-01", periods=300, freq="h")
    q = np.geomspace(200.0, 40000.0, 300)
    h = 3.0 + 3.2 * np.log(q / 100.0)
    df_stable = pd.DataFrame({"gue_q": np.concatenate([q, q]), "gue_h_raw": np.concatenate([h, h + 0.05])}, index=idx_tr.append(idx_re))
    r_ok = rating_curve_drift(df_stable)
    assert r_ok["status"] == "stable"
    df_shift = pd.DataFrame({"gue_q": np.concatenate([q, q]), "gue_h_raw": np.concatenate([h, h + 1.2])}, index=idx_tr.append(idx_re))
    r_bad = rating_curve_drift(df_shift)
    assert r_bad["status"] == "SHIFT" and r_bad["mean_shift_all_ft"] > 0.9


def test_alert_dispatch_retries_with_exponential_backoff():
    sleeps = []
    calls = {"n": 0}
    def flaky_sender(url, body, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("transient timeout")
        return 200

    res = dispatch_alerts({"alerts": ["input distribution has shifted"]}, webhook_url="https://example.invalid/hook",
                          max_retries=3, base_delay_s=0.25, sender=flaky_sender, sleep_fn=sleeps.append)
    assert res["status"] == "sent" and res["attempts"] == 3 and sleeps == [0.25, 0.5]

    def always_fail(url, body, timeout):
        return 503
    res2 = dispatch_alerts({"alerts": ["RMSE alert"]}, webhook_url="https://example.invalid/hook",
                           max_retries=2, base_delay_s=0.1, sender=always_fail, sleep_fn=lambda _: None)
    assert res2["status"] == "failed" and res2["attempts"] == 2
    assert dispatch_alerts({"alerts": []})["status"] == "no_alerts"
    assert dispatch_alerts({"alerts": ["x"]}, webhook_url="")["status"] == "unconfigured"


def test_rate_limiter_and_api_key_verification():
    try:
        from src.api.app import RateLimiter, verify_api_key
    except ModuleNotFoundError:
        import pytest
        pytest.skip("fastapi/joblib not installed in this environment")
    rl = RateLimiter(max_rpm=2, window_s=60.0)
    assert rl.allow("1.2.3.4", now=100.0)[0] is True
    assert rl.allow("1.2.3.4", now=110.0)[0] is True
    ok, retry = rl.allow("1.2.3.4", now=120.0)
    assert ok is False and retry > 0
    assert rl.allow("1.2.3.4", now=161.0)[0] is True
    assert verify_api_key(None, None, expected="") is True
    assert verify_api_key(None, None, expected="secret123") is False
    assert verify_api_key(None, "secret123", expected="secret123") is True
    assert verify_api_key("Bearer secret123", None, expected="secret123") is True
    assert verify_api_key("Bearer wrong", None, expected="secret123") is False
