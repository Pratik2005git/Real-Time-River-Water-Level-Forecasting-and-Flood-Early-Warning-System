import json
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data.loader import BASE_DIR
from src.monitoring import drift, request_log


def test_log_roundtrip_ignores_torn_lines_and_can_be_disabled(tmp_path, monkeypatch):
    p = tmp_path / "r.jsonl"; monkeypatch.setenv("HYDRO_LOG_PATH", str(p))
    request_log.log_event({"endpoint": "/x", "status": "OK", "latency_ms": 5.0, "val": float("nan")})
    with open(p, "a") as f:
        f.write('{"torn": ')                                     # simulate a crash mid-write
    request_log.log_event({"endpoint": "/y", "status": "ABSTAIN"})
    ev = request_log.read_events()
    assert list(ev["endpoint"]) == ["/x", "/y"] and "ts_utc" in ev
    monkeypatch.setenv("HYDRO_LOG_DISABLE", "1"); request_log.log_event({"endpoint": "/z"})
    assert len(request_log.read_events()) == 2


def test_log_rotation(tmp_path, monkeypatch):
    p = tmp_path / "r.jsonl"; monkeypatch.setenv("HYDRO_LOG_PATH", str(p)); monkeypatch.setattr(request_log, "MAX_BYTES", 200)
    for i in range(20):
        request_log.log_event({"i": i, "pad": "x" * 30})
    assert p.with_suffix(".jsonl.1").exists() and p.exists()


def _ref(seed=0):
    x = pd.DataFrame({"a": np.random.default_rng(seed).normal(0, 1, 5000)})
    return drift.build_reference_stats(x)


def test_psi_small_for_same_distribution_and_large_for_shift():
    ref = _ref()["a"]; rng = np.random.default_rng(1)
    assert drift.psi(ref, rng.normal(0, 1, 3000)) < 0.05
    assert drift.psi(ref, rng.normal(1.5, 1, 3000)) > 0.25


def _events(values):
    return pd.DataFrame({"inputs": [{"a": float(v)} for v in values]})


def test_input_drift_verdicts():
    ref = _ref(); rng = np.random.default_rng(2)
    assert drift.input_drift(_events(rng.normal(0, 1, 10)), ref)["status"] == "insufficient_data"
    assert drift.input_drift(_events(rng.normal(0, 1, 500)), ref)["status"] == "stable"
    assert drift.input_drift(_events(rng.normal(2, 1, 500)), ref)["status"] == "major_shift"


def _perf_events(n, err_scale):
    idx = pd.date_range("2025-01-01", periods=n + 10, freq="h"); rng = np.random.default_rng(3)
    obs = pd.Series(10.0 + rng.normal(0, 0.01, len(idx)), index=idx); rows = []
    for t in idx[:n]:
        pred = 10.0 + rng.normal(0, err_scale)
        rows.append({"status": "OK", "forecasts": [{"horizon_h": 6, "target_time_utc": str(t + pd.Timedelta(hours=6)), "stage_ft": pred, "lower_ft": pred - 1, "upper_ft": pred + 1}]})
    return pd.DataFrame(rows), obs


def test_performance_drift_alerts_only_when_error_grows():
    ev, obs = _perf_events(120, 0.2)
    assert drift.performance_drift(ev, obs, {6: 0.2})["status"] == "ok"
    ev, obs = _perf_events(120, 0.8)
    assert drift.performance_drift(ev, obs, {6: 0.2})["status"] == "ALERT"
    ev, obs = _perf_events(10, 0.2)
    assert drift.performance_drift(ev, obs, {6: 0.2})["status"] == "insufficient_data"


def test_service_health_rates():
    ev = pd.DataFrame({"status": ["OK"] * 7 + ["ABSTAIN"] * 2 + ["REJECTED"], "latency_ms": range(10), "reason": [None] * 7 + ["stale"] * 2 + ["bad"], "mode": ["full_hybrid"] * 10})
    h = drift.service_health(ev)
    assert abs(h["abstain_rate"] - 0.2) < 1e-9 and abs(h["error_rate"] - 0.1) < 1e-9 and h["top_abstain_reasons"] == {"stale": 2}


needs_models = pytest.mark.skipif(not (BASE_DIR / "models" / "hybrid_h6.joblib").exists(), reason="models not trained")


@needs_models
def test_api_logs_every_request_without_leaking_internal_fields(tmp_path, monkeypatch):
    from src.api.app import app
    from tests.test_api import _records
    monkeypatch.setenv("HYDRO_LOG_PATH", str(tmp_path / "log.jsonl")); c = TestClient(app)
    ok = c.post("/forecast/issue", json={"records": _records()}).json()
    assert "_inputs" not in ok and len(ok["request_id"]) == 12
    c.post("/forecast/issue", json={"records": _records(50)})                       # abstains (short history)
    assert c.post("/forecast/issue", json={"records": _records(5)[::-1]}).status_code == 422
    ev = request_log.read_events()
    assert list(ev["status"]) == ["OK", "ABSTAIN", "REJECTED"] and ev["latency_ms"].notna().all()
    assert isinstance(ev.loc[0, "inputs"], dict) and len(ev.loc[0, "forecasts"]) == 5
    raw = (tmp_path / "log.jsonl").read_text()
    assert '"time_utc"' not in raw and '"records"' not in raw                       # raw request bodies are never stored
    assert c.get("/monitoring/status").json()["service"]["n"] == 3
