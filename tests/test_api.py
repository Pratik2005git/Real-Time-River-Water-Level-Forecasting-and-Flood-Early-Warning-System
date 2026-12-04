import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from src.api.app import app
from src.data.loader import BASE_DIR

client = TestClient(app)
needs_models = pytest.mark.skipif(not (BASE_DIR / "models" / "hybrid_h6.joblib").exists(), reason="models not trained")


def _records(n=400, gue_last=12.0, drop_upstream=False, end="2025-02-01 00:00"):
    idx = pd.date_range(end=end, periods=n, freq="h")
    rng = np.random.default_rng(0)
    recs = []
    for i, t in enumerate(idx):
        r = {"time_utc": t.isoformat(), "gue_h": 10 + 0.01 * i + rng.normal(0, .02) if i < n - 1 else gue_last, "gue_q": 4000.0,
             "rain_mm": 0.1}
        if not drop_upstream:
            r.update({"hea_h": 5.0, "hea_q": 1500.0, "hop_h": 4.0, "hop_q": 900.0, "cal_h": 3.0})
        recs.append(r)
    return recs


def test_health_reports_truthfully():
    r = client.get("/health").json()
    assert r["model_artifacts_loaded"] in (True, False) and "required_columns" in r


def test_rejects_unordered_records():
    recs = _records(5)[::-1]
    assert client.post("/forecast/issue", json={"records": recs}).status_code == 422


@needs_models
def test_issue_returns_model_forecast_with_intervals():
    r = client.post("/forecast/issue", json={"records": _records()}).json()
    assert r["status"] == "OK" and r["mode"] == "full_hybrid" and len(r["forecasts"]) == 5
    for f in r["forecasts"]:
        assert f["lower_ft"] <= f["stage_ft"] <= f["upper_ft"]


@needs_models
def test_forecast_depends_on_inputs_not_a_fixed_formula():
    a = client.post("/forecast/issue", json={"records": _records(gue_last=12.0)}).json()["forecasts"][2]["stage_ft"]
    recs = _records(gue_last=12.0); recs[-1]["rain_mm"] = 30.0; recs[-1]["hea_h"] = 20.0; recs[-1]["hea_q"] = 40000.0
    b = client.post("/forecast/issue", json={"records": recs}).json()["forecasts"][2]["stage_ft"]
    assert a != b


@needs_models
def test_abstains_on_stale_data_short_history_and_missing_target():
    r = client.post("/forecast/issue", json={"records": _records(), "now_utc": "2025-03-01T00:00:00"}).json()
    assert r["status"] == "ABSTAIN" and "old" in r["reason"]
    assert client.post("/forecast/issue", json={"records": _records(50)}).json()["status"] == "ABSTAIN"
    recs = _records(); recs[-1]["gue_h"] = None
    assert client.post("/forecast/issue", json={"records": recs}).json()["status"] == "ABSTAIN"


@needs_models
def test_degrades_when_upstream_missing():
    r = client.post("/forecast/issue", json={"records": _records(drop_upstream=True)}).json()
    assert r["status"] == "OK" and r["mode"].startswith("DEGRADED")


@needs_models
def test_replay_uses_stored_data_and_returns_observed():
    r = client.get("/forecast/replay", params={"issue_time_utc": "2025-02-13T12:00:00"}).json()
    assert r["status"] == "OK" and r["forecasts"][2]["observed_stage_ft"] is not None
