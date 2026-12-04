import copy
from src.improvement import regression_check as RC

BASE = {"overall": 75.0, "point": 72.6, "calibration": 70.0, "n_tests": 30, "model_version": "abc",
        "gates": {"1": "PASS", "8": "WARN", "12": "WARN"}, "components": {"h_6h": {"skill_flood": 0.85, "peak": 0.97}, "h_24h": {"skill_flood": 0.50, "peak": 0.60}}}


def run(**over):
    cur = copy.deepcopy(BASE); cur["_current_hash"] = "abc"
    for k, v in over.items():
        cur[k] = v
    return RC.compare(BASE, cur, over.pop("tests_ok", True) if False else True, 30, True)


def levels(F): return [f["level"] for f in F]


def test_identical_state_passes():
    assert "FAIL" not in levels(run())


def test_improvement_is_informational_only():
    F = run(overall=77.0, point=75.0)
    assert "FAIL" not in levels(F) and "INFO" in levels(F)


def test_score_regressions_are_blocked():
    assert "FAIL" in levels(run(overall=73.5))
    assert "FAIL" in levels(run(point=71.9))
    assert "FAIL" in levels(run(calibration=66.0))
    assert "FAIL" not in levels(run(overall=74.5))                   # within tolerance


def test_flood_skill_drop_blocked_other_component_only_warns():
    cur = copy.deepcopy(BASE); cur["_current_hash"] = "abc"; cur["components"]["h_6h"]["skill_flood"] = 0.78
    assert "FAIL" in levels(RC.compare(BASE, cur, True, 30, True))
    cur = copy.deepcopy(BASE); cur["_current_hash"] = "abc"; cur["components"]["h_24h"]["peak"] = 0.45
    F = RC.compare(BASE, cur, True, 30, True)
    assert "FAIL" not in levels(F) and "WARN" in levels(F)


def test_gate_regression_and_fail_blocked_but_existing_warn_allowed():
    cur = copy.deepcopy(BASE); cur["_current_hash"] = "abc"
    cur["gates"]["1"] = "WARN"
    assert "FAIL" in levels(RC.compare(BASE, cur, True, 30, True))
    cur["gates"] = {"1": "PASS", "8": "FAIL", "12": "WARN"}
    assert "FAIL" in levels(RC.compare(BASE, cur, True, 30, True))
    cur["gates"] = dict(BASE["gates"])
    assert "FAIL" not in levels(RC.compare(BASE, cur, True, 30, True))


def test_failing_tests_deleted_tests_bad_data_and_stale_reports_blocked():
    cur = copy.deepcopy(BASE); cur["_current_hash"] = "abc"
    assert "FAIL" in levels(RC.compare(BASE, cur, False, 30, True))
    assert "FAIL" in levels(RC.compare(BASE, cur, True, 29, True))   # a test was removed
    assert "FAIL" in levels(RC.compare(BASE, cur, True, 30, False))
    cur["_current_hash"] = "different"
    assert "FAIL" in levels(RC.compare(BASE, cur, True, 30, True))
