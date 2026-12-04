#!/usr/bin/env python3
"""
Automatic pre-change check ("regression gate").

A change is blocked (non-zero exit) if, compared with the stored baseline (config/baseline_scorecard.json):
  * any test fails, or the number of tests shrinks (tests cannot be deleted to go green)
  * raw data no longer matches its SHA-256 manifest
  * any audit gate is FAIL, or any gate is worse than in the baseline (PASS -> WARN, WARN -> FAIL)
  * overall score drops by more than 1.0, point-forecast score by more than 0.5, or calibration score by more than 3.0
  * flood-regime skill at any horizon drops by more than 0.05 (other components: warning above 0.10)
  * reports are stale: they were produced by different models/config than are currently on disk
An intended improvement is accepted by running `python run_pipeline.py baseline` after a clean full run.
"""
from __future__ import annotations

import hashlib
import json

from src.data.loader import BASE_DIR, verify_manifest
from src.models.train_and_evaluate import save_json

BASELINE = BASE_DIR / "config" / "baseline_scorecard.json"
TOL = {"overall": 1.0, "point": 0.5, "calibration": 3.0, "skill_flood": 0.05, "other_component": 0.10}
GATE_RANK = {"PASS": 2, "WARN": 1, "FAIL": 0}


def model_version_hash() -> str:
    """Hash of everything that defines the served model: config, physical model, forecast models, conformal tables."""
    h = hashlib.sha256()
    files = [BASE_DIR / "config" / "model_config.json", BASE_DIR / "models" / "physical_model.json"]
    files += sorted((BASE_DIR / "models").glob("hybrid_h*.joblib")) + sorted((BASE_DIR / "models").glob("fallback_stage_rain_h*.joblib")) + sorted((BASE_DIR / "models").glob("conformal_h*.json"))
    for f in files:
        if f.exists():
            h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()[:16]


def snapshot() -> dict:
    """Current state as a plain dict (from reports/scorecard.json and reports/gate_report.json)."""
    sc = json.loads((BASE_DIR / "reports" / "scorecard.json").read_text())
    gates = json.loads((BASE_DIR / "reports" / "gate_report.json").read_text())["gates"]
    tests = json.loads((BASE_DIR / "reports" / "test_results.json").read_text())
    return {"model_version": sc.get("model_version"), "overall": sc["overall_score"], "point": sc["point_forecast_score"], "calibration": sc["interval_calibration_score"],
            "gates": {str(g["gate"]): g["status"] for g in gates}, "components": sc["point_components_by_horizon"], "n_tests": tests["n_tests"]}


def compare(base: dict, cur: dict, tests_ok: bool, n_tests_now: int, data_ok: bool) -> list[dict]:
    """Pure function: findings = [{'level': 'FAIL'|'WARN'|'INFO', 'msg': ...}]."""
    F = []
    add = lambda lvl, msg: F.append({"level": lvl, "msg": msg})
    if not tests_ok: add("FAIL", "test suite is failing")
    if n_tests_now < base["n_tests"]: add("FAIL", f"number of tests dropped from {base['n_tests']} to {n_tests_now}")
    if not data_ok: add("FAIL", "raw data does not match source_manifest.json hashes")
    if cur.get("model_version") != cur.get("_current_hash", cur.get("model_version")):
        add("FAIL", "reports are stale: models/config changed since the last full run (run `python run_pipeline.py all`)")
    for g, st in cur["gates"].items():
        if st == "FAIL": add("FAIL", f"gate {g} is FAIL")
        elif GATE_RANK[st] < GATE_RANK[base["gates"].get(g, "PASS")]: add("FAIL", f"gate {g} regressed {base['gates'].get(g)} -> {st}")
    for k, label in (("overall", "overall"), ("point", "point"), ("calibration", "calibration")):
        d = cur[k] - base[k]
        if d < -TOL[k]: add("FAIL", f"{label} score dropped {d:+.2f} (limit -{TOL[k]})")
        elif d > 0.05: add("INFO", f"{label} score improved {d:+.2f}")
    for h, comps in cur["components"].items():
        for name, v in comps.items():
            b = base["components"].get(h, {}).get(name)
            if v is None or b is None: continue
            d = v - b
            lim = TOL["skill_flood"] if name == "skill_flood" else TOL["other_component"]
            if d < -lim: add("FAIL" if name == "skill_flood" else "WARN", f"{h} {name} dropped {d:+.3f}")
    return F


def check(fast: bool = False) -> tuple[bool, list[dict]]:
    from src.audit.scientific_auditor import run_pytest
    base = json.loads(BASELINE.read_text()) if BASELINE.exists() else None
    if base is None:
        return False, [{"level": "FAIL", "msg": "no baseline: run a clean `python run_pipeline.py all` then `python run_pipeline.py baseline`"}]
    pt = run_pytest(); data_ok = verify_manifest()["all_ok"]
    cur = snapshot(); cur["_current_hash"] = model_version_hash()
    if fast:                                        # pre-commit: tests, data integrity and staleness only (no score comparison)
        F = [f for f in compare(base, {**cur, "overall": base["overall"], "point": base["point"], "calibration": base["calibration"], "gates": base["gates"], "components": base["components"]},
                                pt["overall_status"] == "PASS", pt["n_tests"], data_ok)]
    else:
        F = compare(base, cur, pt["overall_status"] == "PASS", pt["n_tests"], data_ok)
    return not any(f["level"] == "FAIL" for f in F), F


def write_baseline() -> dict:
    s = snapshot()
    s["recorded_model_version"] = model_version_hash()
    if s["model_version"] != s["recorded_model_version"]:
        raise SystemExit("reports are stale relative to the models on disk; run `python run_pipeline.py all` first")
    save_json(s, BASELINE)
    return s


def main(argv) -> int:
    ok, findings = check(fast="--fast" in argv)
    for f in findings:
        print(f"[{f['level']}] {f['msg']}")
    print("REGRESSION CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1
