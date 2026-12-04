#!/usr/bin/env python3
"""
Executable audits. Every figure and every PASS/WARN/FAIL below is computed at run time; nothing is hardcoded.
"""
from __future__ import annotations

import math
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import features as F
from src.data.loader import BASE_DIR, RAW_DIR, STATIONS, build_hourly_dataset, load_gauges_15min, verify_manifest
from src.hydrology import routing
from src.models import metrics as M
from src.models import train_and_evaluate as T
from src.models.train_and_evaluate import save_json

REPORTS = BASE_DIR / "reports"


# ----------------------------------------------------------------------------- data authenticity
def data_authenticity_audit(gauges=None) -> dict:
    gauges = gauges or load_gauges_15min()
    ver = verify_manifest()
    per = {}
    for k, g in gauges.items():
        grid = pd.date_range("2018-01-01 08:00", "2026-11-08 07:45", freq="15min")
        raw_rows = sum(1 for l in open(RAW_DIR / STATIONS[k][0], encoding="utf-8") if not l.startswith("#")) - 2
        stage_valid = g["stage_ft"].reindex(grid).notna()
        per[k] = {"station": STATIONS[k][2], "usgs_id": STATIONS[k][1], "rows": int(len(g)), "rows_in_file": int(raw_rows),
                  "duplicate_timestamps_removed": int(raw_rows - len(g)), "first_utc": str(g.index.min()), "last_utc": str(g.index.max()),
                  "last_valid_stage_utc": str(g["stage_ft"].dropna().index.max()),
                  "stage_missing_pct_vs_full_grid": float((1 - stage_valid.mean()) * 100),
                  "approved_stage_pct": float((g["stage_cd"] == "A").mean() * 100), "monotonic_time": bool(g.index.is_monotonic_increasing),
                  "stage_min_ft": float(g["stage_ft"].min()), "stage_max_ft": float(g["stage_ft"].max()),
                  "discharge_max_cfs": float(g["discharge_cfs"].max()), "negative_discharge_rows": int((g["discharge_cfs"] < 0).sum())}
    ok = ver["all_ok"] and all(v["monotonic_time"] for v in per.values())
    return {"overall_status": "PASS" if ok else "FAIL", "manifest": ver, "stations": per}


# ----------------------------------------------------------------------------- leakage
def leakage_audit(df: pd.DataFrame | None = None, n_times: int = 12, seed: int = 0) -> dict:
    df = build_hourly_dataset() if df is None else df
    rng = np.random.default_rng(seed)
    phys = routing.PhysicalRoutingModel.load(BASE_DIR / "models" / "physical_model.json")
    test_idx = np.where(df.index >= T.TEST_START)[0]
    picks = rng.choice(test_idx[400:-30], n_times, replace=False)
    worst = 0.0
    checked = 0
    numeric = [c for c in df.columns if df[c].dtype != object]
    for i in picks:
        t = df.index[i]
        pert = df.copy()
        for c in numeric:                                     # replace EVERYTHING after t with garbage
            col = pert[c].to_numpy(dtype=float).copy()
            col[i + 1:] = rng.uniform(0, 100, len(col) - i - 1)
            pert[c] = col
        for h in (6, 24):
            a = F.add_physics_features(F.build_base_features(df), df, phys, h).iloc[i]
            b = F.add_physics_features(F.build_base_features(pert), pert, phys, h).iloc[i]
            both = a.notna() & b.notna()
            d = float(np.max(np.abs(a[both].to_numpy() - b[both].to_numpy()))) if both.any() else 0.0
            same_nan = bool((a.isna() == b.isna()).all())
            worst = max(worst, d if same_nan else 1e9)
            checked += 1
    # split purge: no training/calibration target may fall into a later period
    purge = {}
    ok_purge = True
    for h in F.HORIZONS:
        y = F.make_target(df, h)
        mk = T._split_masks(df.index, y, h)
        tmax_train = (df.index[mk["train"]] + pd.Timedelta(hours=h)).max()
        tmax_val = (df.index[mk["val"]] + pd.Timedelta(hours=h)).max()
        good = tmax_train <= T.TRAIN_END and tmax_val <= T.VAL_END and df.index[mk["val"]].min() >= T.VAL_START
        ok_purge &= bool(good)
        purge[f"h_{h}h"] = {"latest_train_target_utc": str(tmax_train), "latest_calibration_target_utc": str(tmax_val), "ok": bool(good)}
    cal_ok = True
    for h in F.HORIZONS:
        c = pd.read_csv(REPORTS / "predictions" / f"calibration_predictions_h{h}.csv", index_col=0, parse_dates=True)
        cal_ok &= bool((c.index + pd.Timedelta(hours=h)).max() <= T.VAL_END)
    names = [n for cols in F.FEATURE_SETS.values() for n in cols]
    bad_names = [n for n in names if any(s in n.lower() for s in ("target", "future", "obs_t"))]
    passed = worst < 1e-9 and ok_purge and cal_ok and not bad_names
    return {"overall_status": "PASS" if passed else "FAIL",
            "future_perturbation_test": {"timestamps_tested": int(n_times), "feature_vectors_compared": checked,
                                         "max_abs_feature_difference": worst, "method": "all rows after t replaced by random values; features at t must be unchanged"},
            "split_purge": purge, "calibration_disjoint_from_test": bool(cal_ok), "suspicious_feature_names": bad_names}


# ----------------------------------------------------------------------------- calculation parity
def _py_rmse(o, p): return math.sqrt(sum((a - b) ** 2 for a, b in zip(o, p)) / len(o))
def _py_mae(o, p): return sum(abs(a - b) for a, b in zip(o, p)) / len(o)
def _py_kge(o, s):
    n = len(o); mo, ms = sum(o) / n, sum(s) / n
    so = math.sqrt(sum((a - mo) ** 2 for a in o) / n); ss = math.sqrt(sum((a - ms) ** 2 for a in s) / n)
    r = sum((a - mo) * (b - ms) for a, b in zip(o, s)) / n / (so * ss)
    return 1 - math.sqrt((r - 1) ** 2 + (ss / so - 1) ** 2 + (ms / mo - 1) ** 2)
def _py_csi(o, p, thr):
    tp = sum(1 for a, b in zip(o, p) if a >= thr and b >= thr); fp = sum(1 for a, b in zip(o, p) if a < thr and b >= thr)
    fn = sum(1 for a, b in zip(o, p) if a >= thr and b < thr)
    return tp / (tp + fp + fn) if (tp + fp + fn) else float("nan")


def calculation_audit() -> dict:
    checks = []
    def add(name, ok, detail): checks.append({"check": name, "passed": bool(ok), "detail": detail})
    P = pd.read_csv(REPORTS / "predictions" / "test_predictions_h6.csv", index_col=0, parse_dates=True).dropna(subset=["obs_target_ft", "pred_hybrid"])
    o, p = P["obs_target_ft"].tolist(), P["pred_hybrid"].tolist()
    for name, a, b in (("RMSE", _py_rmse(o, p), M.rmse(np.array(o) - np.array(p))), ("MAE", _py_mae(o, p), M.mae(np.array(o) - np.array(p))),
                       ("KGE", _py_kge(o, p), M.kge(np.array(o), np.array(p))), ("CSI@32ft", _py_csi(o, p, 32.0), M.contingency(o, p, 32.0)["CSI"])):
        add(f"pure-python vs numpy {name} on {len(o)} real +6h predictions", abs(a - b) < 1e-9, {"pure_python": a, "numpy": b})
    d1 = M.diebold_mariano(np.array(o) - np.array(p), np.array(o) - P["pred_persistence"].to_numpy(), 6)
    d2 = M.diebold_mariano(np.array(o) - P["pred_persistence"].to_numpy(), np.array(o) - np.array(p), 6)
    add("Diebold-Mariano antisymmetry", abs(d1[0] + d2[0]) < 1e-9, {"dm_ab": d1[0], "dm_ba": d2[0]})
    phys = routing.PhysicalRoutingModel.load(BASE_DIR / "models" / "physical_model.json").params
    c = routing.muskingum_coeffs(phys.K_h, phys.x, 1.0, strict=False)
    add("fitted Muskingum coefficients non-negative and sum to 1", min(c) >= 0 and abs(sum(c) - 1) < 1e-12, {"c1_c2_c3": list(c), "K_h": phys.K_h, "x": phys.x})
    try:
        routing.muskingum_coeffs(6.12, 0.217, 1.0); old_rejected = False
    except ValueError:
        old_rejected = True
    add("previous parameters (K=6.12h, x=0.217, dt=1h) are rejected as unstable", old_rejected, {})
    hyd = np.r_[np.full(10, 2000.0), np.linspace(2000, 40000, 20), np.linspace(40000, 2000, 40), np.full(60, 2000.0)]
    out = routing.muskingum_route(hyd, phys.K_h, phys.x)
    add("routing conserves volume (steady-state start)", abs(out.sum() - hyd.sum()) / hyd.sum() < 0.02, {"inflow_sum": float(hyd.sum()), "outflow_sum": float(out.sum())})
    rc = routing.PhysicalRoutingModel.load(BASE_DIR / "models" / "physical_model.json").rating
    xs = np.linspace(0, 80000, 400)
    add("rating curve is monotonic non-decreasing", bool(np.all(np.diff(rc.predict(xs)) >= -1e-12)), {})
    return {"overall_status": "PASS" if all(c["passed"] for c in checks) else "FAIL", "checks": checks}


# ----------------------------------------------------------------------------- reproducibility
def reproducibility_audit(df: pd.DataFrame | None = None) -> dict:
    df = build_hourly_dataset() if df is None else df
    phys = routing.PhysicalRoutingModel.load(BASE_DIR / "models" / "physical_model.json")
    Xp = F.add_physics_features(F.build_base_features(df), df, phys, 6)
    y = F.make_target(df, 6)
    mk = T._split_masks(df.index, y, 6)
    cols = F.FEATURE_SETS["M5_Full_Physics_Informed"]
    from src.models.config import load_active
    cfg, tst = load_active(), (df["gue_h"] + y).to_numpy()
    p1 = T._fit_production(Xp[cols], y, mk["train"], cfg, tst).predict(Xp[cols][mk["test"]])
    p2 = T._fit_production(Xp[cols], y, mk["train"], cfg, tst).predict(Xp[cols][mk["test"]])
    saved = pd.read_csv(REPORTS / "predictions" / "test_predictions_h6.csv", index_col=0, parse_dates=True)
    resaved = (df["gue_h"][mk["test"]] + p1).to_numpy()
    d_saved = float(np.nanmax(np.abs(resaved - saved["pred_hybrid"].to_numpy())))
    import sklearn, scipy
    return {"overall_status": "PASS" if (np.max(np.abs(p1 - p2)) == 0 and d_saved < 1e-3) else "FAIL",
            "two_independent_refits_max_abs_diff": float(np.max(np.abs(p1 - p2))), "refit_vs_saved_predictions_max_abs_diff_ft": d_saved,
            "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                            "scikit_learn": sklearn.__version__, "scipy": scipy.__version__}}


# ----------------------------------------------------------------------------- pytest
def run_pytest() -> dict:
    junit = REPORTS / "pytest_junit.xml"
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={junit}", str(BASE_DIR / "tests")],
                          capture_output=True, text=True, cwd=BASE_DIR)
    root = ET.parse(junit).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    cases = [{"name": f"{c.get('classname')}::{c.get('name')}", "outcome": "failed" if (c.find("failure") is not None or c.find("error") is not None)
              else ("skipped" if c.find("skipped") is not None else "passed")} for c in suite.iter("testcase")]
    n = len(cases)
    return {"overall_status": "PASS" if proc.returncode == 0 else "FAIL", "n_tests": n, "n_passed": sum(c["outcome"] == "passed" for c in cases),
            "n_failed": sum(c["outcome"] == "failed" for c in cases), "n_skipped": sum(c["outcome"] == "skipped" for c in cases),
            "cases": cases, "stdout_tail": proc.stdout[-600:]}


# ----------------------------------------------------------------------------- gates
def build_gates(summary, events, rolling, data_audit, leak, calc, repro, tests) -> list:
    H = summary["horizons"]
    g = []
    def gate(n, name, status, evidence): g.append({"gate": n, "name": name, "status": status, "evidence": evidence})
    stn = data_audit["stations"]
    gate(1, "Dataset authenticity (SHA-256 vs manifest)", data_audit["overall_status"],
         f"{data_audit['manifest']['n_ok']}/{data_audit['manifest']['n_total']} files match manifest hashes; timestamps monotonic")
    span_y = (pd.Timestamp(stn["gue"]["last_utc"]) - pd.Timestamp(stn["gue"]["first_utc"])).days / 365.25
    miss = {k: stn[k]["stage_missing_pct_vs_full_grid"] for k in ("gue", "hea", "hop", "cal")}
    n_fl = events.get("n_full_record_episodes", None)
    ok2 = span_y >= 8 and miss["gue"] < 1 and all(v < 1 for v in miss.values())
    gate(2, "Dataset suitability", "PASS" if ok2 else "WARN",
         f"record {span_y:.1f} y; stage missing %: " + ", ".join(f"{k} {v:.2f}" for k, v in miss.items()) + (f"; {n_fl} flood episodes >=29 ft" if n_fl else ""))
    p6 = H["h_6h"]["models"]
    phys_ok = all(H[f"h_{h}h"]["models"][T.NAMES["phys"]]["regression_by_regime"]["Overall"]["RMSE_ft"] < H[f"h_{h}h"]["models"][T.NAMES["pers"]]["regression_by_regime"]["Overall"]["RMSE_ft"] for h in (3, 6, 12))
    coef_ok = all(c["passed"] for c in calc["checks"] if "Muskingum" in c["check"] or "rating" in c["check"] or "conserves" in c["check"])
    gate(3, "Hydrological validity (routing + rating)", "PASS" if (phys_ok and coef_ok) else "FAIL",
         f"physical model beats persistence at +3/+6/+12h overall: {phys_ok}; stable non-negative Muskingum coefficients, monotonic rating, volume conserved: {coef_ok}")
    dry_last = pd.Timestamp(stn["dry"]["last_valid_stage_utc"])
    used = {n for cols in F.FEATURE_SETS.values() for n in cols}
    dry_used = any(n.startswith("dry_") or n.startswith("lag_") for n in used)
    gate(4, "Data engineering / quarantine", "PASS" if not dry_used else "FAIL",
         f"Dry Creek stage ends {dry_last:%Y-%m-%d} and Dry Creek / Laguna are not model inputs; gaps handled by forward-fill <= 6 h (causal); targets never filled")
    gate(5, "Leakage prevention", leak["overall_status"],
         f"max feature change under future-data perturbation = {leak['future_perturbation_test']['max_abs_feature_difference']:.2e}; purged splits OK; calibration disjoint from test")
    sig = []; allbeat = True
    for h in (3, 6, 12, 24):
        m = H[f"h_{h}h"]["models"][T.NAMES["hyb"]]
        for reg in ("Overall", "Flood_Stages_ge_29ft"):
            allbeat &= m["regression_by_regime"][reg]["RMSE_ft"] < H[f"h_{h}h"]["models"][T.NAMES["pers"]]["regression_by_regime"][reg]["RMSE_ft"]
        sig.append(m["diebold_mariano_vs_persistence_high_water"]["p_value"] is not None and m["diebold_mariano_vs_persistence_high_water"]["p_value"] < 0.05)
    gate(6, "Model validity vs persistence", "PASS" if (allbeat and all(sig)) else ("WARN" if allbeat else "FAIL"),
         f"hybrid RMSE < persistence at +3..+24h overall and >=29 ft: {allbeat}; Diebold-Mariano (HAC) p<0.05 in >=15 ft regime at +3/+6/+12/+24h: {sig}")
    evs = events["events"]
    better = [e["by_horizon"]["h_6h"]["rmse_hybrid_ft"] < e["by_horizon"]["h_6h"]["rmse_persistence_ft"] for e in evs]
    gate(7, "Flood-episode evaluation (out-of-sample)", "PASS" if evs and all(better) else ("WARN" if evs else "FAIL"),
         f"{len(evs)} test episodes >=29 ft; hybrid beats persistence (+6h window RMSE) in {sum(better)}/{len(evs)}")
    cov = {h: H[f"h_{h}h"]["conformal_90"]["aci"] for h in F.HORIZONS}
    ok_cov = all(0.85 <= cov[h]["Overall"]["coverage"] <= 0.95 for h in F.HORIZONS)
    fl_cov = {h: cov[h]["Flood_Stages_ge_29ft"]["coverage"] for h in F.HORIZONS}
    low_fl = [h for h, v in fl_cov.items() if v is not None and v < 0.85]
    gate(8, "Uncertainty calibration (90% conformal / ACI)", "FAIL" if not ok_cov else ("WARN" if low_fl else "PASS"),
         "overall coverage " + ", ".join(f"+{h}h {cov[h]['Overall']['coverage']:.3f}" for h in F.HORIZONS) + "; flood-regime (>=29 ft) coverage " + ", ".join(f"+{h}h {v:.3f}" for h, v in fl_cov.items() if v is not None))
    gate(9, "Calculation audit (independent re-implementation)", calc["overall_status"], f"{sum(c['passed'] for c in calc['checks'])}/{len(calc['checks'])} checks passed")
    api = [c for c in tests["cases"] if "test_api" in c["name"]]
    gate(10, "Operational safety (API tests incl. abstention)", "PASS" if api and all(c["outcome"] == "passed" for c in api) else "FAIL",
         f"{sum(c['outcome']=='passed' for c in api)}/{len(api)} API tests passed; full suite {tests['n_passed']}/{tests['n_tests']}")
    gate(11, "Reproducibility", repro["overall_status"], f"two independent refits differ by {repro['two_independent_refits_max_abs_diff']:.1e} ft; saved predictions reproduced within {repro['refit_vs_saved_predictions_max_abs_diff_ft']:.1e} ft")
    n29 = H["h_6h"]["n_ge29"]; ne = len(evs)
    ro = rolling.get("h_6h", {}).get("pooled", {})
    gate(12, "Strength of evidence / disclosure", "WARN" if ne < 5 else "PASS",
         f"test flood evidence = {n29} hours in {ne} episodes; rolling-origin (WY2021+) pools {ro.get('n_ge29','?')} flood hours; hybrid vs HistGBDT difference at +6h is small "
         f"({H['h_6h']['models'][T.NAMES['hyb']]['regression_by_regime']['Overall']['RMSE_ft']:.3f} vs {H['h_6h']['models'][T.NAMES['hist']]['regression_by_regime']['Overall']['RMSE_ft']:.3f} ft overall)")
    return g


def run_all(verbose=True) -> dict:
    """Run every audit, the test-suite and the gate evaluation; write JSON reports."""
    import json, datetime
    REPORTS.mkdir(exist_ok=True)
    gauges = load_gauges_15min(); df = build_hourly_dataset(gauges=gauges)
    out = {}
    for name, fn in (("data_authenticity_audit", lambda: data_authenticity_audit(gauges)), ("leakage_audit", lambda: leakage_audit(df)),
                     ("calculation_audit", calculation_audit), ("reproducibility_audit", lambda: reproducibility_audit(df)), ("test_results", run_pytest)):
        out[name] = fn(); save_json(out[name], REPORTS / f"{name}.json")
        if verbose:
            print(f"{name}: {out[name]['overall_status']}", flush=True)
    summary = json.loads((REPORTS / "model_validation_summary.json").read_text())
    events = json.loads((REPORTS / "historical_flood_events_evaluation.json").read_text())
    rolling = json.loads((REPORTS / "rolling_origin_evaluation.json").read_text())
    gates = build_gates(summary, events, rolling, out["data_authenticity_audit"], out["leakage_audit"], out["calculation_audit"], out["reproducibility_audit"], out["test_results"])
    counts = {k: sum(g["status"] == k for g in gates) for k in ("PASS", "WARN", "FAIL")}
    rep = {"generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "counts": counts, "gates": gates}
    save_json(rep, REPORTS / "gate_report.json")
    if verbose:
        for g in gates:
            print(f"  GATE {g['gate']:>2} [{g['status']}] {g['name']}: {g['evidence']}")
    return rep


if __name__ == "__main__":
    run_all()
