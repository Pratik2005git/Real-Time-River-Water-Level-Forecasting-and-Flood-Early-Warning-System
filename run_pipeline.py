#!/usr/bin/env python3
"""
HydroAudit-Hybrid pipeline & full-stack web platform CLI.
Every report, table, figure, SQLite record, and dashboard number is computed from data/raw.

    python run_pipeline.py verify     # SHA-256 check of data/raw against its manifest
    python run_pipeline.py train      # fit models, conformal calibration, rolling-origin evaluation  (~6 min)
    python run_pipeline.py report     # events, diagnostics, dataset analysis
    python run_pipeline.py audit      # leakage / calculation / reproducibility audits + pytest + gates
    python run_pipeline.py paper      # IEEE tables and figures
    python run_pipeline.py dashboard  # rebuild modular dashboard static/js/platform-data.js from reports
    python run_pipeline.py check      # regression gate before any change (--fast for pre-commit, --full runs all)
    python run_pipeline.py baseline   # accept the current clean run as the new baseline
    python run_pipeline.py monitor    # health + drift report from logs/requests.jsonl (--init-reference)
    python run_pipeline.py scorecard  # composite quality score (reports/scorecard.json)
    python run_pipeline.py improve    # recursive improvement loop (~20 min; proposes, never auto-adopts)
    python run_pipeline.py nws        # head-to-head vs CNRFC RIOC1 archive -> reports/nws_comparison_report.json
    python run_pipeline.py blend      # causal expanding-window Hybrid+CNRFC blend -> reports/nws_blend_evaluation.json
    python run_pipeline.py summary    # write reports/RESULTS.md
    python run_pipeline.py db         # initialize/sync SQLite WAL database (data/hydroaudit.db) and print stats
    python run_pipeline.py all        # full scientific & dashboard build pipeline, in order
    python run_pipeline.py serve      # FastAPI 2.6 + SSE + Offline PWA dashboard on http://127.0.0.1:8000
    python run_pipeline.py test       # run full 96-test pytest suite across 19 modules
"""
import json
import subprocess
import sys

from src.data.loader import BASE_DIR, verify_manifest


def cmd_verify():
    v = verify_manifest()
    for f in v["files"]:
        print(f"  {f['status']:<13} {f['filename']}")
    print(f"{v['n_ok']}/{v['n_total']} files verified")
    if not v["all_ok"]:
        sys.exit("data verification failed; refusing to continue")


def cmd_train():
    from src.models import train_and_evaluate as T
    s = T.train_all(); T.save_json(s, T.REPORT_DIR / "model_validation_summary.json")
    print("rolling-origin evaluation ...")
    T.save_json(T.rolling_origin(), T.REPORT_DIR / "rolling_origin_evaluation.json")


def cmd_report():
    from src.analysis import dataset_analysis_and_interpretation as A
    from src.diagnostics import generate_diagnostic_data as D
    from src.early_warning import event_evaluator as E
    from src.models.train_and_evaluate import save_json
    save_json(E.evaluate_events(), BASE_DIR / "reports" / "historical_flood_events_evaluation.json")
    D.run(); A.run()


def cmd_audit():
    from src.audit import scientific_auditor as S
    S.run_all()


def cmd_paper():
    from src.ieee_paper import generate_ieee_paper_assets as P
    P.run()


def cmd_dashboard():
    from src.dashboard import build_dashboard as B
    B.inject(B.build_platform_data())
    print("dashboard rebuilt")


def cmd_scorecard():
    from src.improvement import scorecard as C
    c = C.build(); print({k: round(v, 2) for k, v in c.items() if k.endswith("score")})


def cmd_improve():
    """Run the recursive improvement loop (~20 min). Writes reports/improvement_log.json; does NOT change the model."""
    subprocess.call([sys.executable, "-m", "src.improvement.recursive_improver"], cwd=BASE_DIR)


def cmd_check():
    """Regression gate (exit code 1 blocks the change). --fast = tests + data integrity + staleness only. --full = run everything first."""
    from src.improvement import regression_check as RC
    if "--full" in sys.argv:
        for step in ("verify", "train", "report", "audit", "paper", "dashboard", "scorecard", "summary"):
            print(f"\n=== {step} ==="); COMMANDS[step]()
    sys.exit(RC.main(sys.argv[2:]))


def cmd_baseline():
    """Accept the current clean full run as the new regression baseline."""
    from src.improvement import regression_check as RC
    s = RC.write_baseline(); print("baseline written:", {k: s[k] for k in ("overall", "point", "calibration", "model_version")})


def cmd_monitor():
    """Service health, input drift and (when observations exist) performance drift from logs/requests.jsonl."""
    from src.monitoring import drift
    if "--init-reference" in sys.argv:
        print("reference stats for", len(drift.init_reference()), "features")
    rep = drift.run_monitor()
    print(json.dumps({"alerts": rep["alerts"], "service": rep["service"], "input_drift": rep["input_drift"].get("status"), "performance": rep["performance"].get("status")}, indent=1, default=str))


def cmd_db():
    """Initialize/sync SQLite WAL database (data/hydroaudit.db) and print table statistics."""
    from src.db import database as DB
    DB.init_db()
    stats = DB.get_db_stats()
    print(json.dumps(stats, indent=2, default=str))


def cmd_nws():
    """Head-to-head comparison against archived CNRFC RIOC1 deterministic forecasts."""
    from src.early_warning import nws_comparison as NC
    folder = sys.argv[2] if len(sys.argv) > 2 else None
    rep = NC.run_comparison(folder=folder)
    obs = rep.get("observed_flow_consistency", {})
    print(f"CNRFC {rep['cnrfc_point']} ({rep['n_cycles']} cycles): flow r={obs.get('corr', float('nan')):.5f}, verdict={obs.get('verdict')}")
    tc = rep.get("stage_comparisons", {}).get("test_period_rating_curve", {}).get("comparison", {}).get("by_horizon", {})
    for hk in ("h_1h", "h_3h", "h_6h", "h_12h", "h_24h"):
        if hk in tc and "obs_ge29" in tc[hk]:
            r = tc[hk]["obs_ge29"]
            print(f"  {hk} (>=29 ft, n={r['n']}): NWS={r['rmse_nws']:.3f} ft | Hybrid={r['rmse_ours']:.3f} ft | Pers={r['rmse_persistence']:.3f} ft")
    print("wrote reports/nws_comparison_report.json")


def cmd_blend():
    """Causal expanding-window convex blend of HydroAudit Hybrid and CNRFC RIOC1 forecasts."""
    from src.early_warning import nws_blend as NB
    folder = sys.argv[2] if len(sys.argv) > 2 else None
    summ = NB.run_blend_evaluation(folder=folder)
    for hk, v in summ["by_horizon"].items():
        r = v.get("obs_ge29", v.get("all", {}))
        print(f"  {hk} (w_hyb={v['final_weight_hybrid']:.2f}): Hybrid={r.get('rmse_hybrid', float('nan')):.3f} | NWS={r.get('rmse_nws', float('nan')):.3f} | Blend={r.get('rmse_blend', float('nan')):.3f} ft")
    print("wrote reports/nws_blend_evaluation.json")


def cmd_summary():
    """Write reports/RESULTS.md (human-readable digest of the computed reports)."""
    from src.models.train_and_evaluate import NAMES
    R = BASE_DIR / "reports"
    S = json.loads((R / "model_validation_summary.json").read_text())
    G = json.loads((R / "gate_report.json").read_text())
    RO = json.loads((R / "rolling_origin_evaluation.json").read_text())
    L = ["# Results digest (generated by `python run_pipeline.py summary`; do not edit)", "",
         f"Test period {S['meta']['test_period_utc'][0][:10]} .. {S['meta']['test_period_utc'][1][:10]} UTC; calibration {S['meta']['calibration_period_utc'][0][:10]} .. {S['meta']['calibration_period_utc'][1][:10]}; "
         f"{S['horizons']['h_6h']['n_test_rows']:,} test hours, of which {S['horizons']['h_6h']['n_ge29']} have observed stage >= 29 ft (3 storms).", "",
         "| Horizon | RMSE all: persistence / HistGBDT / physical / hybrid | RMSE >=29 ft: persistence / HistGBDT / physical / hybrid | ACI 90% coverage all / >=29 ft |", "|---|---|---|---|"]
    for h in (1, 3, 6, 12, 24):
        H = S["horizons"][f"h_{h}h"]
        g = lambda reg: " / ".join(f"{H['models'][NAMES[k]]['regression_by_regime'][reg]['RMSE_ft']:.3f}" for k in ("pers", "hist", "phys", "hyb"))
        c = H["conformal_90"]["aci"]
        L.append(f"| +{h}h | {g('Overall')} | {g('Flood_Stages_ge_29ft')} | {c['Overall']['coverage']:.3f} / {c['Flood_Stages_ge_29ft']['coverage']:.3f} |")
    L += ["", "Rolling-origin (expanding window by water year), pooled RMSE for observed stage >= 29 ft (persistence / HistGBDT / hybrid):", ""]
    for hk, v in RO.items():
        p = v["pooled"]["rmse_ge29"]
        L.append(f"- {hk}: {p['pers']:.3f} / {p['hist']:.3f} / {p['hyb']:.3f} ft over {v['pooled']['n_ge29']} flood hours; hybrid vs HistGBDT DM p = {v['pooled']['dm_hybrid_vs_histgbdt_ge15']['p_value']:.3f}")
    sc = json.loads((R / "scorecard.json").read_text()) if (R / "scorecard.json").exists() else None
    if sc:
        L += ["", f"## Scorecard (test period): overall {sc['overall_score']:.1f} = 0.70 x point {sc['point_forecast_score']:.1f} + 0.15 x calibration {sc['interval_calibration_score']:.1f} + 0.15 x gates {sc['audit_gate_score']:.1f}  (config: {sc['model_config']})"]
    L += ["", f"## Gates: {G['counts']}", ""] + [f"- Gate {x['gate']} [{x['status']}] {x['name']}: {x['evidence']}" for x in G["gates"]]
    (R / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote reports/RESULTS.md")


def cmd_test():
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", "tests"], cwd=BASE_DIR))


def cmd_serve():
    import uvicorn
    uvicorn.run("src.api.app:app", host="127.0.0.1", port=8000)


COMMANDS = {
    "verify": cmd_verify,
    "train": cmd_train,
    "report": cmd_report,
    "audit": cmd_audit,
    "paper": cmd_paper,
    "dashboard": cmd_dashboard,
    "check": cmd_check,
    "baseline": cmd_baseline,
    "monitor": cmd_monitor,
    "scorecard": cmd_scorecard,
    "improve": cmd_improve,
    "nws": cmd_nws,
    "blend": cmd_blend,
    "summary": cmd_summary,
    "db": cmd_db,
    "test": cmd_test,
    "serve": cmd_serve,
}

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "help"
    if arg == "all":
        for step in ("verify", "train", "report", "audit", "paper", "dashboard", "scorecard", "summary"):
            print(f"\n=== {step} ===")
            COMMANDS[step]()
    elif arg in COMMANDS:
        COMMANDS[arg]()
    else:
        print(__doc__)