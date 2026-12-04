#!/usr/bin/env python3
"""Build the dashboard's data object from generated reports and inject it into the HTML (self-contained, works offline)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.loader import BASE_DIR, build_hourly_dataset
from src.diagnostics.generate_diagnostic_data import load_station_metadata
from src.early_warning.event_evaluator import load_test_predictions
from src.models import train_and_evaluate as T
from src.models.train_and_evaluate import _clean

HTML = BASE_DIR / "dashboard" / "russian_river_flood_early_warning_dashboard.html"
REPORTS = BASE_DIR / "reports"
BEGIN, END = "/*PLATFORM_DATA_BEGIN*/", "/*PLATFORM_DATA_END*/"


def _rd(name: str):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def _rd_opt(name: str):
    p = REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _num(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)


def build_replay(events: dict, df: pd.DataFrame) -> dict:
    horizons = [6, 12]
    if (REPORTS / "predictions" / "test_predictions_h24.csv").exists():
        horizons.append(24)
    P = {h: load_test_predictions(h) for h in horizons}
    max_h = max(horizons)
    out = {}
    for ev in events["events"]:
        start = pd.Timestamp(ev["start"]).floor("h") - pd.Timedelta(hours=72)
        end = pd.Timestamp(ev["end"]).ceil("h") + pd.Timedelta(hours=24)
        ts = [
            t for t in pd.date_range(start, end, freq="2h")
            if t in P[6].index and (t - pd.Timedelta(hours=max_h)) in P[max_h].index
        ]
        g = lambda frame, col, t: _num(frame.loc[t, col]) if t in frame.index and col in frame.columns else None
        rec = {
            "name": f"{pd.Timestamp(ev['crest_time']):%b %Y} flood, observed crest {ev['observed_crest_ft']:.2f} ft (out-of-sample test period)",
            "true_peak_stage_ft": _num(ev["observed_crest_ft"]),
            "timestamps": [f"{t:%Y-%m-%d %H:%M}" for t in ts],
            "obs_gue_h": [g(P[6], "stage_at_issue_ft", t) for t in ts],
            "obs_hea_h": [g(P[6], "hea_h", t) for t in ts],
            "obs_hop_h": [g(P[6], "hop_h", t) for t in ts],
            "obs_cal_h": [_num(df.loc[t, "cal_h"]) if t in df.index else None for t in ts],
            "precip_6h_mm": [g(P[6], "rain_6h_mm", t) for t in ts],
        }
        for h in horizons:
            lag = pd.Timedelta(hours=h)
            rec[f"pred_hybrid_{h}h_issued"] = [g(P[h], "pred_hybrid", t) for t in ts]
            rec[f"ci90_low_{h}h_issued"] = [g(P[h], "hy_lo_aci", t) for t in ts]
            rec[f"ci90_high_{h}h_issued"] = [g(P[h], "hy_hi_aci", t) for t in ts]
            # target-aligned: value plotted at time t is the forecast that was issued h hours earlier
            rec[f"pred_hybrid_{h}h_target_aligned"] = [g(P[h], "pred_hybrid", t - lag) for t in ts]
            rec[f"pred_persist_{h}h_target_aligned"] = [g(P[h], "pred_persistence", t - lag) for t in ts]
            rec[f"ci90_low_{h}h_target_aligned"] = [g(P[h], "hy_lo_aci", t - lag) for t in ts]
            rec[f"ci90_high_{h}h_target_aligned"] = [g(P[h], "hy_hi_aci", t - lag) for t in ts]
        key = "EVT_TEST_2025_02A" if f"{pd.Timestamp(ev['crest_time']):%Y-%m}" == "2025-02" else f"EVT_TEST_{pd.Timestamp(ev['crest_time']):%Y_%m}"
        out[key] = rec
    return out


def build_platform_data() -> dict:
    summ = _rd("model_validation_summary.json")
    events = _rd("historical_flood_events_evaluation.json")
    rolling = _rd("rolling_origin_evaluation.json")
    gates = _rd("gate_report.json")
    tests = _rd("test_results.json")
    leak = _rd("leakage_audit.json")
    scorecard = _rd_opt("scorecard.json")
    nws_blend = _rd_opt("nws_blend_evaluation.json")
    health = pd.read_csv(REPORTS / "diagnostics" / "sensor_telemetry_health_diagnostics.csv")
    analysis = _rd("analysis/dataset_analysis.json")
    meta = load_station_metadata()
    df = build_hourly_dataset()
    H = summ["horizons"]
    boot = {
        hk: {
            "RMSE_Hybrid_95CI_ft": v["block_bootstrap_95ci"]["Overall"]["RMSE_ft"],
            "PSS_Skill_95CI": v["block_bootstrap_95ci"]["Overall"]["PSS_Skill"],
            "KGE_95CI": v["block_bootstrap_95ci"]["Overall"]["KGE"],
        }
        for hk, v in H.items()
    }
    validation = {
        "block_bootstrap_95ci": boot,
        "horizons": {hk: {"models": v["models"], "n_test_rows": v["n_test_rows"], "n_ge29": v["n_ge29"]} for hk, v in H.items()},
        "ablations_rq1_to_rq10": {hk: v["ablations"] for hk, v in H.items()},
        "feature_importance_by_horizon": summ["feature_importance_by_horizon"],
        "conformal_90": {hk: v["conformal_90"] for hk, v in H.items()},
        "rolling_origin": rolling,
    }
    qc = {}
    for _, r in health.iterrows():
        sid = str(r["usgs_id"])
        lat = _num(float(meta.loc[sid, "dec_lat_va"])) if sid in meta.index and pd.notna(meta.loc[sid, "dec_lat_va"]) else None
        lon = _num(float(meta.loc[sid, "dec_long_va"])) if sid in meta.index and pd.notna(meta.loc[sid, "dec_long_va"]) else None
        qc[sid] = {
            "name": r["name"] + (" (Quarantined)" if r["status"] == "QUARANTINED" else ""),
            "drainage_area_sqmi": _num(r["drain_area_sqmi"]),
            "missing_stage_pct": _num(r["stage_missing_pct"]),
            "max_stage_ft": _num(r["max_stage_ft"]),
            "max_discharge_cfs": _num(r["max_discharge_cfs"]),
            "status": r["status"],
            "last_valid_stage_utc": r["last_valid_stage_utc"],
            "lat": lat,
            "lon": lon,
        }
    lags = {}
    for k, v in analysis["lag_analysis"].items():
        lags[k] = {
            **v,
            "river_distance_km_approx": v["river_distance_km_assumed"],
            "wave_celerity_m_s": _num(v["wave_celerity_m_s"]),
            "max_cross_correlation_r": _num(v["max_cross_correlation_r"]),
        }
        lags[k]["lag_profile_0_to_24h"] = {kk: _num(vv) for kk, vv in v["lag_profile_0_to_24h"].items()}
    h6 = H["h_6h"]
    m = h6["models"]
    hy, pe = m[T.NAMES["hyb"]], m[T.NAMES["pers"]]
    g = meta.loc["11467000"]
    n_ep = events["n_episodes"]
    summary = {
        "gate_counts": gates["counts"],
        "test_period": f"{summ['meta']['test_period_utc'][0][:7]} to {summ['meta']['test_period_utc'][1][:7]}",
        "n_test_episodes": n_ep,
        "guerneville_meta": f"Drainage: {float(g['drain_area_sqmi']):,.0f} sq mi • Gauge altitude: {g['alt_va']} ft {g['alt_datum_cd']} • Stage missing: {float(health.loc[health.usgs_id.astype(str) == '11467000', 'stage_missing_pct'].iloc[0]):.2f}%",
        "f6": {
            "hyb_rmse": hy["regression_by_regime"]["Flood_Stages_ge_29ft"]["RMSE_ft"],
            "pers_rmse": pe["regression_by_regime"]["Flood_Stages_ge_29ft"]["RMSE_ft"],
            "pss": hy["regression_by_regime"]["Flood_Stages_ge_29ft"]["PSS_Skill"],
            "n": h6["n_ge29"],
            "dm_p": hy["diebold_mariano_vs_persistence_high_water"]["p_value"],
            "kge": hy["regression_by_regime"]["Overall"]["KGE"],
        },
        "cov6": {
            "overall": h6["conformal_90"]["aci"]["Overall"]["coverage"],
            "flood": h6["conformal_90"]["aci"]["Flood_Stages_ge_29ft"]["coverage"],
        },
        "cov12": {"flood": H["h_12h"]["conformal_90"]["aci"]["Flood_Stages_ge_29ft"]["coverage"]},
        "c32": {
            "pod": hy["classification"]["NWS_Minor_Flood_32ft"]["POD_Recall"],
            "far": hy["classification"]["NWS_Minor_Flood_32ft"]["FAR"],
            "csi": hy["classification"]["NWS_Minor_Flood_32ft"]["CSI"],
        },
        "tests": {"n_tests": tests["n_tests"], "n_passed": tests["n_passed"]},
        "leak_max_diff": leak["future_perturbation_test"]["max_abs_feature_difference"],
        "quarantine_text": "Dry Creek (11465200): " + health.loc[health.usgs_id.astype(str) == "11465200", "last_valid_stage_utc"].iloc[0][:10] + " last valid stage; excluded from all models",
        "scorecard": scorecard,
        "nws_blend": nws_blend,
    }
    return {
        "validation": validation,
        "events": {"replay_series": build_replay(events, df), "evaluation": events},
        "qc_stations": qc,
        "hydro_analysis": {"lag_analysis": lags},
        "gates": gates["gates"],
        "summary": summary,
    }


def inject(data: dict) -> None:
    html = HTML.read_text(encoding="utf-8")
    if BEGIN not in html:
        raise RuntimeError("dashboard template markers missing")
    blob = json.dumps(_clean(data), separators=(",", ":"))
    a, b = html.index(BEGIN), html.index(END) + len(END)
    HTML.write_text(html[:a] + f"{BEGIN}const PLATFORM_DATA = {blob};{END}" + html[b:], encoding="utf-8")


if __name__ == "__main__":
    d = build_platform_data()
    inject(d)
    print("dashboard data injected;", {k: (len(v) if hasattr(v, "__len__") else v) for k, v in d.items() if k != "summary"})
    print(d["summary"]["f6"], d["summary"]["cov6"])
