#!/usr/bin/env python3
"""
IEEE Conference Result Module 02: Flood-Slice Metrics, CVPD/FPVD Early-Warning Lead Time,
and Conformal Uncertainty Calibration + Sensitivity Analysis.

Closes key reviewer objections directly from HydroAudit-Hybrid v8 saved predictions & models:
  1. Full-period vs. flood-slice metrics (RMSE, MAE, Bias, NSE, KGE, R^2) at Overall, >=15 ft,
     >=29 ft, >=31.0 ft (RIOC1 Action), and >=34.0 ft (RIOC1 Minor) across +1h..+24h.
  2. Albared et al. (2024) CVPD (Critical Value Prediction Delay) and FPVD (Flood Peak Value
     Difference) + peak timing error across all out-of-sample test flood episodes.
  3. Uncertainty calibration metrics: PICP, PINAW, Mean Width (ft), Winkler Interval Score (90%).
  4. Threshold & hyperparameter sensitivity analysis:
       (a) CQR ACI step-size gamma sweep: {0.010, 0.025 (prod), 0.050} on +1h/+3h/+6h/+12h.
       (b) Mondrian stage-bin sweep: 3-bin vs. 4-bin (prod) vs. 5-bin across +1h..+24h.

Outputs:
  - reports/ieee_conference/02_flood_slice_cvpd_uq_sensitivity.json
  - reports/ieee_conference/tables/table3_flood_slice_and_cvpd.{csv,tex}
  - reports/ieee_conference/tables/table4_uq_and_sensitivity.{csv,tex}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import qpf as QPF
from src.data.features import FEATURE_SETS, add_physics_features, build_base_features, make_target
from src.data.loader import BASE_DIR, build_hourly_dataset
from src.hydrology.routing import PhysicalRoutingModel
from src.models import conformal as cf
from src.models import metrics as M
from src.models.train_and_evaluate import CQR_HORIZONS, TEST_START, _split_masks

OUT_DIR = BASE_DIR / "reports" / "ieee_conference"
TAB_DIR = OUT_DIR / "tables"
PRED_DIR = BASE_DIR / "reports" / "predictions"
MODEL_DIR = BASE_DIR / "models"
HORIZONS = (1, 3, 6, 12, 24)


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def _nse(obs: np.ndarray, pred: np.ndarray) -> float:
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    denom = float(np.sum((obs - np.mean(obs)) ** 2))
    if denom < 1e-12:
        return float("nan")
    return float(1.0 - np.sum((obs - pred) ** 2) / denom)


def _r2(obs: np.ndarray, pred: np.ndarray) -> float:
    if len(obs) < 3 or np.std(obs) == 0 or np.std(pred) == 0:
        return float("nan")
    r = float(np.corrcoef(obs, pred)[0, 1])
    return r * r


def _winkler_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.10) -> float:
    """Mean Winkler interval score (lower is better) at nominal (1 - alpha) level."""
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if not ok.any():
        return float("nan")
    y, lo, hi = y[ok], lo[ok], hi[ok]
    width = hi - lo
    below = np.maximum(lo - y, 0.0)
    above = np.maximum(y - hi, 0.0)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def _pinaw(y_full: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Prediction Interval Normalized Average Width (mean width / full observed range)."""
    ok = np.isfinite(lo) & np.isfinite(hi)
    if not ok.any():
        return float("nan")
    rng = float(np.nanmax(y_full) - np.nanmin(y_full))
    if rng < 1e-12:
        return float("nan")
    return float(np.mean(hi[ok] - lo[ok]) / rng)


def compute_flood_slice_and_uq() -> tuple[dict, dict]:
    """Compute regime-sliced point metrics (NSE/KGE/R2/RMSE/MAE) and UQ metrics (PICP/PINAW/Winkler)."""
    slice_out = {}
    uq_out = {}

    for h in HORIZONS:
        T = pd.read_csv(PRED_DIR / f"test_predictions_h{h}.csv", index_col=0, parse_dates=True)
        ok = np.isfinite(T["obs_target_ft"]) & np.isfinite(T["pred_hybrid"])
        E = T.loc[ok]
        obs = E["obs_target_ft"].to_numpy()
        hyb = E["pred_hybrid"].to_numpy()
        pers = E["pred_persistence"].to_numpy()
        hist = E["pred_histgbdt"].to_numpy()
        phys = E["pred_physical"].to_numpy()

        regimes = {
            "Overall": np.ones(len(obs), bool),
            "High_Water_ge_15ft": obs >= 15.0,
            "Flood_ge_29ft": obs >= 29.0,
            "RIOC1_Action_ge_31ft": obs >= 31.0,
            "RIOC1_Minor_ge_34ft": obs >= 34.0,
        }
        h_slices = {}
        h_uq = {}
        for rname, m in regimes.items():
            if not m.any():
                continue
            o = obs[m]
            h_slices[rname] = {"n": int(m.sum())}
            for mname, arr in (("persistence", pers), ("physical", phys), ("histgbdt", hist), ("hybrid", hyb)):
                p = arr[m]
                err = o - p
                h_slices[rname][mname] = {
                    "RMSE_ft": M.rmse(err),
                    "MAE_ft": M.mae(err),
                    "Bias_ft": float(np.mean(err)),
                    "NSE": _nse(o, p),
                    "KGE": M.kge(o, p),
                    "R2": _r2(o, p),
                }
            # Uncertainty metrics for static vs ACI
            h_uq[rname] = {"n": int(m.sum())}
            for lab, (lc, hc) in (("static", ("hy_lo_static", "hy_hi_static")), ("aci", ("hy_lo_aci", "hy_hi_aci"))):
                lo = E[lc].to_numpy()[m]
                hi = E[hc].to_numpy()[m]
                h_uq[rname][lab] = {
                    "PICP": cf.coverage(o, lo, hi),
                    "Mean_Width_ft": float(np.nanmean(hi - lo)),
                    "PINAW": _pinaw(obs, lo, hi),
                    "Winkler_90_ft": _winkler_score(o, lo, hi, alpha=0.10),
                }
        slice_out[f"h_{h}h"] = h_slices
        uq_out[f"h_{h}h"] = h_uq
    return slice_out, uq_out


def compute_cvpd_and_fpvd() -> dict:
    """
    Compute Albared et al. (2024) CVPD (Critical Value Prediction Delay) and FPVD (Flood Peak
    Value Difference) across all test-period flood episodes (>= 29 ft).

    Sign conventions (explicitly documented for IEEE paper):
      - CVPD_target_h = (t_obs_cross - t_pred_cross_target_time) in hours:
          > 0 means forecast crossed threshold EARLIER than observed (advance warning);
          < 0 means forecast crossed LATE.
      - Lead_time_issue_h = (t_obs_cross - t_first_issue_crossing) in hours (operational warning time).
      - FPVD_ft = (max_pred_in_window - max_obs_in_window) in ft (negative = peak underprediction).
      - Peak_timing_err_h = (t_pred_peak - t_obs_peak) in hours (0 = exact peak hour).
    """
    base = pd.read_csv(PRED_DIR / "test_predictions_h6.csv", index_col=0, parse_dates=True)
    obs_series = base["stage_at_issue_ft"].dropna()
    eps = M.episodes(obs_series, 29.0, min_gap_h=48)

    out = {"n_episodes": len(eps), "thresholds_ft": [29.0, 31.0, 32.0, 34.0], "events": []}
    for ep in eps:
        ev_rec = {
            "event_id": f"EVT_{ep['crest_time']:%Y_%m_%d}",
            "start_utc": str(ep["start"]),
            "end_utc": str(ep["end"]),
            "crest_time_utc": str(ep["crest_time"]),
            "observed_crest_ft": float(ep["crest_value"]),
            "hours_ge_29ft": int(ep["hours_above"]),
            "by_horizon": {},
        }
        for h in HORIZONS:
            T = pd.read_csv(PRED_DIR / f"test_predictions_h{h}.csv", index_col=0, parse_dates=True)
            # Align by target verification time = issue_time + h hours
            T["target_time_utc"] = T.index + pd.Timedelta(hours=h)
            w = T[
                (T["target_time_utc"] >= ep["start"] - pd.Timedelta(hours=48))
                & (T["target_time_utc"] <= ep["end"] + pd.Timedelta(hours=24))
            ].dropna(subset=["obs_target_ft", "pred_hybrid", "pred_persistence"])

            if w.empty:
                continue

            obs_peak_idx = w["obs_target_ft"].idxmax()
            obs_peak_time = w.loc[obs_peak_idx, "target_time_utc"]
            obs_peak_val = float(w.loc[obs_peak_idx, "obs_target_ft"])

            hyb_peak_idx = w["pred_hybrid"].idxmax()
            hyb_peak_time = w.loc[hyb_peak_idx, "target_time_utc"]
            hyb_peak_val = float(w.loc[hyb_peak_idx, "pred_hybrid"])

            pers_peak_idx = w["pred_persistence"].idxmax()
            pers_peak_val = float(w.loc[pers_peak_idx, "pred_persistence"])

            h_rec = {
                "window_hours": int(len(w)),
                "window_rmse_hybrid_ft": M.rmse(w["obs_target_ft"] - w["pred_hybrid"]),
                "window_rmse_persistence_ft": M.rmse(w["obs_target_ft"] - w["pred_persistence"]),
                "obs_peak_ft": obs_peak_val,
                "hyb_peak_ft": hyb_peak_val,
                "FPVD_hybrid_ft": float(hyb_peak_val - obs_peak_val),
                "FPVD_persistence_ft": float(pers_peak_val - obs_peak_val),
                "peak_timing_err_hybrid_h": float((hyb_peak_time - obs_peak_time) / pd.Timedelta(hours=1)),
                "thresholds": {},
            }

            for thr in (29.0, 31.0, 32.0, 34.0):
                if obs_peak_val < thr:
                    continue
                obs_hit = w[w["obs_target_ft"] >= thr]
                t_obs_cross = obs_hit["target_time_utc"].iloc[0]

                thr_rec = {"threshold_ft": thr, "obs_first_crossing_utc": str(t_obs_cross)}
                for col, label in (
                    ("pred_hybrid", "hybrid_point"),
                    ("hy_hi_aci", "hybrid_upper90"),
                    ("pred_persistence", "persistence"),
                ):
                    pred_hit = w[w[col] >= thr]
                    if len(pred_hit):
                        t_pred_target = pred_hit["target_time_utc"].iloc[0]
                        t_pred_issue = pred_hit.index[0]
                        cvpd_h = float((t_obs_cross - t_pred_target) / pd.Timedelta(hours=1))
                        lead_issue_h = float((t_obs_cross - t_pred_issue) / pd.Timedelta(hours=1))
                    else:
                        cvpd_h, lead_issue_h = None, None
                    thr_rec[label] = {
                        "CVPD_target_h": cvpd_h,
                        "lead_time_issue_h": lead_issue_h,
                    }
                h_rec["thresholds"][f"{thr:.1f}ft"] = thr_rec
            ev_rec["by_horizon"][f"h_{h}h"] = h_rec
        out["events"].append(ev_rec)
    return out


def compute_uq_sensitivity() -> dict:
    """
    3-point sensitivity analysis (answering threshold/hyperparameter justification):
      1. CQR ACI step-size gamma in {0.010, 0.025 (prod), 0.050} for CQR horizons (+1/+3/+6/+12h).
      2. Mondrian stage bins: 3-bin vs. 4-bin (prod) vs. 5-bin across all 5 horizons.
    """
    sens = {"cqr_gamma_sweep": {}, "mondrian_bin_sweep": {}}

    # 1. CQR gamma sweep using saved conformal_cqr_h*.json + quantile_lo/hi_h*.joblib
    df = build_hourly_dataset()
    idx = df.index
    Xb = build_base_features(df)
    phys = PhysicalRoutingModel.load(MODEL_DIR / "physical_model.json")
    qf = QPF.load_or_build_qpf_features(idx, BASE_DIR)

    for h in CQR_HORIZONS:
        cqr_path = MODEL_DIR / f"conformal_cqr_h{h}.json"
        qlo_path = MODEL_DIR / f"quantile_lo_h{h}.joblib"
        qhi_path = MODEL_DIR / f"quantile_hi_h{h}.joblib"
        if not (cqr_path.exists() and qlo_path.exists() and qhi_path.exists()):
            continue

        cqr = cf.ConformalizedQuantileRegression.from_dict(json.loads(cqr_path.read_text(encoding="utf-8")))
        m_qlo = joblib.load(qlo_path)
        m_qhi = joblib.load(qhi_path)

        Xp = add_physics_features(Xb, df, phys, h)
        use_qpf = (qf is not None) and (h in QPF.QPF_PROMOTED_HORIZONS)
        X_prod = pd.concat([Xp[FEATURE_SETS["M5_Full_Physics_Informed"]], qf], axis=1) if use_qpf else Xp[FEATURE_SETS["M5_Full_Physics_Informed"]]

        y = make_target(df, h)
        mk = _split_masks(idx, y, h)
        te = mk["test"]
        cur = df["gue_h"]
        obs_te = df["gue_h_raw"].shift(-h)[te].to_numpy()
        T_saved = pd.read_csv(PRED_DIR / f"test_predictions_h{h}.csv", index_col=0, parse_dates=True)
        hy_te = T_saved["pred_hybrid"].to_numpy()

        raw_qlo = (cur + m_qlo.predict(X_prod))[te].to_numpy()
        raw_qhi = (cur + m_qhi.predict(X_prod))[te].to_numpy()
        qlo_te = np.minimum(raw_qlo, raw_qhi)
        qhi_te = np.maximum(raw_qlo, raw_qhi)

        ok = np.isfinite(obs_te) & np.isfinite(hy_te)
        fl = ok & (obs_te >= 29.0)

        sens["cqr_gamma_sweep"][f"h_{h}h"] = {}
        for gamma in (0.010, 0.025, 0.050):
            lo, hi, _ = cf.aci_cqr_intervals(
                cqr,
                obs_te,
                np.nan_to_num(qlo_te, nan=0.0),
                np.nan_to_num(qhi_te, nan=0.0),
                h,
                stage_test=np.nan_to_num(hy_te, nan=0.0),
                alpha=0.10,
                gamma=gamma,
            )
            lo = np.minimum(lo, hy_te)
            hi = np.maximum(hi, hy_te)
            sens["cqr_gamma_sweep"][f"h_{h}h"][f"gamma_{gamma:.3f}"] = {
                "gamma": gamma,
                "is_prod": bool(abs(gamma - 0.025) < 1e-9),
                "overall_PICP": cf.coverage(obs_te[ok], lo[ok], hi[ok]),
                "overall_Width_ft": float(np.nanmean(hi[ok] - lo[ok])),
                "overall_Winkler_ft": _winkler_score(obs_te[ok], lo[ok], hi[ok]),
                "flood29_PICP": cf.coverage(obs_te[fl], lo[fl], hi[fl]),
                "flood29_Width_ft": float(np.nanmean(hi[fl] - lo[fl])),
                "flood29_Winkler_ft": _winkler_score(obs_te[fl], lo[fl], hi[fl]),
            }

    # 2. Mondrian bin sweep (3-bin vs 4-bin prod vs 5-bin) using calibration_predictions + test_predictions
    bin_configs = {
        "3bin_coarse": (-np.inf, 15.0, 29.0, np.inf),
        "4bin_prod": (-np.inf, 8.0, 18.0, 29.0, np.inf),
        "5bin_fine": (-np.inf, 8.0, 15.0, 24.0, 31.0, np.inf),
    }
    for h in HORIZONS:
        V = pd.read_csv(PRED_DIR / f"calibration_predictions_h{h}.csv")
        T = pd.read_csv(PRED_DIR / f"test_predictions_h{h}.csv", index_col=0, parse_dates=True)
        obs_te = T["obs_target_ft"].to_numpy()
        hy_te = T["pred_hybrid"].to_numpy()
        ok = np.isfinite(obs_te) & np.isfinite(hy_te)
        fl = ok & (obs_te >= 29.0)

        sens["mondrian_bin_sweep"][f"h_{h}h"] = {}
        for bname, edges in bin_configs.items():
            mond = cf.MondrianConformal(bins=edges, min_bin_n=30).fit(
                V["obs_target_ft"].to_numpy(), V["pred_hybrid"].to_numpy()
            )
            lo, hi, _ = cf.aci_intervals(mond, obs_te, np.nan_to_num(hy_te, nan=0.0), h, alpha=0.10)
            sens["mondrian_bin_sweep"][f"h_{h}h"][bname] = {
                "edges": [None if not np.isfinite(e) else float(e) for e in edges],
                "overall_PICP": cf.coverage(obs_te[ok], lo[ok], hi[ok]),
                "overall_Width_ft": float(np.nanmean(hi[ok] - lo[ok])),
                "flood29_PICP": cf.coverage(obs_te[fl], lo[fl], hi[fl]),
                "flood29_Width_ft": float(np.nanmean(hi[fl] - lo[fl])),
                "flood29_Winkler_ft": _winkler_score(obs_te[fl], lo[fl], hi[fl]),
            }
    return sens


def write_tables(slice_out: dict, uq_out: dict, sens_out: dict) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    rows3 = []
    for h in HORIZONS:
        hk = f"h_{h}h"
        ov = slice_out[hk]["Overall"]["hybrid"]
        fl = slice_out[hk]["Flood_ge_29ft"]["hybrid"]
        ac = slice_out[hk].get("RIOC1_Action_ge_31ft", {}).get("hybrid", {})
        rows3.append({
            "Horizon": f"+{h}h",
            "All RMSE (ft)": ov["RMSE_ft"],
            "All NSE": ov["NSE"],
            "All KGE": ov["KGE"],
            ">=29ft RMSE (ft)": fl["RMSE_ft"],
            ">=29ft MAE (ft)": fl["MAE_ft"],
            ">=29ft NSE": fl["NSE"],
            ">=31ft Action RMSE (ft)": ac.get("RMSE_ft", np.nan),
        })
    t3 = pd.DataFrame(rows3)
    t3.to_csv(TAB_DIR / "table3_flood_slice_metrics.csv", index=False)
    (TAB_DIR / "table3_flood_slice_metrics.tex").write_text(
        t3.to_latex(
            index=False,
            escape=True,
            float_format="%.3f",
            caption="HydroAudit-Hybrid v8 Out-of-Sample Accuracy: Full-Period vs. High-Water and Flood Regimes.",
            label="tab:flood_slice",
        ),
        encoding="utf-8",
    )

    rows4 = []
    for h in HORIZONS:
        hk = f"h_{h}h"
        ov = uq_out[hk]["Overall"]["aci"]
        fl = uq_out[hk]["Flood_ge_29ft"]["aci"]
        rows4.append({
            "Horizon": f"+{h}h",
            "Method": "ACI-CQR" if h in CQR_HORIZONS else "ACI-Sym",
            "All PICP": ov["PICP"],
            "All Width (ft)": ov["Mean_Width_ft"],
            "All PINAW": ov["PINAW"],
            ">=29ft PICP": fl["PICP"],
            ">=29ft Width (ft)": fl["Mean_Width_ft"],
            ">=29ft Winkler (ft)": fl["Winkler_90_ft"],
        })
    t4 = pd.DataFrame(rows4)
    t4.to_csv(TAB_DIR / "table4_uq_calibration.csv", index=False)
    (TAB_DIR / "table4_uq_calibration.tex").write_text(
        t4.to_latex(
            index=False,
            escape=True,
            float_format="%.3f",
            caption="90\\% Conformal Prediction Interval Calibration (PICP, Width, PINAW, Winkler Score) Across Regimes.",
            label="tab:uq_calibration",
        ),
        encoding="utf-8",
    )


def main() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[02] Computing flood-slice metrics & UQ calibration (PICP/PINAW/Winkler) ...")
    slice_out, uq_out = compute_flood_slice_and_uq()
    print("[02] Computing Albared et al. (2024) CVPD & FPVD across test flood episodes ...")
    cvpd_out = compute_cvpd_and_fpvd()
    print("[02] Running CQR gamma & Mondrian bin sensitivity sweeps ...")
    sens_out = compute_uq_sensitivity()

    result = _clean({
        "flood_slice_metrics": slice_out,
        "uq_calibration": uq_out,
        "cvpd_fpvd_events": cvpd_out,
        "uq_sensitivity": sens_out,
    })
    out_path = OUT_DIR / "02_flood_slice_cvpd_uq_sensitivity.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_tables(slice_out, uq_out, sens_out)
    print(f"[02] Saved {out_path}")
    return result


if __name__ == "__main__":
    main()
