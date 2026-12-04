#!/usr/bin/env python3
"""
IEEE Conference Result Module 01: Dataset Summary (Table I) & Formal Statistical Tests.

Computes directly from HydroAudit-Hybrid v8 repo artifacts (zero hardcoding):
  1. Full-record & chronological split summary (Train / WY2024 Cal / Test) with missingness %,
     stage quantiles (min, median, p95, max), and threshold exceedance counts
     (>=15 ft high water, >=29 ft flood slice, >=31.0 ft RIOC1 Action, >=34.0 ft RIOC1 Minor).
  2. Newey-West HAC Diebold-Mariano (DM) tests + 500-resample moving-block bootstrap 95% CIs
     across all 5 horizons (+1h, +3h, +6h, +12h, +24h) comparing v8 Hybrid vs. Persistence,
     Physical Muskingum+Rating, and HistGBDT (M4).
  3. 1,015-cycle CNRFC RIOC1 causal blend significance (DM + paired block-bootstrap 95% CIs
     including the >=29 ft flood regime) for Blend vs. CNRFC RIOC1 and Blend vs. Standalone Hybrid.

Outputs:
  - reports/ieee_conference/01_dataset_and_stat_tests.json
  - reports/ieee_conference/tables/table1_dataset_summary.{csv,tex}
  - reports/ieee_conference/tables/table2_stat_tests_and_blend.{csv,tex}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.loader import BASE_DIR, build_hourly_dataset
from src.early_warning import nws_blend as NB
from src.early_warning import nws_comparison as NC
from src.models import metrics as M
from src.models.train_and_evaluate import TEST_START, TRAIN_END, VAL_END, VAL_START

OUT_DIR = BASE_DIR / "reports" / "ieee_conference"
TAB_DIR = OUT_DIR / "tables"
PRED_DIR = BASE_DIR / "reports" / "predictions"
HORIZONS = (1, 3, 6, 12, 24)

# Official NWS/CNRFC RIOC1 (USGS 11467000 Hacienda Bridge) thresholds + high-water slice
THRESHOLDS = {
    "high_water_15ft": 15.0,
    "flood_slice_29ft": 29.0,
    "rioc1_action_31ft": 31.0,
    "rioc1_minor_34ft": 34.0,
}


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


def _paired_bootstrap_rmse_diff(
    obs: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    block: int = 24,
    n_boot: int = 500,
    seed: int = 42,
) -> dict:
    """Paired moving-block bootstrap 95% CI for RMSE(A) - RMSE(B) and % reduction."""
    obs = np.asarray(obs, float)
    a = np.asarray(pred_a, float)
    b = np.asarray(pred_b, float)
    ok = np.isfinite(obs) & np.isfinite(a) & np.isfinite(b)
    obs, a, b = obs[ok], a[ok], b[ok]
    n = len(obs)
    if n < 5:
        return {"n": int(n), "rmse_a": None, "rmse_b": None, "diff_ft": None, "ci95_diff_ft": [None, None], "pct_change": None}

    eff_block = min(block, max(1, n // 3))
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / eff_block))
    diffs = []
    pcts = []
    for _ in range(n_boot):
        if eff_block == 1:
            idx = rng.integers(0, n, n)
        else:
            starts = rng.integers(0, max(n - eff_block + 1, 1), nb)
            idx = np.concatenate([np.arange(s, min(s + eff_block, n)) for s in starts])[:n]
        ra = M.rmse(obs[idx] - a[idx])
        rb = M.rmse(obs[idx] - b[idx])
        diffs.append(ra - rb)
        pcts.append(100.0 * (ra - rb) / rb if rb > 1e-12 else np.nan)

    ra_pt = M.rmse(obs - a)
    rb_pt = M.rmse(obs - b)
    return {
        "n": int(n),
        "rmse_a": ra_pt,
        "rmse_b": rb_pt,
        "diff_ft": float(ra_pt - rb_pt),
        "ci95_diff_ft": [float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5))],
        "pct_change": float(100.0 * (ra_pt - rb_pt) / rb_pt) if rb_pt > 1e-12 else None,
        "ci95_pct_change": [float(np.nanpercentile(pcts, 2.5)), float(np.nanpercentile(pcts, 97.5))],
        "block_len": int(eff_block),
        "n_boot": int(n_boot),
    }


def compute_dataset_summary(df: pd.DataFrame) -> dict:
    """Compute Table I summary across Full, Train, Calibration (WY2024), and Test splits."""
    splits = {
        "Full_Record": df,
        "Train_Split": df.loc[:TRAIN_END],
        "Calibration_WY2024": df.loc[VAL_START:VAL_END],
        "Test_Split": df.loc[TEST_START:],
    }
    out = {}
    for name, sub in splits.items():
        s = sub["gue_h_raw"].dropna()
        rec = {
            "start_utc": str(sub.index.min()),
            "end_utc": str(sub.index.max()),
            "total_hours": int(len(sub)),
            "valid_target_hours": int(len(s)),
            "missing_pct": {
                col: round(float(sub[col].isna().mean() * 100.0), 3)
                for col in ("gue_h_raw", "hea_h", "hop_h", "cal_h", "rain_mm")
                if col in sub.columns
            },
            "stage_ft": {
                "min": float(s.min()),
                "median": float(s.median()),
                "mean": float(s.mean()),
                "p95": float(s.quantile(0.95)),
                "p99": float(s.quantile(0.99)),
                "max": float(s.max()),
            },
            "exceedances": {},
        }
        for tname, tval in THRESHOLDS.items():
            eps = M.episodes(sub["gue_h_raw"], tval)
            rec["exceedances"][tname] = {
                "threshold_ft": tval,
                "hours": int((s >= tval).sum()),
                "pct_of_valid": round(float((s >= tval).mean() * 100.0), 3),
                "n_episodes": int(len(eps)),
            }
        out[name] = rec
    return out


def compute_standalone_stat_tests() -> dict:
    """DM tests + block-bootstrap 95% CIs on test_predictions_h*.csv across all 5 horizons."""
    out = {}
    for h in HORIZONS:
        df = pd.read_csv(PRED_DIR / f"test_predictions_h{h}.csv", index_col=0, parse_dates=True)
        ok = (
            np.isfinite(df["obs_target_ft"])
            & np.isfinite(df["pred_hybrid"])
            & np.isfinite(df["pred_persistence"])
            & np.isfinite(df["pred_physical"])
            & np.isfinite(df["pred_histgbdt"])
        )
        E = df.loc[ok]
        obs = E["obs_target_ft"].to_numpy()
        hyb = E["pred_hybrid"].to_numpy()
        pers = E["pred_persistence"].to_numpy()
        phys = E["pred_physical"].to_numpy()
        hist = E["pred_histgbdt"].to_numpy()

        h_res = {}
        regimes = {
            "Overall": np.ones(len(obs), bool),
            "High_Water_ge_15ft": obs >= 15.0,
            "Flood_ge_29ft": obs >= 29.0,
            "RIOC1_Action_ge_31ft": obs >= 31.0,
        }
        for rname, mask in regimes.items():
            if mask.sum() < 5:
                continue
            o, yh, yp, yph, yhb = obs[mask], hyb[mask], pers[mask], phys[mask], hist[mask]
            blk = 72 if rname == "Overall" else (48 if rname == "High_Water_ge_15ft" else 12)
            r_dict = {
                "n": int(mask.sum()),
                "rmse_ft": {
                    "persistence": M.rmse(o - yp),
                    "physical": M.rmse(o - yph),
                    "histgbdt": M.rmse(o - yhb),
                    "hybrid": M.rmse(o - yh),
                },
                "dm_vs_persistence": dict(zip(("dm_stat", "p_value"), M.diebold_mariano(o - yh, o - yp, h))),
                "dm_vs_physical": dict(zip(("dm_stat", "p_value"), M.diebold_mariano(o - yh, o - yph, h))),
                "dm_vs_histgbdt": dict(zip(("dm_stat", "p_value"), M.diebold_mariano(o - yh, o - yhb, h))),
                "boot95_hybrid_vs_persistence": _paired_bootstrap_rmse_diff(o, yh, yp, block=blk, n_boot=500),
                "boot95_hybrid_vs_histgbdt": _paired_bootstrap_rmse_diff(o, yh, yhb, block=blk, n_boot=500),
            }
            h_res[rname] = r_dict
        out[f"h_{h}h"] = h_res
    return out


def compute_cnrfc_blend_stat_tests(df: pd.DataFrame) -> dict:
    """Re-run causal CNRFC RIOC1 blend pairs to get DM p-values + paired bootstrap 95% CIs on all slices."""
    src_dir = BASE_DIR / "data" / "raw" / "cnrfc_deterministic"
    if not src_dir.exists():
        # Fall back to saved nws_blend_evaluation.json if raw archive not present
        saved = BASE_DIR / "reports" / "nws_blend_evaluation.json"
        if saved.exists():
            return {"source": "saved_nws_blend_evaluation.json", "data": json.loads(saved.read_text(encoding="utf-8"))}
        return {"source": "missing", "error": f"{src_dir} not found"}

    nws = NC.load_archive(src_dir, point=NC.USGS_11467000_CNRFC_POINT, param="QINE")
    rc = NC.fit_empirical_rating_curve(df.loc[:"2023-09-30 23:00", "gue_q"], df.loc[:"2023-09-30 23:00", "gue_h_raw"])
    nws["stage_ft"] = NC.apply_rating_curve(rc, nws["q_cfs"])

    ours = {}
    for h in NC.HORIZONS:
        d = pd.read_csv(PRED_DIR / f"test_predictions_h{h}.csv")
        tcol = [c for c in d.columns if "issue" in c.lower() or "time" in c.lower()][0]
        d[tcol] = pd.to_datetime(d[tcol])
        ours[h] = d.set_index(tcol)

    pairs = NC.build_pairs(nws, ours, df["gue_h_raw"])
    paired_df, summary = NB.causal_expanding_blend(pairs, min_warmup=30)

    detailed = {"source": "live_cnrfc_deterministic", "n_total_pairs": int(len(paired_df)), "by_horizon": {}}
    for h in HORIZONS:
        g = paired_df[paired_df["h"] == h].sort_values("issue_time_utc").reset_index(drop=True)
        ev = g.iloc[30:].copy() if len(g) > 30 else g.copy()
        h_rec = {
            "n_eval": int(len(ev)),
            "mean_weight_hybrid": float(ev["blend_weight_hybrid"].mean()),
            "final_weight_hybrid": float(ev["blend_weight_hybrid"].iloc[-1]),
            "regimes": {},
        }
        for rname, mask in (
            ("all", np.ones(len(ev), bool)),
            ("obs_ge15", (ev["obs"] >= 15.0).to_numpy()),
            ("obs_ge29", (ev["obs"] >= 29.0).to_numpy()),
        ):
            if mask.sum() < 5:
                continue
            o = ev["obs"].to_numpy()[mask]
            hy = ev["ours"].to_numpy()[mask]
            nw = ev["nws"].to_numpy()[mask]
            bl = ev["blend"].to_numpy()[mask]
            pe = ev["persistence"].to_numpy()[mask]
            dm_lag = max(int(h) // 6, 1)
            dm_bl_nw, p_bl_nw = M.diebold_mariano(o - bl, o - nw, dm_lag)
            dm_bl_hy, p_bl_hy = M.diebold_mariano(o - bl, o - hy, dm_lag)
            blk = 12 if rname == "all" else (6 if rname == "obs_ge15" else 2)
            h_rec["regimes"][rname] = {
                "n": int(mask.sum()),
                "rmse_hybrid": M.rmse(o - hy),
                "rmse_nws": M.rmse(o - nw),
                "rmse_blend": M.rmse(o - bl),
                "rmse_persistence": M.rmse(o - pe),
                "dm_blend_vs_nws": {"dm_stat": dm_bl_nw, "p_value": p_bl_nw},
                "dm_blend_vs_hybrid": {"dm_stat": dm_bl_hy, "p_value": p_bl_hy},
                "boot95_blend_vs_nws": _paired_bootstrap_rmse_diff(o, bl, nw, block=blk, n_boot=500),
                "boot95_blend_vs_hybrid": _paired_bootstrap_rmse_diff(o, bl, hy, block=blk, n_boot=500),
            }
        detailed["by_horizon"][f"h_{h}h"] = h_rec
    return detailed


def write_tables(ds_summary: dict, blend_stats: dict) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    # Table I: Dataset & Chronological Split Summary
    rows1 = []
    labels = {
        "Full_Record": "Full Record",
        "Train_Split": "Train (<=WY2023)",
        "Calibration_WY2024": "Calibration (WY2024)",
        "Test_Split": "Test (WY2025-2027)",
    }
    for key, label in labels.items():
        r = ds_summary[key]
        rows1.append({
            "Split": label,
            "Period (UTC)": f"{r['start_utc'][:10]} to {r['end_utc'][:10]}",
            "Hours": r["total_hours"],
            "Missing (%)": r["missing_pct"].get("gue_h_raw", np.nan),
            "Min/Med/P95/Max (ft)": (
                f"{r['stage_ft']['min']:.1f} / {r['stage_ft']['median']:.1f} / "
                f"{r['stage_ft']['p95']:.1f} / {r['stage_ft']['max']:.1f}"
            ),
            ">=29 ft (h / ep)": f"{r['exceedances']['flood_slice_29ft']['hours']} / {r['exceedances']['flood_slice_29ft']['n_episodes']}",
            ">=31 ft Action (h)": r["exceedances"]["rioc1_action_31ft"]["hours"],
            ">=34 ft Minor (h)": r["exceedances"]["rioc1_minor_34ft"]["hours"],
        })
    t1 = pd.DataFrame(rows1)
    t1.to_csv(TAB_DIR / "table1_dataset_summary.csv", index=False)
    (TAB_DIR / "table1_dataset_summary.tex").write_text(
        t1.to_latex(
            index=False,
            escape=True,
            caption="Russian River (USGS 11467000 / CNRFC RIOC1) Hourly Dataset and Zero-Leakage Split Summary.",
            label="tab:dataset_summary",
        ),
        encoding="utf-8",
    )

    # Table II: CNRFC RIOC1 Blend & Statistical Significance
    rows2 = []
    by_h = blend_stats.get("by_horizon", {})
    for h in HORIZONS:
        hk = f"h_{h}h"
        if hk not in by_h:
            continue
        hv = by_h[hk]
        regs = hv.get("regimes", {})
        fl = regs.get("obs_ge29", {})
        al = regs.get("all", {})
        b_vs_n = fl.get("boot95_blend_vs_nws", {})
        ci = b_vs_n.get("ci95_diff_ft", [None, None])
        ci_str = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci[0] is not None else "n/a"
        p_all = al.get("dm_blend_vs_nws", {}).get("p_value")
        rows2.append({
            "Horizon": f"+{h}h",
            "w_hyb": round(hv["mean_weight_hybrid"], 3),
            "All: Hyb/NWS/Blend (ft)": (
                f"{al.get('rmse_hybrid', np.nan):.3f} / {al.get('rmse_nws', np.nan):.3f} / {al.get('rmse_blend', np.nan):.3f}"
            ),
            "DM p (All vs NWS)": f"{p_all:.2e}" if p_all is not None else "n/a",
            ">=29ft: Hyb/NWS/Blend (ft)": (
                f"{fl.get('rmse_hybrid', np.nan):.3f} / {fl.get('rmse_nws', np.nan):.3f} / {fl.get('rmse_blend', np.nan):.3f}"
            ),
            "Delta vs NWS (%)": f"{b_vs_n.get('pct_change', np.nan):+.1f}%" if b_vs_n.get("pct_change") is not None else "n/a",
            "Boot 95% CI (>=29ft, ft)": ci_str,
        })
    if rows2:
        t2 = pd.DataFrame(rows2)
        t2.to_csv(TAB_DIR / "table2_stat_tests_and_blend.csv", index=False)
        (TAB_DIR / "table2_stat_tests_and_blend.tex").write_text(
            t2.to_latex(
                index=False,
                escape=True,
                caption="Causal Expanding-Window Blend vs. Official CNRFC RIOC1 Forecasts (983--985 Post-Warmup Cycles) with HAC Diebold-Mariano p-Values and Paired Block-Bootstrap 95\\% CIs.",
                label="tab:cnrfc_blend_stats",
            ),
            encoding="utf-8",
        )


def main() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[01] Loading hourly dataset from data/raw ...")
    df = build_hourly_dataset()
    ds_summary = compute_dataset_summary(df)
    print("[01] Computing standalone DM tests & moving-block bootstrap 95% CIs ...")
    standalone_stats = compute_standalone_stat_tests()
    print("[01] Computing 1,015-cycle CNRFC RIOC1 blend DM + paired bootstrap 95% CIs ...")
    blend_stats = compute_cnrfc_blend_stat_tests(df)

    result = _clean({
        "dataset_summary": ds_summary,
        "standalone_stat_tests": standalone_stats,
        "cnrfc_blend_stat_tests": blend_stats,
    })
    out_path = OUT_DIR / "01_dataset_and_stat_tests.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_tables(ds_summary, blend_stats)
    print(f"[01] Saved {out_path}")
    return result


if __name__ == "__main__":
    main()
