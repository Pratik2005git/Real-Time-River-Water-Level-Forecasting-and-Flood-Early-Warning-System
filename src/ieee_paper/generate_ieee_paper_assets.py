#!/usr/bin/env python3
"""Paper tables (CSV + LaTeX) and figures (PNG + SVG), computed from reports/ and saved predictions."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.loader import BASE_DIR
from src.early_warning.event_evaluator import load_test_predictions
from src.models import train_and_evaluate as T

OUT = BASE_DIR / "ieee_paper_assets"
REP = BASE_DIR / "reports"
HS = (1, 3, 6, 12, 24)
COL = {"pers": "#64748b", "hist": "#d97706", "phys": "#7c3aed", "hyb": "#059669"}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 130})


def _save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT / "figures" / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _tex(df: pd.DataFrame, caption: str, label: str, path):
    path.write_text(df.to_latex(index=False, escape=True, caption=caption, label=label, float_format="%.3f", na_rep="n/a"), encoding="utf-8")


def tables(S, ev, ro):
    rows = []
    for h in HS:
        H = S["horizons"][f"h_{h}h"]
        for key, nm in (("pers", "Persistence"), ("hist", "HistGBDT"), ("phys", "Muskingum+rating"), ("hyb", "Hybrid")):
            m = H["models"][T.NAMES[key]]["regression_by_regime"]
            rows.append({"Horizon": f"+{h}h", "Model": nm, "RMSE all (ft)": m["Overall"]["RMSE_ft"], "RMSE >=15 ft": m["High_Water_ge_15ft"]["RMSE_ft"],
                         "RMSE >=29 ft": m["Flood_Stages_ge_29ft"]["RMSE_ft"], "KGE": m["Overall"]["KGE"]})
    t1 = pd.DataFrame(rows); t1.to_csv(OUT / "tables" / "table1_multi_horizon_benchmark.csv", index=False)
    _tex(t1, f"Out-of-sample benchmark, test period {S['meta']['test_period_utc'][0][:10]} onward (n={S['horizons']['h_6h']['n_test_rows']} hours; {S['horizons']['h_6h']['n_ge29']} hours >=29 ft in 3 storms).", "tab:bench", OUT / "tables" / "table1_multi_horizon_benchmark.tex")
    abl = []
    for name in S["horizons"]["h_6h"]["ablations"]:
        r = {"Model": name}
        for h in (6, 12):
            a = S["horizons"][f"h_{h}h"]["ablations"][name]
            r[f"+{h}h RMSE all"] = a["Overall"]["RMSE_ft"]; r[f"+{h}h RMSE >=29"] = a["Flood_Stages_ge_29ft"]["RMSE_ft"]
        abl.append(r)
    t2 = pd.DataFrame(abl); t2.to_csv(OUT / "tables" / "table2_ablation.csv", index=False)
    _tex(t2, "Feature-group ablation (same hyper-parameters, test period).", "tab:abl", OUT / "tables" / "table2_ablation.tex")
    e3 = [{"Event": e["id"].replace("EVT_TEST_", ""), "Crest (ft)": e["observed_crest_ft"], "RMSE hyb +6h": e["by_horizon"]["h_6h"]["rmse_hybrid_ft"], "RMSE pers +6h": e["by_horizon"]["h_6h"]["rmse_persistence_ft"],
           "Lead 32 ft hyb (h)": e["by_horizon"]["h_6h"].get("lead_time_hours_hybrid_point"), "Lead 32 ft upper90 (h)": e["by_horizon"]["h_6h"].get("lead_time_hours_hybrid_upper90")} for e in ev["events"]]
    t3 = pd.DataFrame(e3); t3.to_csv(OUT / "tables" / "table3_flood_episodes.csv", index=False)
    _tex(t3, "Test-period flood episodes (observed stage >=29 ft).", "tab:events", OUT / "tables" / "table3_flood_episodes.tex")
    r4 = [{"Horizon": f"+{h}h", "Folds": len(v["folds"]), "n >=29 ft": v["pooled"]["n_ge29"], "RMSE>=29 pers": v["pooled"]["rmse_ge29"]["pers"], "RMSE>=29 HistGBDT": v["pooled"]["rmse_ge29"]["hist"],
           "RMSE>=29 hybrid": v["pooled"]["rmse_ge29"]["hyb"], "p hybrid vs HistGBDT (>=15 ft)": v["pooled"]["dm_hybrid_vs_histgbdt_ge15"]["p_value"]} for h, v in ((6, ro["h_6h"]), (12, ro["h_12h"]))]
    t4 = pd.DataFrame(r4); t4.to_csv(OUT / "tables" / "table4_rolling_origin.csv", index=False)
    _tex(t4, "Expanding-window evaluation by water year (WY2021-WY2027).", "tab:rolling", OUT / "tables" / "table4_rolling_origin.tex")


def figures(S, ev, ro):
    # fig1 pipeline diagram
    fig, ax = plt.subplots(figsize=(9, 2.6)); ax.axis("off")
    boxes = ["USGS IV 15-min\n(6 gauges)\n+ ASOS rain", "SHA-256 check\nUTC hourly grid\ncausal ffill<=6h", "Causal features\n+ Muskingum/rating\nphysics features", "HistGBDT\n(per horizon)", "Mondrian conformal\n+ ACI (90%)", "API / dashboard\nabstain & degrade"]
    for i, b in enumerate(boxes):
        ax.text(i * 1.65 + .6, .5, b, ha="center", va="center", fontsize=8, bbox=dict(boxstyle="round,pad=.4", fc="#e0f2fe", ec="#0284c7"))
        if i < len(boxes) - 1:
            ax.annotate("", xy=(i * 1.65 + 1.3, .5), xytext=(i * 1.65 + 1.05, .5), arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(0, 10.5); ax.set_ylim(0, 1); _save(fig, "fig1_pipeline")
    # fig2 RMSE by horizon
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, reg, ttl in zip(axs, ("Overall", "Flood_Stages_ge_29ft"), ("All hours", "Observed stage >= 29 ft")):
        w = .2
        for i, (k, nm) in enumerate((("pers", "Persistence"), ("hist", "HistGBDT"), ("phys", "Muskingum+rating"), ("hyb", "Hybrid"))):
            ax.bar(np.arange(5) + (i - 1.5) * w, [S["horizons"][f"h_{h}h"]["models"][T.NAMES[k]]["regression_by_regime"][reg]["RMSE_ft"] for h in HS], w, label=nm, color=COL[k])
        ax.set_xticks(range(5)); ax.set_xticklabels([f"+{h}h" for h in HS]); ax.set_yscale("log"); ax.set_ylabel("RMSE (ft, log)"); ax.set_title(ttl)
    axs[0].legend(fontsize=7); _save(fig, "fig2_rmse_by_horizon")
    # fig3 Feb 2025 hydrograph with ACI band
    P = load_test_predictions(6); w = P["2025-02-02":"2025-02-09"]
    tt = w.index + pd.Timedelta(hours=6)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.fill_between(tt, w["hy_lo_aci"], w["hy_hi_aci"], color="#059669", alpha=.18, label="90% ACI interval")
    ax.plot(tt, w["obs_target_ft"], c="#0284c7", lw=2, label="Observed"); ax.plot(tt, w["pred_hybrid"], c="#059669", lw=1.4, label="Hybrid (+6h)")
    ax.plot(tt, w["pred_persistence"], c="#64748b", ls="--", lw=1.2, label="Persistence"); ax.axhline(32, c="#d97706", ls=":", lw=1)
    ax.set_ylabel("Guerneville stage (ft)"); ax.set_title("Feb 2025 storm: +6h forecasts verified at target time"); ax.legend(fontsize=7); fig.autofmt_xdate(); _save(fig, "fig3_feb2025_hydrograph")
    # fig4 lag profiles
    A = json.loads((REP / "analysis" / "dataset_analysis.json").read_text())["lag_analysis"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for k, c in (("hea_to_gue", "#059669"), ("hop_to_gue", "#0284c7"), ("hop_to_hea", "#7c3aed")):
        v = A[k]["lag_profile_0_to_24h"]; ax.plot([int(x) for x in v], list(v.values()), marker="o", c=c, label=f"{k.replace('_to_', '->')} (best {A[k]['optimal_lag_hours']} h)")
    ax.set_xlabel("Lag (h)"); ax.set_ylabel("Pearson r"); ax.legend(fontsize=7); _save(fig, "fig4_lag_profiles")
    # fig5 ablation + coverage
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ab = S["horizons"]["h_6h"]["ablations"]; names = list(ab)
    axs[0].barh(range(len(names)), [ab[n]["Flood_Stages_ge_29ft"]["RMSE_ft"] for n in names], color="#059669"); axs[0].set_yticks(range(len(names))); axs[0].set_yticklabels([n.split("_")[0] + " " + "_".join(n.split("_")[1:])[:22] for n in names], fontsize=7)
    axs[0].set_xlabel("+6h RMSE, stage >= 29 ft (ft)"); axs[0].set_title("Ablation")
    for reg, c in (("Overall", "#0284c7"), ("High_Water_ge_15ft", "#d97706"), ("Flood_Stages_ge_29ft", "#dc2626")):
        axs[1].plot(range(5), [S["horizons"][f"h_{h}h"]["conformal_90"]["aci"][reg]["coverage"] for h in HS], marker="o", c=c, label=reg.replace("_", " "))
    axs[1].axhline(.9, c="k", ls="--", lw=1); axs[1].set_xticks(range(5)); axs[1].set_xticklabels([f"+{h}h" for h in HS]); axs[1].set_ylim(.6, 1.02); axs[1].set_ylabel("Empirical coverage"); axs[1].set_title("90% ACI coverage"); axs[1].legend(fontsize=7)
    _save(fig, "fig5_ablation_and_coverage")


def run():
    (OUT / "figures").mkdir(parents=True, exist_ok=True); (OUT / "tables").mkdir(parents=True, exist_ok=True)
    S = json.loads((REP / "model_validation_summary.json").read_text()); ev = json.loads((REP / "historical_flood_events_evaluation.json").read_text())
    ro = json.loads((REP / "rolling_origin_evaluation.json").read_text())
    tables(S, ev, ro); figures(S, ev, ro)


if __name__ == "__main__":
    run(); print(sorted(p.name for p in OUT.rglob("*") if p.is_file()))
