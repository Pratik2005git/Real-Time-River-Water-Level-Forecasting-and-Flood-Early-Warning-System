#!/usr/bin/env python3
"""
IEEE Conference Result Module 05: Additional Data-Backed Diagnostic Figures (Zero Hardcoding).

Drop this file into `tools/ieee_conference/05_paper_diagnostic_figures.py` inside your
HydroAudit_Hybrid_Flood_Platform repository and run:
    python tools/ieee_conference/05_paper_diagnostic_figures.py

Computes 100% live from the real v8 hourly dataset, feature pipeline, and test_predictions_h*.csv:
  1. fig7_wy2025_2027_hyetograph_hydrograph.{pdf,png}
     Full out-of-sample test window (WY2025-WY2027) hourly stage hydrograph at Hacienda Bridge
     (USGS 11467000 / RIOC1) paired with an inverted basin rainfall hyetograph, highlighting
     all >=29 ft flood episodes, Action (31.0 ft) and Minor (34.0 ft) thresholds, and peak labels.
  2. fig8_lag_profile_and_feature_matrix.{pdf,png}
     Two-panel hydrological behavior & feature-driver figure:
       (a) Upstream-to-downstream cross-correlation lag profile (0..24 h) during high water
           (>=15 ft) for Healdsburg (11464000), Hopland (11462500), Calpella (11461500),
           and 3-h basin rainfall vs. Hacienda Bridge stage, annotating peak travel lag tau*.
       (b) Spearman rank-correlation matrix between key disaster-causing drivers (stage,
           deltas, upstream wave, antecedent rain/API, and CNRFC QPF) and future stage
           gue_h(t+h) across +1h, +3h, +6h, +12h, and +24h in the high-water regime (>=15 ft).
  3. fig9_multi_horizon_2x2_error_diagnostics.{pdf,png}
     2x2 multi-horizon (+3h, +6h, +12h, +24h) diagnostic grid: Predicted vs. Observed stage
     (highlighting >=29 ft flood hours and RIOC1 Action/Minor thresholds) with inset residual
     distributions and live Flood RMSE, Bias, NSE, and R^2 statistics.

Also saves summary diagnostics JSON to:
  reports/ieee_conference/05_diagnostic_figures_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import qpf as QPF
from src.data.features import add_physics_features, build_base_features
from src.data.loader import BASE_DIR, build_hourly_dataset
from src.hydrology.routing import PhysicalRoutingModel
from src.models import metrics as M
from src.models.train_and_evaluate import TEST_START, TRAIN_END

OUT_DIR = BASE_DIR / "reports" / "ieee_conference"
FIG_DIR = OUT_DIR / "figures"
PRED_DIR = BASE_DIR / "reports" / "predictions"
HORIZONS = (1, 3, 6, 12, 24)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "font.size": 8.2,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.7,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#003f5c"
C_TEAL = "#007a7a"
C_ORANGE = "#d95f02"
C_PURPLE = "#6a51a3"
C_GRAY = "#6b7280"
C_RED = "#b91c1c"
C_SKY = "#2b8cbe"


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {FIG_DIR / (stem + '.pdf')}")


def _nse(obs: np.ndarray, pred: np.ndarray) -> float:
    denom = float(np.sum((obs - np.mean(obs)) ** 2))
    return float(1.0 - np.sum((obs - pred) ** 2) / denom) if denom > 1e-12 else float("nan")


def _r2(obs: np.ndarray, pred: np.ndarray) -> float:
    if len(obs) < 3 or np.std(obs) == 0 or np.std(pred) == 0:
        return float("nan")
    r = float(np.corrcoef(obs, pred)[0, 1])
    return r * r


# ---------------------------------------------------------------------------
# Figure 7: WY2025-WY2027 Test-Window Hyetograph + Stage Hydrograph
# ---------------------------------------------------------------------------
def build_fig7_hyetograph(df: pd.DataFrame) -> dict:
    test_df = df.loc[TEST_START:].copy()
    stage = test_df["gue_h_raw"]
    rain_col = "rain_mm" if "rain_mm" in test_df.columns else None
    rain = test_df[rain_col].fillna(0.0) if rain_col else pd.Series(0.0, index=test_df.index)

    # Resample rainfall to daily totals for clean visual bars over a 2-year window
    rain_daily = rain.resample("1D").sum()
    eps = M.episodes(stage, 29.0)

    fig, ax = plt.subplots(figsize=(7.16, 3.15))

    # Stage hydrograph
    ax.plot(stage.index, stage.values, color=C_NAVY, lw=0.95, label="Observed Stage (USGS 11467000 / RIOC1)", zorder=3)
    ax.fill_between(stage.index, 0, stage.values, color=C_NAVY, alpha=0.08, zorder=2)

    # Flood thresholds
    ax.axhline(31.0, color=C_ORANGE, ls="--", lw=0.9, label="RIOC1 Action Stage (31.0 ft)", zorder=4)
    ax.axhline(34.0, color=C_RED, ls=":", lw=1.0, label="RIOC1 Minor Flood (34.0 ft)", zorder=4)

    # Highlight and annotate each >=29 ft flood episode
    ep_meta = []
    y_max = float(np.nanmax(stage.values))
    for i, ep in enumerate(eps):
        # Support both dict-style and tuple/object episodes returned by M.episodes
        if isinstance(ep, dict):
            t0, t1 = pd.Timestamp(ep["start"]), pd.Timestamp(ep["end"])
        elif isinstance(ep, (tuple, list)) and len(ep) >= 2:
            t0, t1 = pd.Timestamp(ep[0]), pd.Timestamp(ep[1])
        else:
            continue
        sub = stage.loc[t0:t1].dropna()
        if sub.empty:
            continue
        t_pk = sub.idxmax()
        v_pk = float(sub.max())
        dur_h = int((sub >= 29.0).sum())
        ep_meta.append({
            "episode": i + 1,
            "start_utc": str(t0),
            "end_utc": str(t1),
            "peak_utc": str(t_pk),
            "peak_ft": round(v_pk, 2),
            "hours_ge_29ft": dur_h,
        })
        ax.axvspan(t0 - pd.Timedelta(days=3), t1 + pd.Timedelta(days=3),
                   color=C_ORANGE, alpha=0.14, zorder=1)
        ax.scatter([t_pk], [v_pk], color=C_RED, s=22, zorder=6)
        xytext = (12, -38) if i == 0 else ((18, 2) if i == 1 else (16, 4))
        ax.annotate(
            f"Storm {i+1}\n{t_pk.strftime('%b %Y')}\n{v_pk:.2f} ft ({dur_h} h)",
            xy=(t_pk, v_pk), xytext=xytext, textcoords="offset points",
            fontsize=6.8, fontweight="bold", color=C_RED,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_RED, alpha=0.92, lw=0.6),
            arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=0.75),
            zorder=7,
        )

    ax.set_ylabel("River Stage at Hacienda Bridge (ft)", color=C_NAVY)
    ax.set_ylim(0, max(48.0, y_max * 1.28))
    ax.set_xlabel("Date (UTC, Out-of-Sample Test Period: WY2025-WY2027)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))

    # Inverted rainfall hyetograph on twin top axis
    ax2 = ax.twinx()
    ax2.bar(rain_daily.index, rain_daily.values, width=2.2, color=C_SKY, alpha=0.65,
            label="Daily Basin Rainfall (mm/day)", zorder=2)
    rmax = float(max(rain_daily.max(), 10.0))
    ax2.set_ylim(rmax * 3.3, 0)  # Inverted: occupies top ~30% of canvas cleanly
    ax2.set_ylabel("Daily Rainfall (mm/day)", color=C_SKY)
    ax2.tick_params(axis="y", colors=C_SKY)
    ax2.grid(False)

    # Combined legend
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, facecolor="white",
              framealpha=0.92, ncol=2, fontsize=6.8)
    ax.set_title("Out-of-Sample Test Hydrograph & Inverted Basin Rainfall Hyetograph (WY2025-WY2027)")

    _save_fig(fig, "fig7_wy2025_2027_hyetograph_hydrograph")
    return {
        "test_hours": int(len(test_df)),
        "max_daily_rain_mm": round(float(rain_daily.max()), 2),
        "episodes_ge_29ft": ep_meta,
    }


# ---------------------------------------------------------------------------
# Figure 8: Upstream Lag Profile + Feature-Target Relationship Matrix
# ---------------------------------------------------------------------------
def build_fig8_lag_and_matrix(df: pd.DataFrame) -> dict:
    # Build causal base + saved production physics + QPF features (exact v8 API)
    X_full = build_base_features(df).copy()
    phys_path = BASE_DIR / "models" / "physical_model.json"
    if phys_path.exists():
        phys_model = PhysicalRoutingModel.load(phys_path)
        Xp = add_physics_features(X_full, df, phys_model, 6)
        for c in Xp.columns:
            if c not in X_full.columns:
                X_full[c] = Xp[c]

    # Attach real CNRFC QPF columns using exact production loader
    try:
        qpf_df = QPF.load_or_build_qpf_features(df.index, BASE_DIR)
        if qpf_df is not None and not qpf_df.empty:
            for c in qpf_df.columns:
                if c not in X_full.columns:
                    X_full[c] = qpf_df[c].reindex(X_full.index)
    except Exception:
        pass

    # High-water mask (>= 15 ft) to focus on flood-generating dynamics
    hw_mask = df["gue_h_raw"] >= 15.0

    # --- Panel (a): Cross-correlation lag profile (0..24 h) ---
    lags = np.arange(0, 25)
    lag_specs = [
        ("hea_h", "Healdsburg (11464000)", C_TEAL, "-"),
        ("hop_h", "Hopland (11462500)", C_ORANGE, "--"),
        ("cal_h", "Calpella (11461500)", C_PURPLE, "-."),
        ("rain_sum_3h", "3-h Basin Rain (mm)", C_SKY, ":"),
    ]
    lag_results = {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.25), gridspec_kw={"width_ratios": [1.0, 1.18]})

    for col, label, color, ls in lag_specs:
        src = df[col] if col in df.columns else (X_full[col] if col in X_full.columns else None)
        if src is None:
            continue
        corrs = []
        for k in lags:
            shifted = src.shift(k)
            valid = hw_mask & df["gue_h_raw"].notna() & shifted.notna()
            if valid.sum() > 20:
                r = float(df.loc[valid, "gue_h_raw"].corr(shifted.loc[valid], method="spearman"))
            else:
                r = np.nan
            corrs.append(r)
        corrs_arr = np.array(corrs, float)
        best_idx = int(np.nanargmax(corrs_arr))
        best_lag = int(lags[best_idx])
        best_r = float(corrs_arr[best_idx])
        lag_results[col] = {"peak_lag_h": best_lag, "peak_spearman": round(best_r, 4)}

        ax1.plot(lags, corrs_arr, color=color, ls=ls, lw=1.5,
                 label=f"{label} ($\\tau^*={best_lag}$h, $\\rho={best_r:.2f}$)")
        ax1.scatter([best_lag], [best_r], color=color, s=26, zorder=5)

    ax1.set_title("(a) High-Water Upstream Lag Profile ($\\geq 15$ ft)")
    ax1.set_xlabel("Upstream / Rainfall Lead Lag $\\tau$ (hours)")
    ax1.set_ylabel("Spearman Correlation $\\rho$ with $h_{\\mathrm{Gue}}(t)$")
    ax1.set_xticks(range(0, 25, 4))
    ax1.set_ylim(-0.05, 1.05)
    ax1.legend(loc="lower left", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.92)

    # --- Panel (b): Feature-to-Target Relationship Matrix ---
    candidate_features = [
        ("gue_h", "Target Stage $h(t)$"),
        ("gue_dh_1h", "Target Rate $\\Delta h_{1h}$"),
        ("gue_dh_3h", "Target Rate $\\Delta h_{3h}$"),
        ("hea_h", "Healdsburg Stage"),
        ("hea_dh_6h", "Healdsburg $\\Delta h_{6h}$"),
        ("hop_h", "Hopland Stage"),
        ("cal_h", "Calpella Stage"),
        ("rain_sum_3h", "3-h Basin Rain"),
        ("rain_sum_24h", "24-h Basin Rain"),
        ("api", "Antecedent API"),
        ("qpf_6h", "CNRFC QPF (6 h)"),
        ("qpf_12h", "CNRFC QPF (12 h)"),
        ("qpf_24h", "CNRFC QPF (24 h)"),
    ]
    present = []
    for col, pretty in candidate_features:
        if col in X_full.columns:
            present.append((col, pretty, X_full[col]))
        elif col in df.columns:
            present.append((col, pretty, df[col]))
        elif col == "gue_h" and "gue_h_raw" in df.columns:
            present.append((col, pretty, df["gue_h_raw"]))

    mat = np.full((len(present), len(HORIZONS)), np.nan)
    matrix_dict = {}
    for i, (col, pretty, series) in enumerate(present):
        matrix_dict[col] = {}
        for j, h in enumerate(HORIZONS):
            y_h = df["gue_h_raw"].shift(-h)
            valid = hw_mask & series.notna() & y_h.notna()
            if valid.sum() > 20:
                val = float(series.loc[valid].corr(y_h.loc[valid], method="spearman"))
            else:
                val = np.nan
            mat[i, j] = val
            matrix_dict[col][f"h_{h}h"] = None if np.isnan(val) else round(val, 4)

    im = ax2.imshow(mat, cmap="RdBu_r", vmin=-0.5, vmax=1.0, aspect="auto")
    ax2.set_xticks(range(len(HORIZONS)))
    ax2.set_xticklabels([f"+{h}h" for h in HORIZONS])
    ax2.set_yticks(range(len(present)))
    ax2.set_yticklabels([p[1] for p in present], fontsize=6.8)
    ax2.set_xlabel("Forecast Lead Time $h$")
    ax2.set_title("(b) Driver-Stage Spearman Matrix ($\\geq 15$ ft)")
    ax2.grid(False)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                txt_col = "white" if (v > 0.65 or v < -0.25) else "#111827"
                ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.2, color=txt_col)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Spearman $\\rho$", fontsize=7.2)
    cbar.ax.tick_params(labelsize=6.8)

    fig.tight_layout(w_pad=1.3)
    _save_fig(fig, "fig8_lag_profile_and_feature_matrix")
    return {"lag_profile": lag_results, "feature_matrix_spearman": matrix_dict}


# ---------------------------------------------------------------------------
# Figure 9: 2x2 Multi-Horizon Error Diagnostics (+3h, +6h, +12h, +24h)
# ---------------------------------------------------------------------------
def build_fig9_2x2_error_diagnostics() -> dict:
    diag_horizons = (3, 6, 12, 24)
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.10), sharex=True, sharey=True)
    summary = {}

    for ax, h in zip(axes.flat, diag_horizons):
        T = pd.read_csv(PRED_DIR / f"test_predictions_h{h}.csv", index_col=0, parse_dates=True)
        ok = np.isfinite(T["obs_target_ft"]) & np.isfinite(T["pred_hybrid"])
        E = T.loc[ok]
        obs = E["obs_target_ft"].to_numpy()
        pred = E["pred_hybrid"].to_numpy()
        err = pred - obs

        flood = obs >= 29.0
        normal = ~flood

        # Subsample low-stage background for crisp vector PDF size while plotting 100% of flood points
        rng = np.random.default_rng(42 + h)
        norm_idx = np.where(normal)[0]
        if len(norm_idx) > 2500:
            norm_idx = rng.choice(norm_idx, size=2500, replace=False)

        ax.scatter(obs[norm_idx], pred[norm_idx], s=5, alpha=0.22, color=C_GRAY,
                   edgecolors="none", label="Normal (<29 ft)" if h == 3 else None, zorder=2)
        ax.scatter(obs[flood], pred[flood], s=14, alpha=0.82, color=C_TEAL,
                   edgecolors="white", linewidths=0.25, label="Flood ($\\geq 29$ ft)" if h == 3 else None, zorder=4)

        # 1:1 identity line and RIOC1 Action/Minor guides
        ax.plot([0, 42], [0, 42], color=C_NAVY, lw=1.0, ls="--", zorder=3)
        ax.axvline(31.0, color=C_ORANGE, lw=0.75, ls=":", alpha=0.8, zorder=2)
        ax.axvline(34.0, color=C_RED, lw=0.75, ls=":", alpha=0.8, zorder=2)

        # Metrics on flood slice & overall
        f_rmse = M.rmse(err[flood])
        f_bias = float(np.mean(err[flood]))
        all_nse = _nse(obs, pred)
        all_r2 = _r2(obs, pred)
        summary[f"h_{h}h"] = {
            "n_all": int(len(obs)),
            "n_flood": int(flood.sum()),
            "flood_rmse_ft": round(f_rmse, 4),
            "flood_bias_ft": round(f_bias, 4),
            "overall_nse": round(all_nse, 4),
            "overall_r2": round(all_r2, 4),
            "flood_err_p05_p95_ft": [round(float(np.percentile(err[flood], 5)), 3),
                                     round(float(np.percentile(err[flood], 95)), 3)],
        }

        ax.text(
            0.03, 0.96,
            f"$\\geq 29$ ft RMSE: {f_rmse:.3f} ft\n"
            f"$\\geq 29$ ft Bias: {f_bias:+.2f} ft\n"
            f"All NSE: {all_nse:.3f} | $R^2$: {all_r2:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.92),
            zorder=6,
        )
        ax.set_title(f"+{h} h Lead Time ($n_{{\\mathrm{{flood}}}}={int(flood.sum())}$)")
        ax.set_xlim(0, 42)
        ax.set_ylim(0, 42)

        # Inset flood-regime residual histogram (pred - obs)
        ins = inset_axes(ax, width="41%", height="34%", loc="lower right", borderpad=1.0)
        f_err = err[flood]
        lim = max(1.0, float(np.percentile(np.abs(f_err), 98)) * 1.15)
        ins.hist(f_err, bins=14, range=(-lim, lim), color=C_ORANGE, alpha=0.78, edgecolor="white", lw=0.4)
        ins.axvline(0.0, color=C_NAVY, lw=0.8, ls="--")
        ins.set_title("Flood Err (ft)", fontsize=6.0, pad=1.5)
        ins.tick_params(labelsize=5.5, length=2)
        ins.set_yticks([])
        ins.grid(False)

    axes[1, 0].set_xlabel("Observed Stage $h_{\\mathrm{obs}}(t+h)$ (ft)")
    axes[1, 1].set_xlabel("Observed Stage $h_{\\mathrm{obs}}(t+h)$ (ft)")
    axes[0, 0].set_ylabel("Predicted Stage $\\hat{h}(t+h)$ (ft)")
    axes[1, 0].set_ylabel("Predicted Stage $\\hat{h}(t+h)$ (ft)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=2, frameon=True, facecolor="white", fontsize=7.5)
    fig.suptitle("Multi-Horizon Predicted vs. Observed Stage & Flood-Regime Residual Diagnostics",
                 y=1.055, fontsize=9.2, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "fig9_multi_horizon_2x2_error_diagnostics")
    return summary


def main() -> None:
    print("Building HydroAudit-Hybrid v8 diagnostic figures (Fig. 7, Fig. 8, Fig. 9)...")
    df = build_hourly_dataset()
    summary = {
        "fig7_hyetograph": build_fig7_hyetograph(df),
        "fig8_lag_and_feature_matrix": build_fig8_lag_and_matrix(df),
        "fig9_2x2_error_diagnostics": build_fig9_2x2_error_diagnostics(),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "05_diagnostic_figures_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  [OK] Saved summary JSON -> {out_json}")
    print("Done! Upload fig7, fig8, fig9 PDFs (and 05_diagnostic_figures_summary.json) to embed them in the paper.")


if __name__ == "__main__":
    main()