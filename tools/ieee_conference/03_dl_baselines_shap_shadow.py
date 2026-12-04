#!/usr/bin/env python3
"""
IEEE Conference Result Module 03: Deep Learning Baselines (1-Layer LSTM & 1D-CNN),
Global SHAP Interpretability (+6h/+12h/+24h), Live Shadow-Mode Telemetry, & Negative Ablations.

Runs strictly on the exact HydroAudit-Hybrid v8 zero-leakage chronological split:
  - Train <= 2023-09-30 | Validation (early stopping) = WY2024 | Test >= 2024-10-01.
  - Deep Learning Baselines:
      * If PyTorch (`torch`) is installed: trains compact 1-layer LSTM (Le et al., IEEE Access 2021)
        and 1D-CNN (Albared et al., 2024) on 24h causal feature sequences (CPU-friendly, seeded).
      * If PyTorch is unavailable (e.g., Python 3.15 without torch wheel yet): trains deterministic
        scikit-learn neural baselines (2-layer MLP-128x64 + 3-layer MLP-128x64x32 on causal lagged
        features) and logs the exact `pip install torch` command so the run never fails.
  - Global Interpretability:
      * Uses `shap.TreeExplainer` on production v8 tree models (+6h, +12h, +24h) over high-water
        test hours (obs >= 15 ft); gracefully falls back to high-water permutation importance if
        `shap` is not installed.
  - Operational Shadow Telemetry:
      * Summarizes `logs/shadow_forecasts.csv` and `logs/requests.jsonl`.

Outputs:
  - reports/ieee_conference/03_dl_baselines_shap_shadow.json
  - reports/ieee_conference/tables/table5_dl_baselines.{csv,tex}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import qpf as QPF
from src.data.features import FEATURE_SETS, add_physics_features, build_base_features, make_target
from src.data.loader import BASE_DIR, build_hourly_dataset
from src.hydrology.routing import PhysicalRoutingModel
from src.models import metrics as M
from src.models.train_and_evaluate import _split_masks

OUT_DIR = BASE_DIR / "reports" / "ieee_conference"
TAB_DIR = OUT_DIR / "tables"
PRED_DIR = BASE_DIR / "reports" / "predictions"
MODEL_DIR = BASE_DIR / "models"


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


def _build_feature_matrix(df: pd.DataFrame, Xb: pd.DataFrame, phys, qf, h: int) -> pd.DataFrame:
    Xp = add_physics_features(Xb, df, phys, h)
    use_qpf = (qf is not None) and (h in QPF.QPF_PROMOTED_HORIZONS)
    if use_qpf:
        return pd.concat([Xp[FEATURE_SETS["M5_Full_Physics_Informed"]], qf], axis=1)
    return Xp[FEATURE_SETS["M5_Full_Physics_Informed"]].copy()


def _eval_pred_vector(obs: np.ndarray, pred: np.ndarray, ref_hyb: np.ndarray, h: int) -> dict:
    ok = np.isfinite(obs) & np.isfinite(pred) & np.isfinite(ref_hyb)
    o, p, rh = obs[ok], pred[ok], ref_hyb[ok]
    res = {}
    for rname, m in (("Overall", np.ones(len(o), bool)), ("High_Water_ge_15ft", o >= 15.0), ("Flood_ge_29ft", o >= 29.0)):
        if not m.any():
            continue
        dm, pv = M.diebold_mariano(o[m] - rh[m], o[m] - p[m], h) if m.sum() >= 15 else (float("nan"), float("nan"))
        res[rname] = {
            "n": int(m.sum()),
            "RMSE_ft": M.rmse(o[m] - p[m]),
            "MAE_ft": M.mae(o[m] - p[m]),
            "KGE": M.kge(o[m], p[m]),
            "dm_v8_vs_dl_stat": dm,
            "dm_v8_vs_dl_p": pv,
        }
    return res


def _run_pytorch_dl_baselines(
    X_np: np.ndarray,
    y_np: np.ndarray,
    cur_np: np.ndarray,
    obs_np: np.ndarray,
    mk: dict,
    hyb_te: np.ndarray,
    h: int,
    seq_len: int = 24,
    epochs: int = 20,
) -> dict:
    """Train compact 1-layer LSTM (Le et al., 2021) and 1D-CNN (Albared et al., 2024) on exact split."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fit imputer + scaler strictly on training rows (zero leakage)
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    imp.fit(X_np[mk["train"]])
    X_imp = imp.transform(X_np)
    scl.fit(X_imp[mk["train"]])
    X_sc = scl.transform(X_imp).astype(np.float32)

    # Build sliding causal sequences [t - seq_len + 1 .. t]
    n_total, n_feat = X_sc.shape
    valid_seq = np.arange(n_total) >= (seq_len - 1)

    def make_seq(mask_bool: np.ndarray):
        idxs = np.where(mask_bool & valid_seq)[0]
        seqs = np.stack([X_sc[i - seq_len + 1 : i + 1] for i in idxs], axis=0)
        return idxs, seqs, y_np[idxs].astype(np.float32)

    tr_idx, X_tr, y_tr = make_seq(mk["train"])
    va_idx, X_va, y_va = make_seq(mk["val"])
    te_idx, X_te, _ = make_seq(mk["test"])

    # Storm-aware sample weights matching v8 regime emphasis (stage >= 29 -> 4x, >= 15 -> 2x)
    st_tr = obs_np[tr_idx]
    w_tr = np.where(st_tr >= 29.0, 4.0, np.where(st_tr >= 15.0, 2.0, 1.0)).astype(np.float32)

    class CompactLSTM(nn.Module):
        def __init__(self, in_dim: int, hidden: int = 64):
            super().__init__()
            self.lstm = nn.LSTM(in_dim, hidden, num_layers=1, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(hidden, 1))

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    class Compact1DCNN(nn.Module):
        def __init__(self, in_dim: int, channels: int = 48):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(in_dim, channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(channels, channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.head = nn.Linear(channels, 1)

        def forward(self, x):
            # x: (B, T, F) -> (B, F, T)
            z = self.net(x.transpose(1, 2)).squeeze(-1)
            return self.head(z).squeeze(-1)

    class CompactGRU(nn.Module):
        def __init__(self, in_dim: int, hidden: int = 64):
            super().__init__()
            self.gru = nn.GRU(in_dim, hidden, num_layers=1, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(hidden, 1))

        def forward(self, x):
            out, _ = self.gru(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    class CompactPatchTST(nn.Module):
        """Lightweight multivariate Patch Time-Series Transformer (Nie et al., 2023 style)."""
        def __init__(self, in_dim: int, seq_len: int = 24, patch_len: int = 4, stride: int = 4,
                     d_model: int = 48, nhead: int = 4, num_layers: int = 2):
            super().__init__()
            self.patch_len = patch_len
            self.stride = stride
            n_patches = (seq_len - patch_len) // stride + 1
            self.proj = nn.Linear(patch_len * in_dim, d_model)
            self.pos_emb = nn.Parameter(torch.zeros(1, n_patches, d_model))
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                dropout=0.15, batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, 1)

        def forward(self, x):
            # x: (B, T, F) -> patches: (B, N_p, patch_len * F)
            patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
            B, Np, F, P = patches.shape
            tokens = self.proj(patches.reshape(B, Np, F * P)) + self.pos_emb[:, :Np, :]
            z = self.norm(self.encoder(tokens)).mean(dim=1)
            return self.head(z).squeeze(-1)

    results = {"backend": f"pytorch_{torch.__version__}", "device": str(device), "seq_len_h": seq_len, "models": {}}

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr), torch.from_numpy(w_tr)),
        batch_size=512,
        shuffle=True,
    )
    X_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)
    X_te_t = torch.from_numpy(X_te).to(device)

    for mname, model in (
        ("LSTM_1Layer", CompactLSTM(n_feat, 64)),
        ("GRU_1Layer", CompactGRU(n_feat, 64)),
        ("CNN1D_2Conv", Compact1DCNN(n_feat, 48)),
        ("PatchTST_Lite", CompactPatchTST(n_feat, seq_len=seq_len, patch_len=4, stride=4, d_model=48, nhead=4, num_layers=2)),
    ):
        n_params_m = int(sum(p.numel() for p in model.parameters()))
        print(f"    -> +{h}h {mname} ({n_params_m:,} params) training...", flush=True)
        t0 = time.perf_counter()
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best_val = float("inf")
        best_state = None
        patience, bad_ep = 4, 0

        for ep in range(epochs):
            model.train()
            for xb, yb, wb in tr_loader:
                xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
                opt.zero_grad()
                pred = model(xb)
                loss = torch.mean(wb * (pred - yb) ** 2)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

            model.eval()
            with torch.no_grad():
                vpred = model(X_va_t)
                vloss = float(torch.mean((vpred - y_va_t) ** 2).item())
            if vloss < best_val - 1e-6:
                best_val = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_ep = 0
            else:
                bad_ep += 1
                if bad_ep >= patience:
                    break

        train_sec = time.perf_counter() - t0
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        t_inf = time.perf_counter()
        with torch.no_grad():
            dh_te = model(X_te_t).cpu().numpy()
        inf_ms_per_sample = (time.perf_counter() - t_inf) * 1000.0 / max(len(X_te), 1)

        # Map back to full test vector length
        te_positions = np.where(mk["test"])[0]
        pos_map = {int(gidx): k for k, gidx in enumerate(te_positions)}
        pred_stage = np.full(len(te_positions), np.nan)
        for k, gidx in enumerate(te_idx):
            pred_stage[pos_map[int(gidx)]] = cur_np[gidx] + dh_te[k]

        obs_te = obs_np[mk["test"]]
        results["models"][mname] = {
            "train_seconds": round(train_sec, 2),
            "infer_ms_per_sample": round(inf_ms_per_sample, 4),
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "metrics": _eval_pred_vector(obs_te, pred_stage, hyb_te, h),
        }
        _fl = results["models"][mname]["metrics"]["Flood_ge_29ft"]["RMSE_ft"]
        _al = results["models"][mname]["metrics"]["Overall"]["RMSE_ft"]
        print(f"       [done] {mname}: {train_sec:.1f}s | All RMSE={_al:.3f} ft | >=29ft RMSE={_fl:.3f} ft", flush=True)
    return results


def _run_sklearn_neural_fallback(
    X_df: pd.DataFrame,
    y_np: np.ndarray,
    cur_np: np.ndarray,
    obs_np: np.ndarray,
    mk: dict,
    hyb_te: np.ndarray,
    h: int,
) -> dict:
    """Graceful deterministic neural fallback when PyTorch is not installed."""
    results = {
        "backend": "sklearn_mlp_fallback",
        "note": "PyTorch not installed; ran MLP neural baselines. Install PyTorch (`pip install torch`) and re-run for 1-layer LSTM & 1D-CNN.",
        "models": {},
    }
    X_tr, y_tr = X_df.iloc[mk["train"]], y_np[mk["train"]]
    X_te = X_df.iloc[mk["test"]]
    obs_te = obs_np[mk["test"]]
    cur_te = cur_np[mk["test"]]

    for mname, hidden in (("MLP_128x64", (128, 64)), ("MLP_128x64x32", (128, 64, 32))):
        t0 = time.perf_counter()
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=hidden,
                alpha=0.05,
                learning_rate_init=1e-3,
                max_iter=150,
                early_stopping=True,
                n_iter_no_change=12,
                random_state=0,
            ),
        )
        pipe.fit(X_tr, y_tr)
        train_sec = time.perf_counter() - t0
        t_inf = time.perf_counter()
        dh_te = pipe.predict(X_te)
        inf_ms = (time.perf_counter() - t_inf) * 1000.0 / max(len(X_te), 1)
        results["models"][mname] = {
            "train_seconds": round(train_sec, 2),
            "infer_ms_per_sample": round(inf_ms, 4),
            "metrics": _eval_pred_vector(obs_te, cur_te + dh_te, hyb_te, h),
        }
    return results


def compute_dl_baselines(df: pd.DataFrame, Xb: pd.DataFrame, phys, qf, horizons: list[int]) -> dict:
    has_torch = False
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        print("[03] Note: `torch` not installed — using scikit-learn neural fallback (install via `pip install torch` for LSTM/1DCNN).")

    out = {"torch_available": has_torch, "horizons": {}}
    idx = df.index
    cur_np = df["gue_h"].to_numpy()
    for h in horizons:
        print(f"[03] Training DL baselines for +{h}h ...")
        X_df = _build_feature_matrix(df, Xb, phys, qf, h)
        y = make_target(df, h)
        mk = _split_masks(idx, y, h)
        obs_np = df["gue_h_raw"].shift(-h).to_numpy()
        T_saved = pd.read_csv(PRED_DIR / f"test_predictions_h{h}.csv", index_col=0, parse_dates=True)
        hyb_te = T_saved["pred_hybrid"].to_numpy()

        if has_torch:
            res_h = _run_pytorch_dl_baselines(X_df.to_numpy(float), y.to_numpy(float), cur_np, obs_np, mk, hyb_te, h)
        else:
            res_h = _run_sklearn_neural_fallback(X_df, y.to_numpy(float), cur_np, obs_np, mk, hyb_te, h)

        # Attach v8 Hybrid benchmark on identical test slice for side-by-side table
        res_h["v8_hybrid_ref"] = _eval_pred_vector(obs_np[mk["test"]], hyb_te, hyb_te, h)
        out["horizons"][f"h_{h}h"] = res_h
    return out


def compute_shap_or_permutation(df: pd.DataFrame, Xb: pd.DataFrame, phys, qf, horizons=(6, 12, 24)) -> dict:
    """Compute global TreeSHAP (or permutation fallback) on high-water test hours (obs >= 15 ft)."""
    has_shap = False
    try:
        import shap  # noqa: F401
        has_shap = True
    except ImportError:
        print("[03] Note: `shap` not installed — using high-water permutation importance fallback (`pip install shap` for TreeSHAP).")

    out = {"method": "TreeSHAP" if has_shap else "Permutation_Importance_Fallback", "horizons": {}}
    idx = df.index

    for h in horizons:
        mdl_path = MODEL_DIR / f"hybrid_h{h}.joblib"
        if not mdl_path.exists():
            continue
        mdl = joblib.load(mdl_path)
        X_df = _build_feature_matrix(df, Xb, phys, qf, h)
        y = make_target(df, h)
        mk = _split_masks(idx, y, h)
        obs_t = df["gue_h_raw"].shift(-h)
        hw_mask = mk["test"] & (obs_t >= 15.0).to_numpy() & y.notna().to_numpy()
        X_hw = X_df.loc[hw_mask]
        y_hw = y.loc[hw_mask].to_numpy()

        if len(X_hw) > 1500:
            X_hw_sub = X_hw.sample(1500, random_state=0)
            y_hw_sub = y.loc[X_hw_sub.index].to_numpy()
        else:
            X_hw_sub, y_hw_sub = X_hw, y_hw

        used_method = "Permutation_Importance"
        mean_abs = None

        if has_shap:
            import shap
            try:
                # Extract tree members (HistGBDT / XGBoost) from stack or direct HistGBDT
                if hasattr(mdl, "estimators_") and hasattr(mdl, "model_names_"):
                    weighted_shap = np.zeros(X_hw_sub.shape[1], dtype=float)
                    w_sum = 0.0
                    for nm, est, w in zip(mdl.model_names_, mdl.estimators_, mdl.meta_weights_):
                        if nm in ("HistGBDT", "XGBoost") and w > 0:
                            exp = shap.TreeExplainer(est)
                            sv = np.asarray(exp.shap_values(X_hw_sub), dtype=float)
                            weighted_shap += float(w) * np.mean(np.abs(sv), axis=0)
                            w_sum += float(w)
                    if w_sum > 0:
                        mean_abs = weighted_shap / w_sum
                        used_method = "TreeSHAP_EnsembleWeighted"
                else:
                    exp = shap.TreeExplainer(mdl)
                    sv = np.asarray(exp.shap_values(X_hw_sub), dtype=float)
                    mean_abs = np.mean(np.abs(sv), axis=0)
                    used_method = "TreeSHAP"
            except Exception as exc:
                print(f"[03] TreeSHAP warning at +{h}h ({exc}); falling back to permutation importance.")

        if mean_abs is None:
            pi = permutation_importance(
                mdl, X_hw_sub, y_hw_sub, scoring="neg_root_mean_squared_error", n_repeats=5, random_state=0
            )
            mean_abs = np.maximum(pi.importances_mean, 0.0)
            used_method = "Permutation_Importance"

        s = pd.Series(mean_abs, index=X_hw_sub.columns)
        tot = float(s.sum()) if float(s.sum()) > 1e-12 else 1.0
        top12 = s.sort_values(ascending=False).head(12)
        out["horizons"][f"h_{h}h"] = {
            "method_used": used_method,
            "n_high_water_samples": int(len(X_hw_sub)),
            "top_features": [
                {"feature": feat, "raw_importance": float(val), "normalized_share": float(val / tot)}
                for feat, val in top12.items()
            ],
        }
    return out


def compute_shadow_and_ablations() -> dict:
    """Summarize live shadow_forecasts.csv, requests.jsonl, and documented negative ablations."""
    shadow_csv = BASE_DIR / "logs" / "shadow_forecasts.csv"
    req_jsonl = BASE_DIR / "logs" / "requests.jsonl"
    shadow_info = {"shadow_csv_exists": shadow_csv.exists()}
    if shadow_csv.exists():
        sd = pd.read_csv(shadow_csv)
        shadow_info.update({
            "n_logged_cycles": int(len(sd)),
            "first_logged_utc": str(sd["logged_at_utc"].iloc[0]) if len(sd) else None,
            "last_logged_utc": str(sd["logged_at_utc"].iloc[-1]) if len(sd) else None,
            "ok_rate_pct": round(float((sd["status"] == "OK").mean() * 100.0), 2) if "status" in sd.columns and len(sd) else None,
            "modes": sd["mode"].value_counts().to_dict() if "mode" in sd.columns else {},
            "ood_warnings": int(sd["ood_warning"].astype(str).str.lower().isin(["true", "1"]).sum()) if "ood_warning" in sd.columns else 0,
        })
    if req_jsonl.exists():
        latencies = []
        n_req = 0
        for line in req_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                n_req += 1
                for k in ("latency_ms", "elapsed_ms", "duration_ms"):
                    if k in rec and rec[k] is not None:
                        latencies.append(float(rec[k]))
                        break
            except json.JSONDecodeError:
                continue
        shadow_info["requests_jsonl_count"] = n_req
        if latencies:
            shadow_info["latency_ms"] = {
                "p50": float(np.percentile(latencies, 50)),
                "p95": float(np.percentile(latencies, 95)),
                "max": float(np.max(latencies)),
            }

    ablations = {}
    mvs = BASE_DIR / "reports" / "model_validation_summary.json"
    if mvs.exists():
        S = json.loads(mvs.read_text(encoding="utf-8"))
        for h in (6, 12, 24):
            hk = f"h_{h}h"
            if hk in S.get("horizons", {}):
                ablations[hk] = {
                    name: {
                        "rmse_all": vals["Overall"]["RMSE_ft"],
                        "rmse_ge29": vals["Flood_Stages_ge_29ft"]["RMSE_ft"],
                    }
                    for name, vals in S["horizons"][hk].get("ablations", {}).items()
                }
    era5 = BASE_DIR / "reports" / "gridded_precip_soil_experiment.json"
    if era5.exists():
        ablations["era5_gridded_precip_soil"] = json.loads(era5.read_text(encoding="utf-8"))

    return {"shadow_telemetry": shadow_info, "ablations_summary": ablations}


def write_dl_table(dl_res: dict) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for hk, hv in dl_res["horizons"].items():
        h_label = "+" + hk.replace("h_", "")
        v8 = hv["v8_hybrid_ref"]
        rows.append({
            "Horizon": h_label,
            "Model": "HydroAudit-Hybrid v8",
            "All RMSE (ft)": v8["Overall"]["RMSE_ft"],
            ">=15ft RMSE (ft)": v8["High_Water_ge_15ft"]["RMSE_ft"],
            ">=29ft RMSE (ft)": v8["Flood_ge_29ft"]["RMSE_ft"],
            "Train (s)": np.nan,
            "DM p vs v8 (>=15ft)": np.nan,
        })
        for mname, mv in hv["models"].items():
            mm = mv["metrics"]
            rows.append({
                "Horizon": h_label,
                "Model": mname,
                "All RMSE (ft)": mm["Overall"]["RMSE_ft"],
                ">=15ft RMSE (ft)": mm["High_Water_ge_15ft"]["RMSE_ft"],
                ">=29ft RMSE (ft)": mm["Flood_ge_29ft"]["RMSE_ft"],
                "Train (s)": mv["train_seconds"],
                "DM p vs v8 (>=15ft)": mm["High_Water_ge_15ft"]["dm_v8_vs_dl_p"],
            })
    if rows:
        t5 = pd.DataFrame(rows)
        t5.to_csv(TAB_DIR / "table5_dl_baselines.csv", index=False)
        (TAB_DIR / "table5_dl_baselines.tex").write_text(
            t5.to_latex(
                index=False,
                escape=True,
                float_format="%.3f",
                na_rep="--",
                caption="Head-to-Head Comparison of HydroAudit-Hybrid v8 vs. Deep Learning Baselines on the Exact Zero-Leakage Chronological Split.",
                label="tab:dl_baselines",
            ),
            encoding="utf-8",
        )


def main(horizons: list[int] | None = None, skip_dl: bool = False) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    horizons = horizons or [6, 12, 24]
    print("[03] Loading hourly dataset & base features ...")
    df = build_hourly_dataset()
    Xb = build_base_features(df)
    phys = PhysicalRoutingModel.load(MODEL_DIR / "physical_model.json")
    qf = QPF.load_or_build_qpf_features(df.index, BASE_DIR)

    dl_res = {"skipped": True, "horizons": {}} if skip_dl else compute_dl_baselines(df, Xb, phys, qf, horizons)
    print("[03] Computing global SHAP / feature importance (+6h, +12h, +24h) ...")
    shap_res = compute_shap_or_permutation(df, Xb, phys, qf, horizons=(6, 12, 24))
    print("[03] Summarizing live shadow telemetry & negative ablations ...")
    ops_res = compute_shadow_and_ablations()

    result = _clean({
        "dl_baselines": dl_res,
        "feature_interpretability": shap_res,
        **ops_res,
    })
    out_path = OUT_DIR / "03_dl_baselines_shap_shadow.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not skip_dl:
        write_dl_table(dl_res)
    print(f"[03] Saved {out_path}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", nargs="+", type=int, default=[6, 12, 24])
    ap.add_argument("--skip-dl", action="store_true")
    args = ap.parse_args()
    main(horizons=args.horizons, skip_dl=args.skip_dl)