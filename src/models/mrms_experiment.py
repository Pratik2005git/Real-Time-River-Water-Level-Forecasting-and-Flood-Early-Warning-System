#!/usr/bin/env python3
"""
Does basin-wide MRMS radar rainfall add information beyond the existing model?

Only storm days were downloaded (stage >= 29 ft days plus 3 prior days), so the full model cannot be retrained with MRMS.
Instead, a small ridge model corrects the residual of the existing (non-MRMS) hybrid model:
    residual = observed(t+h) - base_prediction(t)      -> predicted from  [context | ASOS rain | MRMS rain]
Every base prediction is out-of-sample with respect to the base model (refit before 2023, calibration year, or test period).
Controls: context only, context + ASOS rain (the information the base model already had).

(A) forward test : correction trained on the early storms (2023 - Feb 2024), tested on the three test-period storms.
(B) leave-one-storm-out over all storms (the held-out storm is never in the correction's training set; later storms may be).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import mrms as MR
from src.data.features import FEATURE_SETS, add_physics_features, build_base_features, make_target
from src.data.loader import BASE_DIR, build_hourly_dataset
from src.hydrology.routing import PhysicalRoutingModel
from src.models import metrics as M
from src.models import train_and_evaluate as T
from src.models.train_and_evaluate import save_json

STORMS = {"2023-01": ("2023-01-06", "2023-01-16 23:00"), "2023-03": ("2023-03-07", "2023-03-16 23:00"),
          "2024-02a": ("2024-02-02", "2024-02-06 23:00"), "2024-02b": ("2024-02-17", "2024-02-21 23:00"),
          "2024-11": ("2024-11-19", "2024-11-24 23:00"), "2025-02": ("2025-02-01", "2025-02-07 23:00"), "2026-01": ("2026-01-03", "2026-01-07 23:00")}
TEST_STORMS = ("2024-11", "2025-02", "2026-01")
CTX = ["pred_delta", "gue_h", "gue_dh_3h", "gue_dh_6h"]
ASOS = ["rain_sum_3h", "rain_sum_6h", "rain_sum_12h", "rain_sum_24h"]
MRMS = ["mrms_sum_3h", "mrms_sum_6h", "mrms_sum_12h", "mrms_sum_24h", "mrms_up_sum_6h", "mrms_lo_sum_6h", "mrms_up_sum_12h", "mrms_lo_sum_12h", "mrms_wetfrac_1h", "mrms_max_6h"]
CONFIGS = {"ctx_only": CTX, "ctx+ASOS": CTX + ASOS, "ctx+MRMS": CTX + MRMS, "ctx+ASOS+MRMS": CTX + ASOS + MRMS}
ALPHAS = (1.0, 10.0, 100.0, 1000.0)


def _ridge_fit(X, y, alpha):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Xn: ((Xn - mu) / sd) @ w + y.mean()


def _loso_alpha(D, cols, storms):
    best = None
    for a in ALPHAS:
        err = []
        for s in storms:
            tr, te = D[D.storm != s], D[D.storm == s]
            if len(te) == 0 or len(tr) < 50:
                continue
            f = _ridge_fit(tr[cols].to_numpy(), tr["resid"].to_numpy(), a)
            err.append(((te["resid"] - f(te[cols].to_numpy())) ** 2).to_numpy())
        r = float(np.sqrt(np.mean(np.concatenate(err)))) if err else np.inf
        if best is None or r < best[0]:
            best = (r, a)
    return best[1]


def base_predictions(df, Xb, h) -> pd.Series:
    """Out-of-sample base (non-MRMS) hybrid predictions for every storm window."""
    idx = df.index
    cut = pd.Timestamp("2022-09-30 23:00")
    cols = FEATURE_SETS["M5_Full_Physics_Informed"]
    ph = PhysicalRoutingModel().fit(df.loc[idx <= cut, "hea_q"], df.loc[idx <= cut, "gue_q"], df.loc[idx <= cut, "gue_h"], train_end=cut)
    Xp = add_physics_features(Xb, df, ph, h); y = make_target(df, h)
    mdl = T._fit(Xp[cols], y, y.notna().to_numpy() & (idx + pd.Timedelta(hours=h) <= cut))
    p = pd.Series(np.nan, index=idx)
    for s in ("2023-01", "2023-03"):
        a, b = STORMS[s]; w = (idx >= a) & (idx <= b)
        p[w] = (df["gue_h"] + mdl.predict(Xp[cols]))[w]
    cal = pd.read_csv(BASE_DIR / "reports" / "predictions" / f"calibration_predictions_h{h}.csv", index_col=0, parse_dates=True)["pred_hybrid"]
    tst = pd.read_csv(BASE_DIR / "reports" / "predictions" / f"test_predictions_h{h}.csv", index_col=0, parse_dates=True)["pred_hybrid"]
    for s in ("2024-02a", "2024-02b"):
        a, b = STORMS[s]; w = cal.loc[a:b]; p.loc[w.index] = w
    for s in TEST_STORMS:
        a, b = STORMS[s]; w = tst.loc[a:b]; p.loc[w.index] = w
    return p


def build_dataset(df, Xb, mrms_h, h, lag) -> pd.DataFrame:
    base = base_predictions(df, Xb, h)
    MX = MR.mrms_features(mrms_h, df.index, lag)
    obs = df["gue_h_raw"].shift(-h)
    rows = []
    for s, (a, b) in STORMS.items():
        w = (df.index >= a) & (df.index <= b)
        D = pd.DataFrame({"storm": s, "base": base[w], "obs": obs[w], "gue_h": df["gue_h"][w]})
        D["pred_delta"] = D["base"] - D["gue_h"]; D["resid"] = D["obs"] - D["base"]
        for c in ("gue_dh_3h", "gue_dh_6h", *ASOS):
            D[c] = Xb[c][w]
        for c in MRMS:
            D[c] = MX[c][w]
        rows.append(D)
    D = pd.concat(rows)
    return D.dropna(subset=["base", "obs", *CTX, *ASOS, *MRMS])


def _rmse_table(D, pred, storms):
    out = {}
    for name, m in (("all_rows", np.ones(len(D), bool)), ("obs_ge15", (D["obs"] >= 15).to_numpy()), ("obs_ge29", (D["obs"] >= 29).to_numpy())):
        out[name] = {"n": int(m.sum()), "rmse": M.rmse((D["obs"] - pred)[m]) if m.any() else None}
    out["per_storm_rmse"] = {s: M.rmse((D["obs"] - pred)[(D.storm == s).to_numpy()]) for s in storms if (D.storm == s).any()}
    return out


def run(horizons=(3, 6, 12, 24), lag=MR.MRMS_AVAIL_LAG_H, verbose=True) -> dict:
    df = build_hourly_dataset(); Xb = build_base_features(df); mrms_h = MR.load_hourly()
    res = {"mrms_hours_available": int(len(mrms_h)), "availability_lag_h": lag, "horizons": {}}
    for h in horizons:
        D = build_dataset(df, Xb, mrms_h, h, lag)
        storms = [s for s in STORMS if (D.storm == s).any()]
        early = [s for s in storms if s not in TEST_STORMS]
        r = {"n_rows": int(len(D)), "rows_per_storm": D.storm.value_counts().to_dict(), "forward": {}, "loso": {}}
        te = D[D.storm.isin(TEST_STORMS)]; tr = D[~D.storm.isin(TEST_STORMS)]
        r["forward"]["base"] = _rmse_table(te, te["base"], TEST_STORMS)
        r["loso"]["base"] = _rmse_table(D, D["base"], storms)
        for name, cols in CONFIGS.items():
            a = _loso_alpha(tr, cols, early)
            f = _ridge_fit(tr[cols].to_numpy(), tr["resid"].to_numpy(), a)
            r["forward"][name] = {**_rmse_table(te, te["base"] + f(te[cols].to_numpy()), TEST_STORMS), "alpha": a}
            pred = pd.Series(np.nan, index=D.index); pred = pd.Series(D["base"].to_numpy().copy(), index=range(len(D))); Dr = D.reset_index(drop=True)
            for s in storms:
                trn = Dr[Dr.storm != s]; a2 = _loso_alpha(trn, cols, [x for x in storms if x != s])
                f2 = _ridge_fit(trn[cols].to_numpy(), trn["resid"].to_numpy(), a2)
                m = (Dr.storm == s).to_numpy(); pred[m] = Dr["base"][m] + f2(Dr.loc[m, cols].to_numpy())
            r["loso"][name] = _rmse_table(Dr, pred.to_numpy(), storms)
        res["horizons"][f"h_{h}h"] = r
        if verbose:
            print(f"\n+{h}h  rows {len(D)} (test-storm rows {len(te)})")
            for scope in ("forward", "loso"):
                print(f"  {scope:<8}" + "".join(f"{k:>16}" for k in r[scope]))
                for reg in ("all_rows", "obs_ge15", "obs_ge29"):
                    print(f"   {reg:<9}" + "".join(f"{(r[scope][k][reg]['rmse'] if r[scope][k][reg]['rmse'] is not None else float('nan')):16.3f}" for k in r[scope]))
    return res


if __name__ == "__main__":
    out = run(); save_json(out, BASE_DIR / "reports" / "mrms_experiment.json")
