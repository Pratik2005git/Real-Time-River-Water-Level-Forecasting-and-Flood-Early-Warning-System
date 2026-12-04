#!/usr/bin/env python3
"""
Value of FORECAST rainfall at +3..+24 h, using the same residual-correction design as src/models/mrms_experiment.py.

Configs (ridge correction of the existing model's residual, evaluated on storm windows):
    ctx_only | ctx+ASOS (observed rain the base model already had) | ctx+MRMS (observed radar rain) | ctx+QPF | ctx+MRMS+QPF
`run(qpf_table)` accepts a real CNRFC QPF table; `oracle(sigma)` feeds in a synthetic table built from the observed radar rain
(sigma=0 is a PERFECT forecast = upper bound; larger sigma = noisier forecast).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import mrms as MR
from src.data.features import build_base_features
from src.data.loader import BASE_DIR, build_hourly_dataset
from src.data.qpf import qpf_features, synthetic_qpf_from_hourly
from src.models import mrms_experiment as E
from src.models.train_and_evaluate import save_json

QPF = ["qpf_6h", "qpf_12h", "qpf_24h"]
CONFIGS = {"ctx_only": E.CTX, "ctx+ASOS": E.CTX + E.ASOS, "ctx+MRMS": E.CTX + E.MRMS, "ctx+QPF": E.CTX + QPF, "ctx+MRMS+QPF": E.CTX + E.MRMS + QPF}


def _dataset(df, Xb, mrms_h, qpf_tab, h):
    D = E.build_dataset(df, Xb, mrms_h, h, MR.MRMS_AVAIL_LAG_H)
    Q = qpf_features(qpf_tab, df.index)
    for c in QPF:
        D[c] = Q[c].reindex(D.index)
    return D.dropna(subset=QPF)


def run(qpf_table: pd.DataFrame, horizons=(3, 6, 12, 24), verbose=True) -> dict:
    df = build_hourly_dataset(); Xb = build_base_features(df); mrms_h = MR.load_hourly()
    res = {"horizons": {}}
    for h in horizons:
        D = _dataset(df, Xb, mrms_h, qpf_table, h).reset_index(drop=True)
        storms = [s for s in E.STORMS if (D.storm == s).any()]
        te, tr = D[D.storm.isin(E.TEST_STORMS)], D[~D.storm.isin(E.TEST_STORMS)]
        r = {"n_rows": int(len(D)), "forward": {"base": E._rmse_table(te, te["base"], E.TEST_STORMS)}, "loso": {"base": E._rmse_table(D, D["base"], storms)}}
        for name, cols in CONFIGS.items():
            a = E._loso_alpha(tr, cols, [s for s in storms if s not in E.TEST_STORMS])
            f = E._ridge_fit(tr[cols].to_numpy(), tr["resid"].to_numpy(), a)
            r["forward"][name] = E._rmse_table(te, te["base"] + f(te[cols].to_numpy()), E.TEST_STORMS)
            pred = D["base"].to_numpy().copy()
            for s in storms:
                trn = D[D.storm != s]; a2 = E._loso_alpha(trn, cols, [x for x in storms if x != s])
                f2 = E._ridge_fit(trn[cols].to_numpy(), trn["resid"].to_numpy(), a2); m = (D.storm == s).to_numpy()
                pred[m] = D["base"][m] + f2(D.loc[m, cols].to_numpy())
            r["loso"][name] = E._rmse_table(D, pred, storms)
        res["horizons"][f"h_{h}h"] = r
        if verbose:
            print(f"+{h}h rows {len(D)}   LOSO RMSE (all storm rows): " + "  ".join(f"{k} {v['all_rows']['rmse']:.3f}" for k, v in r["loso"].items()) +
                  "\n      forward (test storms):            " + "  ".join(f"{k} {v['all_rows']['rmse']:.3f}" for k, v in r["forward"].items()), flush=True)
    return res


def oracle(sigmas=(0.0, 0.5, 1.0), horizons=(3, 6, 12, 24)) -> dict:
    mrms_h = MR.load_hourly()
    # only complete 6-h windows exist inside the downloaded storm days; that is where the oracle table is defined
    rain = mrms_h["mrms_mean_mm"]
    out = {"note": "oracle: synthetic QPF built from observed MRMS rain. sigma=0 is a perfect forecast (upper bound), not a real forecast.", "sigma": {}}
    for s in sigmas:
        print(f"\n=== oracle forecast error sigma={s} ===", flush=True)
        out["sigma"][str(s)] = run(synthetic_qpf_from_hourly(rain, sigma=s), horizons)
    return out


if __name__ == "__main__":
    save_json(oracle(), BASE_DIR / "reports" / "forecast_rain_oracle_experiment.json")
