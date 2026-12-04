#!/usr/bin/env python3
"""Flood-episode evaluation computed from the saved out-of-sample test predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.loader import BASE_DIR
from src.models import metrics as M
from src.models.train_and_evaluate import save_json

PRED_DIR = BASE_DIR / "reports" / "predictions"
FLOOD_FT, MINOR_FT = 29.0, 32.0


def load_test_predictions(h: int) -> pd.DataFrame:
    return pd.read_csv(PRED_DIR / f"test_predictions_h{h}.csv", index_col=0, parse_dates=True)


def evaluate_events(horizons=(6, 12)) -> dict:
    out = {"definition": f"episode = hours with observed stage >= {FLOOD_FT} ft separated by > 48 h; window = start-72h .. end+24h",
           "events": []}
    base = load_test_predictions(6)
    obs_series = (base["stage_at_issue_ft"]).copy()            # stage at hourly issue times covers the test period
    eps = M.episodes(obs_series, FLOOD_FT)
    for i, ep in enumerate(eps):
        rec = {"id": f"EVT_TEST_{ep['crest_time']:%Y_%m_%d}", "start": str(ep["start"]), "end": str(ep["end"]),
               "crest_time": str(ep["crest_time"]), "observed_crest_ft": ep["crest_value"], "hours_ge_29ft": ep["hours_above"], "by_horizon": {}}
        for h in horizons:
            T = load_test_predictions(h)
            w = T[(T.index >= ep["start"] - pd.Timedelta(hours=72)) & (T.index <= ep["end"] + pd.Timedelta(hours=24))]
            w = w.dropna(subset=["obs_target_ft", "pred_hybrid", "pred_persistence"])
            e_h, e_p = w["obs_target_ft"] - w["pred_hybrid"], w["obs_target_ft"] - w["pred_persistence"]
            # forecast verifying exactly at the observed crest hour (issued h hours earlier)
            t_issue = ep["crest_time"] - pd.Timedelta(hours=h)
            at = T.loc[[t_issue]] if t_issue in T.index else T.iloc[0:0]
            crest_pred = at["pred_hybrid"]; crest_pers = at["pred_persistence"]
            d = {"window_hours": int(len(w)), "rmse_hybrid_ft": M.rmse(e_h), "rmse_persistence_ft": M.rmse(e_p),
                 "pss": M.pss(e_h, e_p),
                 "forecast_at_crest_hour_hybrid_ft": float(crest_pred.iloc[0]) if len(crest_pred) else None,
                 "forecast_at_crest_hour_persistence_ft": float(crest_pers.iloc[0]) if len(crest_pers) else None,
                 "hybrid_error_at_crest_hour_ft": float(crest_pred.iloc[0] - ep["crest_value"]) if len(crest_pred) else None,
                 "persistence_error_at_crest_hour_ft": float(crest_pers.iloc[0] - ep["crest_value"]) if len(crest_pers) else None}
            if ep["crest_value"] >= MINOR_FT:
                obs_cross = obs_series[(obs_series >= MINOR_FT) & (obs_series.index >= ep["start"] - pd.Timedelta(hours=72))].index
                t_c = obs_cross[0] if len(obs_cross) else None
                if t_c is not None:
                    pre = w[w.index <= t_c]
                    def first_alert(col):
                        hit = pre[pre[col] >= MINOR_FT]
                        return float((t_c - hit.index[0]) / pd.Timedelta(hours=1)) if len(hit) else None
                    d["minor_flood_32ft_first_crossing_utc"] = str(t_c)
                    d["lead_time_hours_hybrid_point"] = first_alert("pred_hybrid")
                    d["lead_time_hours_hybrid_upper90"] = first_alert("hy_hi_aci")
                    d["lead_time_hours_persistence"] = first_alert("pred_persistence")
            rec["by_horizon"][f"h_{h}h"] = d
        out["events"].append(rec)
    out["n_episodes"] = len(eps)
    from src.data.loader import build_hourly_dataset
    out["n_full_record_episodes"] = len(M.episodes(build_hourly_dataset()["gue_h_raw"], FLOOD_FT))
    out["caveat"] = "Few independent storms: treat per-event numbers as case studies, not statistically robust skill."
    return out


if __name__ == "__main__":
    r = evaluate_events()
    save_json(r, BASE_DIR / "reports" / "historical_flood_events_evaluation.json")
    for e in r["events"]:
        print(e["id"], e["observed_crest_ft"], e["by_horizon"]["h_6h"])
