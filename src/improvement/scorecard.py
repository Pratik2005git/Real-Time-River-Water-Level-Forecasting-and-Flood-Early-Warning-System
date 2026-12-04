#!/usr/bin/env python3
"""Full scorecard (point-forecast score + interval calibration + audit gates) from the saved reports."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.loader import BASE_DIR
from src.improvement import scorer as S
from src.models.config import load_active
from src.models.train_and_evaluate import save_json

REP = BASE_DIR / "reports"


def build() -> dict:
    by_h, cov = {}, {"overall": [], "flood": []}
    summ = json.loads((REP / "model_validation_summary.json").read_text())
    for h in S.HORIZON_WEIGHTS:
        P = pd.read_csv(REP / "predictions" / f"test_predictions_h{h}.csv", index_col=0, parse_dates=True).dropna(subset=["obs_target_ft", "pred_hybrid", "pred_persistence"])
        by_h[h] = S.components(P["obs_target_ft"], P["pred_hybrid"], P["pred_persistence"], P.index + pd.Timedelta(hours=h))
        c = summ["horizons"][f"h_{h}h"]["conformal_90"]["aci"]
        cov["overall"].append(c["Overall"]["coverage"]); cov["flood"].append(c["Flood_Stages_ge_29ft"]["coverage"])
    pers = {h: S.components(*(lambda P: (P["obs_target_ft"], P["pred_persistence"], P["pred_persistence"], P.index + pd.Timedelta(hours=h)))(
        pd.read_csv(REP / "predictions" / f"test_predictions_h{h}.csv", index_col=0, parse_dates=True).dropna(subset=["obs_target_ft", "pred_persistence"]))) for h in S.HORIZON_WEIGHTS}
    point = S.horizon_composite(by_h)
    gates = json.loads((REP / "gate_report.json").read_text())["gates"]
    card = S.full_scorecard(point, cov, gates)
    from src.improvement.regression_check import model_version_hash
    card.update({"model_config": load_active().short(), "model_version": model_version_hash(), "point_components_by_horizon": {f"h_{h}h": c for h, c in by_h.items()},
                 "persistence_point_score_reference": S.horizon_composite(pers), "test_period_only": True,
                 "interpretation": "score is a relative yardstick for comparing versions; skill components are zero for persistence by construction"})
    save_json(card, REP / "scorecard.json")
    return card


if __name__ == "__main__":
    c = build(); print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in c.items() if k in ("point_forecast_score", "interval_calibration_score", "audit_gate_score", "overall_score", "model_config")})
