#!/usr/bin/env python3
"""
Recursive (iterative) model improvement with guard-rails.

Each round:  diagnose the weakest score component -> propose neighbouring configurations (storm weighting, capacity,
regularisation) -> score every candidate on SELECTION folds -> accept the best only if it beats the incumbent by a margin
and is not worse in any fold -> repeat with the new incumbent; shrink the step size when a round fails; stop when
nothing improves.

Guard-rails against fooling ourselves:
  * Selection uses expanding-window folds on water years 2022-2024 only (train strictly before each fold).
  * The 2024-10-01+ test period is NEVER touched by the loop; it is evaluated exactly once, after the final choice.
  * Every candidate, score and decision is logged to reports/improvement_log.json.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd

from src.data.features import FEATURE_SETS, add_physics_features, build_base_features, make_target
from src.data.loader import BASE_DIR, build_hourly_dataset
from src.hydrology.routing import PhysicalRoutingModel
from src.improvement import scorer as S
from src.models import metrics as M
from src.models import train_and_evaluate as T
from src.models.config import ACTIVE_PATH, ModelConfig
from src.models.train_and_evaluate import save_json

FOLD_WY = (2022, 2023, 2024)
HZ = (6, 12, 24)
MARGIN = 0.5            # score points a candidate must gain
MAX_FOLD_REGRESSION = 1.5
COLS = FEATURE_SETS["M5_Full_Physics_Informed"]


def prepare(df):
    idx = df.index; Xb = build_base_features(df); prep = {}
    for wy in FOLD_WY:
        start, end = pd.Timestamp(f"{wy-1}-10-01 00:00"), pd.Timestamp(f"{wy}-09-30 23:00"); cut = start - pd.Timedelta(hours=1)
        ph = PhysicalRoutingModel().fit(df.loc[idx <= cut, "hea_q"], df.loc[idx <= cut, "gue_q"], df.loc[idx <= cut, "gue_h"], train_end=cut)
        for h in HZ:
            Xp = add_physics_features(Xb, df, ph, h)[COLS]; y = make_target(df, h); ok = y.notna().to_numpy()
            prep[(wy, h)] = dict(X=Xp, y=y, tr=ok & (idx + pd.Timedelta(hours=h) <= cut), te=ok & (idx >= start) & (idx <= end),
                                 cur=df["gue_h"].to_numpy(), tstage=(df["gue_h"] + y).to_numpy(), idx=idx)
    return prep


def evaluate(cfg: ModelConfig, prep) -> dict:
    pooled = {h: {"obs": [], "pred": [], "ref": [], "tt": []} for h in HZ}; fold_scores = {}
    per_fold_h = {}
    for wy in FOLD_WY:
        for h in HZ:
            p = prep[(wy, h)]
            m = T._fit(p["X"], p["y"], p["tr"], cfg, p["tstage"])
            pred = p["cur"][p["te"]] + m.predict(p["X"][p["te"]])
            obs, ref, tt = p["tstage"][p["te"]], p["cur"][p["te"]], p["idx"][p["te"]] + pd.Timedelta(hours=h)
            per_fold_h.setdefault(wy, {})[h] = S.components(obs, pred, ref, tt)
            for k, v in (("obs", obs), ("pred", pred), ("ref", ref), ("tt", tt)):
                pooled[h][k].append(v)
        fold_scores[wy] = S.horizon_composite(per_fold_h[wy])
    comps = {h: S.components(np.concatenate(v["obs"]), np.concatenate(v["pred"]), np.concatenate(v["ref"]), np.concatenate([np.asarray(t) for t in v["tt"]]).astype("datetime64[ns]")) for h, v in pooled.items()}
    return {"score": S.horizon_composite(comps), "components": comps, "fold_scores": fold_scores}


def diagnose(ev) -> str:
    """Component with the largest weighted shortfall (pooled over horizons)."""
    short = {}
    for k, w in S.WEIGHTS.items():
        vals = [c[k] for c in ev["components"].values() if np.isfinite(c[k])]
        if vals:
            short[k] = w * (1 - float(np.mean(vals)))
    return max(short, key=short.get)


def neighbors(cfg: ModelConfig, f: float, seen: set):
    out = []
    def add(tag, desc, **kw):
        c = cfg.with_(**kw); key = json.dumps(c.to_dict(), sort_keys=True)
        if key not in seen and c != cfg:
            seen.add(key); out.append((tag, desc, c))
    up = lambda v, lo, hi, g=f: (min(hi, max(lo, v * g)), min(hi, max(lo, v / g)))
    w29u, w29d = up(max(cfg.w29, 1.5), 1, 60); w15u, w15d = up(max(cfg.w15, 1.5), 1, 30)
    add("storm", "w29 up", w29=round(w29u, 2)); add("storm", "w29 down", w29=round(max(1.0, cfg.w29 / f), 2))
    add("storm", "w15 up", w15=round(w15u, 2)); add("storm", "w15 down", w15=round(max(1.0, cfg.w15 / f), 2))
    add("storm", "w15+w29 up", w15=round(w15u, 2), w29=round(w29u, 2))
    for name, lo, hi, g in (("max_leaf_nodes", 8, 96, f), ("max_iter", 100, 800, 1 + (f - 1) / 2 * 1.0), ("learning_rate", 0.02, 0.15, 1 + (f - 1) * 0.75),
                            ("min_samples_leaf", 10, 200, f), ("l2_regularization", 0.0, 100.0, 10.0)):
        v = getattr(cfg, name)
        a, b = (v * g, v / g) if name != "l2_regularization" else (v * g if v > 0 else 1.0, v / g if v > 0.1 else 0.0)
        cast = int if isinstance(v, int) else float
        add("capacity" if name in ("max_leaf_nodes", "max_iter", "learning_rate") else "regularize", f"{name} up", **{name: cast(round(min(hi, max(lo, a)), 4))})
        add("capacity" if name in ("max_leaf_nodes", "max_iter", "learning_rate") else "regularize", f"{name} down", **{name: cast(round(min(hi, max(lo, b)), 4))})
    return out


def run(max_rounds: int = 5, verbose: bool = True) -> dict:
    t0 = time.time(); df = build_hourly_dataset(); prep = prepare(df)
    base = ModelConfig(); best, best_ev = base, evaluate(base, prep)
    seen = {json.dumps(base.to_dict(), sort_keys=True)}
    log = {"objective": "point-forecast score on selection folds (WY2022-WY2024, expanding window); test period untouched",
           "weights": S.WEIGHTS, "margin_points": MARGIN, "baseline": {"config": base.to_dict(), "score": best_ev["score"], "fold_scores": best_ev["fold_scores"],
           "components": best_ev["components"]}, "rounds": []}
    if verbose:
        print(f"baseline score {best_ev['score']:.2f}  folds {{{', '.join(f'{k}: {v:.1f}' for k, v in best_ev['fold_scores'].items())}}}  ({time.time()-t0:.0f}s)", flush=True)
    step, failed_at_small = 2.0, False
    for r in range(1, max_rounds + 1):
        weak = diagnose(best_ev); cands = neighbors(best, step, seen)
        prio = {"storm": 0, "capacity": 1, "regularize": 2} if weak in ("skill_flood", "peak", "detect_csi32", "skill_high") else {"capacity": 0, "regularize": 1, "storm": 2}
        cands.sort(key=lambda c: prio[c[0]])
        rec = {"round": r, "step": step, "weakest_component": weak, "incumbent_score": best_ev["score"], "candidates": []}
        results = []
        for tag, desc, cfg in cands:
            ev = evaluate(cfg, prep); d = ev["score"] - best_ev["score"]
            folds = {k: ev["fold_scores"][k] - best_ev["fold_scores"][k] for k in ev["fold_scores"]}
            scorable = [v for v in folds.values() if np.isfinite(v)]
            ok = d >= MARGIN and all(v >= -MAX_FOLD_REGRESSION for v in scorable) and sum(v > 0 for v in scorable) >= math.ceil(len(scorable) / 2)
            results.append((d, ok, cfg, ev))
            rec["candidates"].append({"move": f"{tag}: {desc}", "config": cfg.short(), "score": ev["score"], "delta": d, "fold_deltas": folds, "eligible": bool(ok)})
            if verbose:
                print(f"  r{r} {tag:<10} {desc:<22} score {ev['score']:6.2f}  Δ {d:+6.2f}  folds {', '.join(f'{v:+.1f}' for v in scorable)}  {'ELIGIBLE' if ok else ''}", flush=True)
        elig = [x for x in results if x[1]]
        if elig:
            d, _, cfg, ev = max(elig, key=lambda x: x[0]); best, best_ev = cfg, ev
            rec["accepted"] = {"config": cfg.to_dict(), "score": ev["score"], "delta": d}
            if verbose:
                print(f" ROUND {r}: accepted [{cfg.short()}] score {ev['score']:.2f} ({d:+.2f}); {time.time()-t0:.0f}s", flush=True)
        else:
            rec["accepted"] = None
            if verbose:
                print(f" ROUND {r}: no candidate cleared the margin/guard-rails (step {step})", flush=True)
            if step > 1.4 and not failed_at_small:
                step = 1.4; failed_at_small = True; log["rounds"].append(rec); continue    # refine with smaller steps once
            log["rounds"].append(rec); break
        log["rounds"].append(rec)
    log["selected"] = {"config": best.to_dict(), "summary": best.short(), "score": best_ev["score"], "fold_scores": best_ev["fold_scores"], "components": best_ev["components"]}
    log["selection_gain_points"] = best_ev["score"] - log["baseline"]["score"]
    log["runtime_s"] = time.time() - t0
    return log


def heldout_check(base: ModelConfig, best: ModelConfig, verbose=True) -> dict:
    """ONE-SHOT evaluation on the untouched test period (train <= 2023-09-30), for both configurations."""
    df = build_hourly_dataset(); idx = df.index; Xb = build_base_features(df)
    ph = PhysicalRoutingModel().fit(df.loc[idx <= T.TRAIN_END, "hea_q"], df.loc[idx <= T.TRAIN_END, "gue_q"], df.loc[idx <= T.TRAIN_END, "gue_h"], train_end=T.TRAIN_END)
    out = {"note": "evaluated once after selection; never fed back into the search", "horizons": {}}
    per = {"baseline": {}, "selected": {}}
    for h in (1, 3, 6, 12, 24):
        Xp = add_physics_features(Xb, df, ph, h)[COLS]; y = make_target(df, h); mk = T._split_masks(idx, y, h)
        tstage = (df["gue_h"] + y).to_numpy(); te = mk["test"] & y.notna().to_numpy()
        obs, ref, tt = tstage[te], df["gue_h"].to_numpy()[te], idx[te] + pd.Timedelta(hours=h)
        out["horizons"][f"h_{h}h"] = {}
        for name, cfg in (("baseline", base), ("selected", best)):
            pred = ref + T._fit(Xp, y, mk["train"], cfg, tstage).predict(Xp[te])
            comp = S.components(obs, pred, ref, tt); per[name][h] = comp
            reg = {k: M.rmse((obs - pred)[m]) for k, m in (("all", np.ones(len(obs), bool)), ("ge15", obs >= 15), ("ge29", obs >= 29)) if m.any()}
            out["horizons"][f"h_{h}h"][name] = {"rmse": reg, "components": comp, "score": S.composite(comp)}
    for name in per:
        out[f"{name}_point_score"] = S.horizon_composite({h: c for h, c in per[name].items() if h in HZ})
    out["test_gain_points"] = out["selected_point_score"] - out["baseline_point_score"]
    return out


if __name__ == "__main__":
    log = run()
    print("\nselected:", log["selected"]["summary"], "| selection gain %+.2f points" % log["selection_gain_points"], flush=True)
    hc = heldout_check(ModelConfig(), ModelConfig(**log["selected"]["config"]))
    log["heldout_test"] = hc
    save_json(log, BASE_DIR / "reports" / "improvement_log.json")
    print(f"HELD-OUT TEST (one shot): baseline {hc['baseline_point_score']:.2f} -> selected {hc['selected_point_score']:.2f}  ({hc['test_gain_points']:+.2f} points)")
    for h, v in hc["horizons"].items():
        print(f"  {h}: RMSE>=29 {v['baseline']['rmse'].get('ge29', float('nan')):.3f} -> {v['selected']['rmse'].get('ge29', float('nan')):.3f} | all {v['baseline']['rmse']['all']:.3f} -> {v['selected']['rmse']['all']:.3f}")
