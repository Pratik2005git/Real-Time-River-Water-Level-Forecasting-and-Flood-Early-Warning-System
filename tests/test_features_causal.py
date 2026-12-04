import numpy as np
import pandas as pd
from src.data import features as F
from src.models import train_and_evaluate as T


def _synthetic(n=900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    d = {}
    for k in ("gue", "hea", "hop", "cal"):
        d[f"{k}_h"] = np.abs(np.cumsum(rng.normal(0, 0.1, n))) + 3
    for k in ("gue", "hea", "hop"):
        d[f"{k}_q"] = np.abs(np.cumsum(rng.normal(0, 20, n))) + 500
    d["rain_mm"] = rng.exponential(0.2, n)
    df = pd.DataFrame(d, index=idx)
    df["gue_h_raw"] = df["gue_h"]
    return df


def test_features_at_t_unchanged_by_future_data():
    df = _synthetic()
    t = 700
    pert = df.copy()
    for c in pert.columns:
        v = pert[c].to_numpy().copy(); v[t + 1:] = np.random.default_rng(9).uniform(0, 100, len(v) - t - 1); pert[c] = v
    a, b = F.build_base_features(df).iloc[t], F.build_base_features(pert).iloc[t]
    assert ((a - b).abs().fillna(0) < 1e-12).all() and (a.isna() == b.isna()).all()


def test_target_is_future_value_and_not_a_feature():
    df = _synthetic()
    y = F.make_target(df, 6)
    assert abs(y.iloc[10] - (df["gue_h_raw"].iloc[16] - df["gue_h"].iloc[10])) < 1e-12
    assert not any("target" in c or "future" in c for cols in F.FEATURE_SETS.values() for c in cols)


def test_split_purge_masks_never_reach_into_later_periods():
    idx = pd.date_range("2018-01-01", "2026-11-01", freq="h")
    y = pd.Series(1.0, index=idx)
    for h in F.HORIZONS:
        mk = T._split_masks(idx, y, h)
        assert (idx[mk["train"]] + pd.Timedelta(hours=h)).max() <= T.TRAIN_END
        assert (idx[mk["val"]] + pd.Timedelta(hours=h)).max() <= T.VAL_END
        assert idx[mk["val"]].min() >= T.VAL_START and idx[mk["test"]].min() >= T.TEST_START


def test_antecedent_index_matches_direct_formula():
    r = pd.Series(np.random.default_rng(1).exponential(0.3, 500))
    api = F._antecedent_index(r)
    t = 450
    direct = sum(r.iloc[t - k] * 0.5 ** (k / F.API_HALF_LIFE_H) for k in range(F.API_WINDOW_H))
    assert abs(api.iloc[t] - direct) < 1e-9
