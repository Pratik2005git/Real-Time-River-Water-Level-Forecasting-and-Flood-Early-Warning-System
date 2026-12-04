import numpy as np
import pandas as pd
from src.models import metrics as M


def test_rmse_mae_known_values():
    assert abs(M.rmse([3, 4]) - np.sqrt(12.5)) < 1e-12
    assert M.mae([-1, 3]) == 2.0


def test_kge_perfect_and_degraded():
    o = np.array([1.0, 2.0, 5.0, 3.0, 4.0])
    assert abs(M.kge(o, o) - 1.0) < 1e-12
    assert M.kge(o, o * 2) < 1.0


def test_pss_reference():
    assert abs(M.pss([1, 1], [2, 2]) - 0.5) < 1e-12


def test_contingency_counts():
    c = M.contingency([33, 33, 10, 10], [33, 10, 33, 10], 32)
    assert (c["hits"], c["false_alarms"], c["misses"]) == (1, 1, 1)
    assert abs(c["CSI"] - 1 / 3) < 1e-12


def test_diebold_mariano_detects_better_model_and_antisymmetric():
    rng = np.random.default_rng(0)
    e_good, e_bad = rng.normal(0, 0.5, 1500), rng.normal(0, 1.0, 1500)
    s1, p1 = M.diebold_mariano(e_good, e_bad, 6)
    s2, _ = M.diebold_mariano(e_bad, e_good, 6)
    assert s1 < 0 and p1 < 1e-6 and abs(s1 + s2) < 1e-9


def test_episodes_split_on_gap():
    idx = pd.date_range("2025-01-01", periods=400, freq="h")
    s = pd.Series(10.0, index=idx); s.iloc[10:20] = 30; s.iloc[300:310] = 35
    eps = M.episodes(s, 29)
    assert len(eps) == 2 and eps[1]["crest_value"] == 35


def test_block_bootstrap_interval_contains_point_estimate():
    rng = np.random.default_rng(1)
    o = rng.normal(10, 3, 2000); p = o + rng.normal(0, 0.4, 2000); r = o + rng.normal(0, 1, 2000)
    ci = M.block_bootstrap_ci(o, p, r, block=48, n_boot=100)
    assert ci["RMSE_ft"][0] < M.rmse(o - p) < ci["RMSE_ft"][1]
