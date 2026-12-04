import io
import zipfile
import numpy as np
import pandas as pd
import pytest
from src.early_warning import nws_comparison as N


def _zip(path, csv_name, text):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(csv_name, text)


def _layout_a(issue, stages):
    t0 = issue - pd.Timedelta(hours=len(stages) // 2)
    rows = "\n".join(f"{(t0 + pd.Timedelta(hours=i)):%Y-%m-%d %H:%M:%S},{s}" for i, s in enumerate(stages))
    return "GMT,SSTG\n" + rows


def _layout_b(issue, stages):
    t0 = issue - pd.Timedelta(hours=len(stages) // 2)
    rows = "\n".join(f"{(t0 + pd.Timedelta(hours=i)):%Y-%m-%d %H:%M:%S},1.0,{s}" for i, s in enumerate(stages))
    return "GMT,HEAC1,GUEC1\n,QINE,SSTG\n" + rows


def test_issue_time_from_file_name():
    assert N.issue_time_from_name("x/2025020512_RussianNapa_csv_export.zip") == pd.Timestamp("2025-02-05 12:00")
    with pytest.raises(ValueError):
        N.issue_time_from_name("whatever.zip")


@pytest.mark.parametrize("layout,csvname", [(_layout_a, "GUEC1_hourly.csv"), (_layout_b, "RussianNapa_all.csv")])
def test_parser_handles_both_layouts_and_marks_forecast_rows(tmp_path, layout, csvname):
    issue = pd.Timestamp("2025-02-05 12:00"); stages = list(np.linspace(20, 30, 48))
    z = tmp_path / "2025020512_RussianNapa_csv_export.zip"; _zip(z, csvname, layout(issue, stages))
    df = N.load_cycle(z)
    assert len(df) == 48 and df["issue_time_utc"].nunique() == 1
    assert (df.loc[df.is_forecast, "valid_time_utc"] > issue).all() and not df.loc[~df.is_forecast, "valid_time_utc"].gt(issue).any()
    assert abs(df["stage_ft"].iloc[0] - 20) < 1e-9


def test_parser_fails_loudly_instead_of_guessing(tmp_path):
    z = tmp_path / "2025020512_RussianNapa_csv_export.zip"; _zip(z, "GUEC1.csv", "GMT,FLOW\n2025-02-05 00:00:00,3\n")
    with pytest.raises(ValueError, match="no stage column"):
        N.load_cycle(z)
    z2 = tmp_path / "2025020600_RussianNapa_csv_export.zip"; _zip(z2, "other.csv", "GMT,XXXC1\n,SSTG\n2025-02-05 00:00:00,3\n")
    with pytest.raises(ValueError, match="no CSV with GUEC1"):
        N.load_cycle(z2)


def test_observed_consistency_detects_offset():
    idx = pd.date_range("2025-02-01", periods=100, freq="h"); usgs = pd.Series(np.linspace(10, 30, 100), index=idx)
    nws = pd.DataFrame({"issue_time_utc": idx[-1], "valid_time_utc": idx, "stage_ft": usgs.values - 2.6, "is_forecast": False})
    r = N.check_observed_consistency(nws, usgs)
    assert abs(r["mean_offset_ft"] + 2.6) < 1e-9 and r["verdict"].startswith("OFFSET")
    nws["stage_ft"] = usgs.values + 0.05
    assert N.check_observed_consistency(nws, usgs)["verdict"].startswith("consistent")


def test_pairs_and_comparison_rank_the_better_forecaster_first():
    rng = np.random.default_rng(0); idx = pd.date_range("2025-02-01", periods=400, freq="h")
    obs = pd.Series(20 + 10 * np.sin(np.arange(400) / 30.0), index=idx)
    cycles = idx[24:300:6]; nws_rows, ours = [], {h: [] for h in N.HORIZONS}
    for c in cycles:
        for h in N.HORIZONS:
            v = c + pd.Timedelta(hours=h)
            nws_rows.append({"issue_time_utc": c, "valid_time_utc": v, "stage_ft": obs[v] + rng.normal(0, 1.5), "is_forecast": True})
            ours[h].append({"t": c, "pred_hybrid": obs[v] + rng.normal(0, 0.3), "pred_persistence": obs[c], "hy_lo_aci": obs[v] - 1, "hy_hi_aci": obs[v] + 1})
    ours = {h: pd.DataFrame(r).set_index("t") for h, r in ours.items()}
    pairs = N.build_pairs(pd.DataFrame(nws_rows), ours, obs)
    assert len(pairs) == len(cycles) * len(N.HORIZONS)
    res = N.compare(pairs)
    h6 = res["by_horizon"]["h_6h"]["all"]
    assert h6["rmse_ours"] < h6["rmse_nws"] and res["by_horizon"]["h_6h"]["ours_interval_coverage"] > 0.9
    assert res["by_horizon"]["h_6h"]["all"]["dm_ours_vs_nws"]["dm_stat"] < 0


def test_mislabelled_zip_is_rejected_with_a_clear_message(tmp_path):
    z = tmp_path / "2025020512_RussianNapa_csv_export.zip"
    _zip(z, "2026112612_Humboldt_csv_export.csv", "GMT,MHSN2\n,QINE\n2026-11-21 12:00:00,0.003\n")
    with pytest.raises(ValueError, match="Humboldt.*mislabelled|mislabelled"):
        N.load_cycle(z)


def test_real_cnrfc_layout_wide_header_station_row_then_parameter_row():
    # header copied from a real CNRFC export (Humboldt group): station-id row, then parameter row, hourly GMT rows
    text = "GMT,MHSN2,DEVN2,HREN2\n,QINE,QINE,QINE\n2026-11-21 12:00:00,0.00289,0.01002,0.00757\n2026-11-21 13:00:00,0.00303,0.00986,0.00757\n"
    df = N._parse_csv(text, "2026112612_Humboldt_csv_export.csv", point="DEVN2", param="QINE")
    assert list(df["stage_ft"]) == [0.01002, 0.00986] and df["valid_time_utc"].iloc[0] == pd.Timestamp("2026-11-21 12:00")


def test_rioc1_qine_cycle_loads_kcfs_and_cfs(tmp_path):
    z = tmp_path / "2025020512_RussianNapa_csv_export.zip"
    text = "GMT,HEAC1,RIOC1,GUEC1\n,QINE,QINE,QINE\n2025-02-05 11:00:00,35.0,30.7,36.9\n2025-02-05 13:00:00,34.0,31.2,37.4\n"
    _zip(z, "2025020512_RussianNapa_csv_export.csv", text)
    df = N.load_cycle(z, point="RIOC1", param="QINE")
    assert list(df["q_kcfs"]) == [30.7, 31.2]
    assert list(df["q_cfs"]) == [30700.0, 31200.0]
    assert list(df["is_forecast"]) == [False, True]


def test_observed_flow_consistency_and_rating_curve():
    idx = pd.date_range("2025-02-01", periods=100, freq="h")
    q = pd.Series(np.geomspace(200.0, 40000.0, 100), index=idx)
    h = pd.Series(3.0 + 3.2 * np.log(q / 100.0), index=idx)
    nws_q = pd.DataFrame({"issue_time_utc": idx[-1], "valid_time_utc": idx, "q_cfs": q.values * 1.005, "is_forecast": False})
    r = N.check_observed_flow_consistency(nws_q, q, h)
    assert r["verdict"].startswith("consistent") and r["corr"] > 0.999
    rc = N.fit_empirical_rating_curve(q, h, n_bins=30)
    pred_h = N.apply_rating_curve(rc, q.values)
    assert np.sqrt(np.mean((pred_h - h.values) ** 2)) < 0.5
