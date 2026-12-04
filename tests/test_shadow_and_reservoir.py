import numpy as np
import pandas as pd


def test_parse_multi_site_usgs_rdb_and_iem_csv():
    from tools.live_shadow_runner import parse_iem_asos_csv, parse_multi_site_usgs_rdb

    rdb = (
        "# comment\n"
        "agency_cd\tsite_no\tdatetime\ttz_cd\t1_00060\t1_00060_cd\t2_00065\t2_00065_cd\n"
        "5s\t15s\t20d\t6s\t14n\t10s\t14n\t10s\n"
        "USGS\t11467000\t2025-02-05 04:00\tPST\t40000\tP\t32.5\tP\n"
        "agency_cd\tsite_no\tdatetime\ttz_cd\t1_00060\t1_00060_cd\t2_00065\t2_00065_cd\n"
        "5s\t15s\t20d\t6s\t14n\t10s\t14n\t10s\n"
        "USGS\t11464000\t2025-02-05 04:00\tPST\t31000\tP\t19.2\tP\n"
    )
    parsed = parse_multi_site_usgs_rdb(rdb)
    assert set(parsed.keys()) == {"11467000", "11464000"}
    assert parsed["11467000"].index[0] == pd.Timestamp("2025-02-05 12:00:00")
    assert abs(parsed["11467000"]["stage_ft"].iloc[0] - 32.5) < 1e-6

    idx = pd.date_range("2025-02-05 12:00", periods=3, freq="h")
    csv_txt = "station,valid,p01i\nSTS,2025-02-05 11:53,0.50\nUKI,2025-02-05 11:53,1.50\nSTS,2025-02-05 12:53,T\n"
    rain = parse_iem_asos_csv(csv_txt, idx)
    assert abs(rain.loc[pd.Timestamp("2025-02-05 12:00")] - 25.4) < 1e-6
    assert rain.loc[pd.Timestamp("2025-02-05 13:00")] == 0.0


def test_reservoir_features_are_strictly_causal():
    from src.models.reservoir_experiment import build_reservoir_features

    idx = pd.date_range("2025-02-01 00:00", periods=48, freq="h")
    rng = np.random.default_rng(1)
    res = pd.DataFrame({"mend_q": rng.uniform(100, 1500, 48), "sono_q": rng.uniform(50, 2000, 48)}, index=idx)
    gue_q = pd.Series(rng.uniform(2000, 25000, 48), index=idx)

    f1 = build_reservoir_features(res, gue_q)
    res_pert = res.copy()
    res_pert.iloc[30:, :] = 999999.0
    f2 = build_reservoir_features(res_pert, gue_q)

    diff = np.nanmax(np.abs(f1.iloc[:30].fillna(-1).to_numpy() - f2.iloc[:30].fillna(-1).to_numpy()))
    assert diff == 0.0
    assert set(["mend_q", "sono_q", "res_q_sum", "res_q_share"]).issubset(f1.columns)
