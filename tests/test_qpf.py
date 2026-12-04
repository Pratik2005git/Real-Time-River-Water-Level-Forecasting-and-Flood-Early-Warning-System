import numpy as np
import pandas as pd
from src.data import qpf as Q


def _tab(issue="2025-02-05 12:00", vals=(6, 12, 18, 24)):
    iss = pd.Timestamp(issue)
    return pd.DataFrame([{"issue_time_utc": iss, "period_end_utc": iss + pd.Timedelta(hours=6 * (i + 1)), "period_hours": 6, "qpf_mm": v} for i, v in enumerate(vals)])


def test_prorates_periods_and_sums_horizons():
    idx = pd.DatetimeIndex(["2025-02-05 12:00", "2025-02-05 15:00"])
    F = Q.qpf_features(_tab(), idx, horizons=(6, 12, 24))
    assert F.loc[idx[0], "qpf_6h"] == 6 and F.loc[idx[0], "qpf_12h"] == 18 and F.loc[idx[0], "qpf_24h"] == 60
    # 3 h later: remaining 3 h of period 1 (3 mm) + all of period 2 (12 mm) + first 3 h of period 3 (9 mm) = 24 mm for 12 h
    assert abs(F.loc[idx[1], "qpf_12h"] - 24) < 1e-9


def test_never_uses_an_issuance_from_the_future():
    t = pd.concat([_tab("2025-02-05 12:00", (1, 1, 1, 1)), _tab("2025-02-05 18:00", (100, 100, 100, 100))])
    F = Q.qpf_features(t, pd.DatetimeIndex(["2025-02-05 17:00", "2025-02-05 18:00"]), horizons=(6,))
    assert abs(F["qpf_6h"].iloc[0] - 1) < 1e-9 and abs(F["qpf_6h"].iloc[1] - 100) < 1e-9   # 17:00 sees only the 12:00 issuance


def test_stale_or_too_short_forecasts_are_missing_not_zero():
    idx = pd.DatetimeIndex(["2025-02-06 12:00", "2025-02-05 11:00"])             # 24 h after issue ; before any issue
    F = Q.qpf_features(_tab(), idx, horizons=(6,))
    assert F["qpf_6h"].isna().all()
    idx2 = pd.DatetimeIndex(["2025-02-05 12:00"])
    assert np.isnan(Q.qpf_features(_tab(vals=(5, 5)), idx2, horizons=(24,)).loc[idx2[0], "qpf_24h"])   # forecast does not reach 24 h


def test_synthetic_table_matches_observed_rain_when_perfect():
    idx = pd.date_range("2025-02-05 00:00", periods=96, freq="h"); rain = pd.Series(np.random.default_rng(0).exponential(1.0, 96), index=idx)
    tab = Q.synthetic_qpf_from_hourly(rain, sigma=0.0, days_ahead=2)
    r = tab.iloc[0]; win = rain[(rain.index > r.period_end_utc - pd.Timedelta(hours=6)) & (rain.index <= r.period_end_utc)]
    assert abs(r.qpf_mm - win.sum()) < 1e-9
    noisy = Q.synthetic_qpf_from_hourly(rain, sigma=0.5, days_ahead=2)
    assert not np.allclose(noisy.qpf_mm.values, tab.qpf_mm.values)


def test_parse_cnrfc_qpf_file_ignores_freezing_levels(tmp_path):
    from src.data.qpf import parse_cnrfc_qpf_file
    sample = (
        "FSUS76 KRSA 050153\nHD0RSA\n\n"
        ".BR RSA 20250204 Z /DC02050100\n"
        ".BR1  /DH18/PPQFE/DRH+06/PPQFE/DRH+12/PPQFE\n"
        ":----  Russian / Napa ----\n"
        "HEAC1 0.50/1.00/0.25: 1.75\n"
        "GUEC1 0.50/1.00/0.25: 1.75\n"
        ".END\n"
        ":----  Freezing Levels (must be ignored) ----\n"
        "HEAC1 7.4/8.3/7.4\n"
    )
    f = tmp_path / "RNOHD0RSA.20250205.0154z"
    f.write_text(sample, encoding="utf-8")
    df = parse_cnrfc_qpf_file(f)
    assert len(df) == 3
    assert df["issue_time_utc"].iloc[0] == pd.Timestamp("2025-02-05 01:54:00")
    assert df["period_end_utc"].iloc[0] == pd.Timestamp("2025-02-04 18:00:00")
    assert df["period_end_utc"].iloc[2] == pd.Timestamp("2025-02-05 06:00:00")
    assert abs(df["qpf_mm"].iloc[1] - 25.4) < 1e-6


def test_qpf_promotion_constants_and_missing_fallback(tmp_path):
    assert Q.QPF_PROMOTED_HORIZONS == (24,)
    assert Q.QPF_COLS == ["qpf_6h", "qpf_12h", "qpf_24h", "qpf_age_h"]
    idx = pd.date_range("2025-02-05 00:00", periods=12, freq="h")
    assert Q.load_or_build_qpf_features(idx, tmp_path) is None


def test_api_accepts_optional_qpf_fields():
    from src.api.app import HourlyRecord
    r_plain = HourlyRecord(time_utc="2025-02-05T00:00:00", gue_h=12.0)
    assert r_plain.qpf_24h is None
    r_qpf = HourlyRecord(time_utc="2025-02-05T00:00:00", gue_h=12.0, qpf_6h=10.0, qpf_12h=25.0, qpf_24h=55.0, qpf_age_h=2.0)
    assert r_qpf.qpf_24h == 55.0 and r_qpf.qpf_age_h == 2.0
