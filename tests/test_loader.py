import pytest
from src.data import loader as L

RDB = """# comment
agency_cd\tsite_no\tdatetime\ttz_cd\t99_00060\t99_00060_cd\t99_00065\t99_00065_cd
5s\t15s\t20d\t6s\t14n\t10s\t14n\t10s
USGS\t1\t2020-01-01 00:00\tPST\t100\tA\t3.5\tA
USGS\t1\t2020-01-01 00:15\tPST\t110\tA\t3.6\tA
USGS\t1\t2020-01-01 00:15\tPST\t110\tA\t3.6\tA
USGS\t1\t2020-07-01 00:00\tPDT\t90\tP\t3.0\tP
"""


def test_parse_converts_to_utc_and_drops_duplicates(tmp_path):
    p = tmp_path / "x.rdb"; p.write_text(RDB)
    df = L.parse_usgs_iv_rdb(p)
    assert len(df) == 3
    assert str(df.index[0]) == "2020-01-01 08:00:00"       # PST + 8 h
    assert str(df.index[2]) == "2020-07-01 07:00:00"       # PDT + 7 h
    assert df["stage_ft"].iloc[1] == 3.6 and df["discharge_cd"].iloc[2] == "P"


def test_unknown_timezone_raises(tmp_path):
    p = tmp_path / "x.rdb"; p.write_text(RDB.replace("PDT", "XYZ"))
    with pytest.raises(ValueError):
        L.parse_usgs_iv_rdb(p)


@pytest.mark.skipif(not (L.RAW_DIR / "source_manifest.json").exists(), reason="raw data not present")
def test_manifest_hashes_match_raw_files():
    assert L.verify_manifest()["all_ok"]
