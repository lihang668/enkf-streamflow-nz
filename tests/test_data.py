"""Tests for the CAMELS-NZ reader. Skipped when the data are not available.

They pin down the quirks found when inspecting the files (2026-11-07), so a
future change to the reader cannot silently break them.
"""

import numpy as np
import pandas as pd
import pytest

from enkfnz.data import CamelsNZ, NoFlowDataError, cms_to_mm_per_day, default_root

ROOT = default_root()
pytestmark = pytest.mark.skipif(
    not (ROOT / "CAMELS_NZ_daily_Streamflow.zip").exists(),
    reason="CAMELS-NZ zips not found (set CAMELS_NZ_ROOT)",
)


@pytest.fixture(scope="module")
def ds():
    return CamelsNZ(ROOT)


def test_unit_conversion():
    # 1 m3/s over 86.4 km2 is exactly 1 mm/day.
    assert cms_to_mm_per_day(1.0, 86.4) == pytest.approx(1.0)


def test_attributes_merged_and_bom_removed(ds):
    a = ds.attributes()
    assert len(a) == 369
    assert a.index.name == "Station_ID"
    for col in ["name", "lat", "lon", "uparea", "IsDam", "IsRatingOk", "LANDCOVER"]:
        assert col in a.columns


def test_regular_station(ds):
    df = ds.load_daily(21437)
    assert list(df.columns) == ["P", "E", "Q_cms", "Q"]
    assert df.index.is_monotonic_increasing and df.index.freq is not None
    assert df.P.isna().sum() == 0 and df.E.isna().sum() == 0
    assert df.Q.notna().sum() > 15000


def test_day_first_dates(ds):
    """Station 57521 writes dates as d/m/Y (raw file: '2/01/1972,27.09').

    load_daily starts its calendar at the forcing start (1972-01-03), so we
    check the raw series as well as the merged frame.
    """
    raw = ds._read_member("CAMELS_NZ_daily_Streamflow.zip", "daily_flow_station_id_57521.csv")
    assert raw.index[0] == pd.Timestamp("1972-01-01")
    assert raw.loc["1972-01-02"] == pytest.approx(27.09)
    assert raw.index.is_monotonic_increasing
    df = ds.load_daily(57521)
    assert df.Q.notna().sum() > 18000


@pytest.mark.parametrize("sid", [75276, 75294, 75253])
def test_permission_stations_raise(ds, sid):
    with pytest.raises(NoFlowDataError):
        ds.load_daily(sid)


def test_gabrielle_limit_applied(ds):
    df = ds.load_daily(22802)
    assert df.Q.loc["2023-02-05":].isna().all()
    raw = ds.load_daily(22802, apply_limits=False)
    assert raw.Q.loc["2023-02-05":].notna().any()
