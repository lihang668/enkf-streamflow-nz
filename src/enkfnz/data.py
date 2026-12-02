"""
CAMELS-NZ data access (stage 2).

Dataset: CAMELS-NZ, 369 catchments, 1972-2024, CC BY 4.0.
    Paper: Bushra et al. (2025), ESSD 17, 5745-5760,
           https://doi.org/10.5194/essd-17-5745-2025
    Data:  University of Canterbury Data Repository,
           https://doi.org/10.26021/canterburynz.28827644

Design: read straight from the downloaded zip files
---------------------------------------------------
No unzipping is needed. Python's `zipfile` opens one member (one station's
CSV) at a time, which is fast and keeps the data folder exactly as
downloaded. Point `CamelsNZ(root)` at the folder that contains:

    CAMELS_NZ_Catchment_Atrributes.zip   (sic, the file name has "Atrributes")
    CAMELS_NZ_daily_Streamflow.zip
    CAMELS_NZ_daily_Precipitation.zip
    CAMELS_NZ_daily_PET.zip

What we found when inspecting the files (2026-11-07)
---------------------------------------------------
* Attribute CSVs start with a UTF-8 byte-order mark, so read them with
  encoding="utf-8-sig", otherwise the ID column is called "\\ufeffStation_ID".
* Streamflow is in m3/s; precipitation and PET are catchment averages in
  mm/day. Daily values; times are NZ standard time.
* Member names: daily_flow_station_id_<ID>.csv, daily_precipitation_station_id_<ID>.csv,
  and CAMELS_NZ_daily_PET/daily_PET_station_id_<ID>.csv (the PET zip has an
  extra folder level plus "__MACOSX/" junk entries, which we skip).
* Most files use ISO dates (1972-01-01). Station 57521 uses day/month/year
  (1/01/1972). We try ISO and fall back to d/m/Y.
* 14 flow files have no data (they need permission from the data owner):
  some are empty, two (75276, 75294) contain only commas. Both cases raise
  `NoFlowDataError`.
* The streamflow readme says not to use flow after Cyclone Gabrielle
  (2023-02-05) at 21401, 22802, 22809, 23218, 23235, and not after
  2016-07-01 at 91103. `load_daily` masks those periods automatically.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "CamelsNZ",
    "NoFlowDataError",
    "default_root",
    "FLOW_LIMITS",
    "cms_to_mm_per_day",
    "split_periods",
    "PERIODS",
    "CALIBRATED_PARAMS",
    "load_forcing",
]

ZIP_ATTR = "CAMELS_NZ_Catchment_Atrributes.zip"
ZIP_FLOW = "CAMELS_NZ_daily_Streamflow.zip"
ZIP_PRCP = "CAMELS_NZ_daily_Precipitation.zip"
ZIP_PET = "CAMELS_NZ_daily_PET.zip"

# From 1.Readme.txt inside the streamflow zip: last date with usable flow.
FLOW_LIMITS = {
    21401: "2023-02-04",  # Wairoa at Marumaru, not after Gabrielle
    22802: "2023-02-04",  # Esk at Waipunga Br
    22809: "2023-02-04",  # Esk at Berry Rd
    23218: "2023-02-04",  # Makaroro at Burnt Br
    23235: "2023-02-04",  # Waipawa at Rds
    91103: "2016-06-30",  # Taipo at SHB, only use up to 1 July 2016
}


# Study periods, shared by calibration, PEST++ IES (calibration only) and the
# EnKF hindcasts (validation). The IES parameter files in results/ies_gr4j/
# were produced with these periods, so changing them invalidates those files.
PERIODS = {
    "warmup": ("1994-01-01", "1994-12-31"),  # spin-up, never scored
    "calib": ("1995-01-01", "2009-12-31"),   # calibration / IES data
    "valid": ("2010-01-01", "2023-12-31"),   # validation / hindcasts, never used to fit
}

# Deterministic KGE calibration (differential evolution on warm-up + calib,
# continuous run from 1994 with default initial states), from
# results/tables/02_calibration_check.csv. KGE 0.868 (calib), 0.711 (valid).
CALIBRATED_PARAMS = {
    21437: (72.9948402310696, 1.1287196771717385, 34.08733231628578, 1.2347884425368867),
}


def default_root() -> Path:
    """Where the CAMELS-NZ zips live.

    The environment variable CAMELS_NZ_ROOT, if set; otherwise the folder
    data/CAMELS_NZ inside the repository (ignored by git).
    """
    import os
    env = os.environ.get("CAMELS_NZ_ROOT")
    if env:
        return Path(env)
    from .paths import repo_root
    try:
        return repo_root() / "data" / "CAMELS_NZ"
    except FileNotFoundError:
        return Path("data") / "CAMELS_NZ"


class NoFlowDataError(ValueError):
    """Raised for stations whose flow file is empty (permission required)."""


def cms_to_mm_per_day(q_cms, area_km2: float):
    """Convert discharge from m3/s to a depth over the catchment in mm/day.

    GR4J works in mm/day, the same unit as rainfall, so that the water
    balance P - E - Q is directly comparable.

        Q [mm/day] = Q [m3/s] * 86400 [s/day] / (area [km2] * 1e6 [m2/km2]) * 1000 [mm/m]
                   = Q [m3/s] * 86.4 / area [km2]
    """
    return np.asarray(q_cms, dtype=float) * 86.4 / area_km2


def split_periods(df: pd.DataFrame, warmup: tuple[str, str], calib: tuple[str, str],
                  valid: tuple[str, str]) -> dict[str, pd.DataFrame]:
    """Slice a date-indexed DataFrame into warm-up, calibration, validation.

    Keep calibration and validation strictly separate (pitfall 5). The
    warm-up precedes the calibration period and is never scored.
    """
    return {
        "warmup": df.loc[warmup[0]:warmup[1]],
        "calib": df.loc[calib[0]:calib[1]],
        "valid": df.loc[valid[0]:valid[1]],
    }


def _parse_dates(s: pd.Series) -> pd.DatetimeIndex:
    """ISO dates, with a fallback to day/month/year (station 57521)."""
    t = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    if t.isna().all():
        t = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    return pd.DatetimeIndex(t)


class CamelsNZ:
    """Reader for the daily CAMELS-NZ zip files.

    Example
    -------
        ds = CamelsNZ("data/CAMELS_NZ")
        attrs = ds.attributes()              # one row per station
        df = ds.load_daily(23207)            # columns P, E, Q_cms, Q (mm/day)
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        for z in (ZIP_ATTR, ZIP_FLOW, ZIP_PRCP, ZIP_PET):
            if not (self.root / z).exists():
                raise FileNotFoundError(f"{z} not found in {self.root}")
        self._attrs: pd.DataFrame | None = None
        # Map station ID -> member name in the PET zip (extra folder level).
        with zipfile.ZipFile(self.root / ZIP_PET) as z:
            self._pet_members = {
                int(n.rsplit("id_", 1)[-1].split(".")[0]): n
                for n in z.namelist()
                if n.endswith(".csv") and not n.startswith("__MACOSX")
            }

    # ------------------------------------------------------------------
    # Attributes
    # ------------------------------------------------------------------
    def attributes(self) -> pd.DataFrame:
        """All five attribute tables merged on Station_ID (cached).

        Columns renamed for convenience: name, lat, lon. Area is `uparea`
        [km2]. Boolean flags (IsDam, IsRatingOk, ...) are real booleans.
        """
        if self._attrs is None:
            with zipfile.ZipFile(self.root / ZIP_ATTR) as z:
                tables = [
                    pd.read_csv(z.open(n), encoding="utf-8-sig").set_index("Station_ID")
                    for n in sorted(z.namelist())
                ]
            out = tables[0]
            for t in tables[1:]:
                dup = [c for c in t.columns if c in out.columns
                       or c in ("StationName", "latitude", "longitude")]
                out = out.join(t.drop(columns=dup))
            out = out.rename(columns={"Station Name": "name",
                                      "Latitude (WGS 84)": "lat",
                                      "Longitude(WGS 84)": "lon"})
            self._attrs = out
        return self._attrs

    # ------------------------------------------------------------------
    # Time series
    # ------------------------------------------------------------------
    def _read_member(self, zip_name: str, member: str) -> pd.Series:
        with zipfile.ZipFile(self.root / zip_name) as z:
            raw = z.read(member)
        if not raw.strip():
            raise NoFlowDataError(member)
        df = pd.read_csv(io.BytesIO(raw))
        idx = _parse_dates(df.iloc[:, 0].astype(str))
        val = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy()
        s = pd.Series(val, index=idx)
        s = s[s.index.notna()]
        return s[~s.index.duplicated()].sort_index()

    def load_daily(self, station_id: int, apply_limits: bool = True) -> pd.DataFrame:
        """Daily P, E [mm/day], Q_cms [m3/s] and Q [mm/day] for one station.

        The index is a complete daily calendar over the forcing period
        (missing flow days are NaN; forcing has no gaps in CAMELS-NZ).
        If `apply_limits`, flow after the readme's cut-off dates is set to NaN.
        """
        sid = int(station_id)
        q = self._read_member(ZIP_FLOW, f"daily_flow_station_id_{sid}.csv")
        if q.notna().sum() == 0:
            raise NoFlowDataError(f"station {sid} has no flow data")
        p = self._read_member(ZIP_PRCP, f"daily_precipitation_station_id_{sid}.csv")
        e = self._read_member(ZIP_PET, self._pet_members[sid])

        cal = pd.date_range(p.index.min(), p.index.max(), freq="D")
        df = pd.DataFrame({"P": p.reindex(cal), "E": e.reindex(cal),
                           "Q_cms": q.reindex(cal)})
        df.index.name = "date"
        if apply_limits and sid in FLOW_LIMITS:
            df.loc[pd.Timestamp(FLOW_LIMITS[sid]) + pd.Timedelta(days=1):, "Q_cms"] = np.nan
        area = float(self.attributes().loc[sid, "uparea"])
        df["Q"] = cms_to_mm_per_day(df["Q_cms"], area)
        return df


def load_forcing(station: int = 21437, root: str | Path | None = None,
                 start: str = PERIODS["warmup"][0],
                 end: str = PERIODS["valid"][1]) -> pd.DataFrame:
    """Daily forcing and observed flow for one station, ready for GR4J.

    Returns a DataFrame indexed by date (complete daily calendar) with
    columns P, E, Q, all in mm/day. Q is NaN on missing days; P and E have
    no gaps in CAMELS-NZ. Default span: 1994-01-01 to 2023-12-31 (warm-up
    through validation). Slice with PERIODS, e.g.

        df = load_forcing(21437)
        cal = df.loc[PERIODS["calib"][0]:PERIODS["calib"][1]]

    Run the model from the start of the warm-up and score only the period
    you need, so that every user starts from the same spun-up state.
    """
    ds = CamelsNZ(default_root() if root is None else root)
    df = ds.load_daily(station).loc[start:end, ["P", "E", "Q"]].copy()
    return df
