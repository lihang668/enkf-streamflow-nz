"""
Catchment screening for CAMELS-NZ (stage 2).

The choice of catchments is part of the method, so it is done in code and
can be rerun. Two steps:

1. `screen` applies hard filters, in order of importance:
   a. data exist (14 stations have no flow without permission);
   b. GR4J can represent the catchment: natural flow, no dam, weir,
      abstraction, downstream-dam effect, snow, upstream lakes, ephemeral
      or groundwater-dominated behaviour; rating curve flagged OK; the flow
      record covers all flow ranges (FlowRegime == "All");
   c. time scale fits a daily model: area 100-1000 km2 (smaller catchments
      peak within hours, larger ones mix very different rainfall);
   d. data quality: < 10% missing flow 1990-2023, and a plausible runoff
      ratio Q/P between 0.15 and 1.1 (outside that, area, forcing or flow
      is likely wrong).
   It returns the survivors with summary statistics.

2. `calibration_check` calibrates GR4J on 1995-2009 (1994 warm-up) and
   scores 2010-2023. A catchment where GR4J validates poorly is a bad test
   bed for data assimilation: the filter would spend its effort correcting
   model structure errors instead of state errors.

Attribute names come from the CAMELS-NZ CSV headers (checked 2026-11-07).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .calibrate import calibrate_gr4j
from .data import CamelsNZ, NoFlowDataError
from .gr4j import simulate
from .verify import kge, log_nse, nse

__all__ = ["series_stats", "screen", "calibration_check", "calibration_check_pdm"]


def series_stats(ds: CamelsNZ, start: str = "1990-01-01", end: str = "2023-12-31") -> pd.DataFrame:
    """Per-station record statistics computed from the daily files."""
    rows = []
    cal = pd.date_range(start, end, freq="D")
    for sid in ds.attributes().index:
        try:
            df = ds.load_daily(sid)
        except NoFlowDataError:
            rows.append({"sid": sid, "has_flow": False})
            continue
        w = df.loc[start:end]
        both = w.dropna()
        if both.empty:
            rows.append({"sid": sid, "has_flow": True, "missing_frac": 1.0})
            continue
        rows.append({
            "sid": sid,
            "has_flow": True,
            "first_flow": df.Q.first_valid_index(),
            "last_flow": df.Q.last_valid_index(),
            "missing_frac": 1.0 - w.Q.reindex(cal).notna().mean(),
            "P_annual": both.P.mean() * 365.25,
            "QP": both.Q.sum() / both.P.sum(),
            "EP": both.E.sum() / both.P.sum(),
        })
    return pd.DataFrame(rows).set_index("sid")


def screen(ds: CamelsNZ, stats: pd.DataFrame | None = None,
           area=(100.0, 1000.0), max_missing=0.10, qp=(0.15, 1.1)):
    """Apply the hard filters. Returns (survivors, log of counts per step)."""
    a = ds.attributes()
    s = series_stats(ds) if stats is None else stats
    t = a.join(s)
    steps = [
        ("has flow data", t.has_flow.fillna(False).astype(bool)),
        ("no dam / weir / abstraction / downstream dam",
         (~t.IsDam.astype(bool)) & (~t.IsWeir.astype(bool))
         & (~t.IsAbstracted.astype(bool)) & (t.DSDamAffected == 0)),
        ("Influence == Natural", t.Influence == "Natural"),
        ("not snow influenced", ~t.IsSnowInfluenced.astype(bool)),
        ("rating OK", t.IsRatingOk.astype(bool)),
        ("not ephemeral, not groundwater dominated",
         (~t.IsEphemeral.astype(bool)) & (~t.IsGWinfluenced.astype(bool))),
        ("full flow range recorded", t.FlowRegime == "All"),
        ("no upstream lakes", t.UpStreamLakes.fillna(0) == 0),
        (f"area {area[0]:.0f}-{area[1]:.0f} km2", t.uparea.between(*area)),
        (f"< {max_missing:.0%} missing 1990-2023", t.missing_frac < max_missing),
        (f"runoff ratio {qp[0]}-{qp[1]}", t.QP.between(*qp)),
    ]
    keep = pd.Series(True, index=t.index)
    log = [("all stations", int(keep.sum()))]
    for label, mask in steps:
        keep &= mask.fillna(False)
        log.append((label, int(keep.sum())))
    return t[keep].sort_values("lon"), log


def calibration_check(ds: CamelsNZ, station_ids, maxiter: int = 60, seed: int = 0) -> pd.DataFrame:
    """Calibrate on 1995-2009 (1994 warm-up), validate on 2010-2023."""
    rows = []
    for sid in station_ids:
        df = ds.load_daily(sid)
        cal = df.loc["1994-01-01":"2009-12-31"]
        p, k_cal = calibrate_gr4j(cal.P.values, cal.E.values, cal.Q.values,
                                  warmup=365, maxiter=maxiter, popsize=10, seed=seed)
        full = df.loc["1994-01-01":"2023-12-31"]
        q = pd.Series(simulate(full.P.values, full.E.values, p), index=full.index)
        v = slice("2010-01-01", "2023-12-31")
        rows.append({
            "sid": sid, "name": ds.attributes().loc[sid, "name"],
            "x1": p.x1, "x2": p.x2, "x3": p.x3, "x4": p.x4,
            "kge_cal": k_cal,
            "kge_val": kge(q[v].values, full.Q[v].values),
            "nse_val": nse(q[v].values, full.Q[v].values),
            "lognse_val": log_nse(q[v].values, full.Q[v].values),
        })
    return pd.DataFrame(rows).set_index("sid")


def calibration_check_pdm(ds: CamelsNZ, station_ids, maxiter: int = 60, seed: int = 0) -> pd.DataFrame:
    """Same as `calibration_check`, for the PDM (seven free parameters).

    Same periods, objective (KGE), optimiser settings and warm-up, so the
    scores can be compared with the GR4J table one to one. Also flags
    parameters that end on a search bound.
    """
    from .calibrate import PDM_BOUNDS, calibrate_pdm
    from .pdm import simulate as simulate_pdm

    rows = []
    for sid in station_ids:
        df = ds.load_daily(sid)
        cal = df.loc["1994-01-01":"2009-12-31"]
        p, k_cal = calibrate_pdm(cal.P.values, cal.E.values, cal.Q.values,
                                 warmup=365, maxiter=maxiter, seed=seed)
        full = df.loc["1994-01-01":"2023-12-31"]
        q = pd.Series(simulate_pdm(full.P.values, full.E.values, p), index=full.index)
        v = slice("2010-01-01", "2023-12-31")
        at_bound = [k for k, (lo, hi, _) in PDM_BOUNDS.items()
                    if np.isclose(getattr(p, k), lo, rtol=1e-3) or np.isclose(getattr(p, k), hi, rtol=1e-3)]
        rows.append({
            "sid": sid, "name": ds.attributes().loc[sid, "name"],
            **{k: getattr(p, k) for k in PDM_BOUNDS},
            "kge_cal": k_cal,
            "kge_val": kge(q[v].values, full.Q[v].values),
            "nse_val": nse(q[v].values, full.Q[v].values),
            "lognse_val": log_nse(q[v].values, full.Q[v].values),
            "at_bound": " ".join(at_bound),
        })
    return pd.DataFrame(rows).set_index("sid")
