# %% [markdown]
# # PDM calibration: the 15 shortlisted catchments, and a sensitivity check
#
# Part 1 calibrates the PDM (seven free parameters) on the same 15 catchments,
# the same periods (1994 warm-up, 1995-2009 calibration, 2010-2023
# validation) and with the same objective (KGE) and optimiser settings as the
# GR4J check in scripts/02_catchments.py.
#   -> results/tables/12_pdm_calibration_check.csv
#
# Part 2 (Hangaroa only) fixes the baseflow time constant kb at several values
# and recalibrates the other six parameters, to see whether kb is identified
# by the calibration, and whether it changes what the filter can do.
#   -> results/tables/12_pdm_kb_sensitivity.csv
#
# Part 3 (Hangaroa only) tests multiplicative inflation of the PDM ensemble on
# 2000-2009, a period inside the calibration years and outside the
# 2010-2023 verification period, against GR4J without inflation.
#   -> results/tables/12_pdm_inflation_test.csv
#
# Notebook 12 reads all three tables. About a minute per calibration; runs in
# parallel processes. Data: set CAMELS_NZ_ROOT, or put the zips in data/CAMELS_NZ.
#
# Usage:  python scripts/12_pdm_calibration.py [part1|part2|part3|all]

# %%
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import enkfnz.calibrate as cal
from enkfnz.assim import FilterConfig, hindcast, run_filter
from enkfnz.data import CALIBRATED_PARAMS
from enkfnz.gr4j import GR4JParams
from enkfnz.data import CamelsNZ, default_root, load_forcing
from enkfnz.pdm import PDMParams, simulate
from enkfnz.pdm_assim import hindcast_pdm, run_filter_pdm
from enkfnz.perturb import perturb_observation
from enkfnz.selection import calibration_check_pdm
from enkfnz.verify import crps_ensemble, kge

REPO = Path(__file__).resolve().parents[1]
TAB = REPO / "results" / "tables"
SHORTLIST = pd.read_csv(TAB / "02_calibration_check.csv", index_col="sid").index.tolist()
KB_VALUES = [1e2, 1e3, 1e4, 1e5, 1e6]
STATION = 21437


def part1_one(sid):
    return calibration_check_pdm(CamelsNZ(default_root()), [sid])


def part2_one(kb):
    """Recalibrate Hangaroa with kb fixed, then run the 2010-2023 hindcasts."""
    cal.PDM_BOUNDS["kb"] = (kb, kb * (1 + 1e-9), True)
    df = CamelsNZ(default_root()).load_daily(STATION)
    c = df.loc["1994-01-01":"2009-12-31"]
    par, k_cal = cal.calibrate_pdm(c.P.values, c.E.values, c.Q.values)
    par = par.but(kb=kb)
    full = df.loc["1994-01-01":"2023-12-31"]
    q = simulate(full.P.values, full.E.values, par)
    v = full.index >= "2010-01-01"
    _, o = simulate(full.P.values, full.E.values, par, return_all=True)
    row = {"kb": kb, "kge_cal": k_cal, "kge_val": kge(q[v], full.Q.values[v]),
           "baseflow_share": o["qb"][v].sum() / q[v].sum(),
           **{k: getattr(par, k) for k in PDMParams.FREE if k != "kb"}}

    f = load_forcing(STATION).loc["2009-01-01":"2023-12-31"]
    P, E, Q = f.P.values, f.E.values, f.Q.values
    init = np.where(f.index >= "2010-01-01")[0]
    init = init[init + 7 < P.size]
    base = FilterConfig(n_ens=100, seed=1)
    crps = {}
    for mode, cfg in {"open": base.but(method="open", update="all"),
                      "S1S3": base.but(update="S1S3"), "all": base.but(update="all")}.items():
        out = run_filter_pdm(P, E, Q, par, cfg, keep_states=True)
        F, _ = hindcast_pdm(out["X_post"], P, E, par, cfg, 7, init)
        rng = np.random.default_rng(9)
        crps[mode] = []
        for L in (1, 3, 7):
            obs = Q[init + L]
            ok = np.isfinite(obs)
            crps[mode].append(np.mean(crps_ensemble(perturb_observation(F[L - 1][ok], rng), obs[ok])))
    for mode in ("S1S3", "all"):
        for i, L in enumerate((1, 3, 7)):
            row[f"CRPSS_d{L}_{mode}"] = 1.0 - crps[mode][i] / crps["open"][i]
    return row


def part3():
    """Inflation test on 2000-2009 (1999 spin-up), 1-3 day hindcasts."""
    t = pd.read_csv(TAB / "12_pdm_calibration_check.csv", index_col="sid").loc[STATION]
    par = PDMParams(**{k: float(t[k]) for k in PDMParams.FREE})
    g = GR4JParams.from_array(CALIBRATED_PARAMS[STATION])
    f = load_forcing(STATION).loc["1999-01-01":"2009-12-31"]
    P, E, Q = f.P.values, f.E.values, f.Q.values
    init = np.where(f.index >= "2000-01-01")[0]
    init = init[init + 3 < P.size]
    base = FilterConfig(n_ens=100, seed=1)

    def crps(F):
        rng = np.random.default_rng(9)
        out = []
        for L in (1, 3):
            obs = Q[init + L]
            ok = np.isfinite(obs)
            out.append(np.mean(crps_ensemble(perturb_observation(F[L - 1][ok], rng), obs[ok])))
        return out

    def pdm(cfg):
        o = run_filter_pdm(P, E, Q, par, cfg, keep_states=True)
        return crps(hindcast_pdm(o["X_post"], P, E, par, cfg, 3, init)[0])

    def gr(cfg):
        o = run_filter(P, E, Q, g, cfg, keep_states=True)
        return crps(hindcast(o["X_post"], P, E, g, cfg, 3, init)[0])

    p_open, g_open = pdm(base.but(method="open", update="all")), gr(base.but(method="open"))
    g_sr = gr(base.but(update="SR"))
    rows = [{"model": "GR4J", "update": "SR", "inflation": 1.0,
             "CRPSS_d1": 1 - g_sr[0] / g_open[0], "CRPSS_d3": 1 - g_sr[1] / g_open[1]}]
    for infl in (1.0, 1.2, 1.5, 2.0, 3.0):
        for up in ("S1S3", "all"):
            r = pdm(base.but(update=up, inflation=infl))
            rows.append({"model": "PDM", "update": up, "inflation": infl,
                         "CRPSS_d1": 1 - r[0] / p_open[0], "CRPSS_d3": 1 - r[1] / p_open[1]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    workers = os.cpu_count() or 2
    if what in ("part1", "all"):
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = pd.concat(list(ex.map(part1_one, SHORTLIST)))
        res.to_csv(TAB / "12_pdm_calibration_check.csv")
        print(res.round(3).to_string())
    if what in ("part2", "all"):
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = pd.DataFrame(list(ex.map(part2_one, KB_VALUES)))
        res.to_csv(TAB / "12_pdm_kb_sensitivity.csv", index=False)
        print(res.round(4).to_string())
    if what in ("part3", "all"):
        res = part3()
        res.to_csv(TAB / "12_pdm_inflation_test.csv", index=False)
        print(res.round(3).to_string())
