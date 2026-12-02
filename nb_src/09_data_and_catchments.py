# %% [markdown]
# # 09 Data and catchment choice
#
# **Goals**
# 1. Know where the data come from and which traps the files contain.
# 2. Understand why Hangaroa (21437) was chosen.
# 3. See the Cyclone Gabrielle problem: more runoff than rainfall.
# 4. Read the R cross-checks (airGR calibration, airGRdatassim filters).
#
# Data: CAMELS-NZ (Bushra et al. 2025, ESSD 17, 5745-5760), 369 catchments,
# CC BY 4.0. We read the downloaded zip files directly (`src/enkfnz/data.py`).

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from enkfnz.calibrate import calibrate_gr4j
from enkfnz.data import CamelsNZ, NoFlowDataError, default_root
from enkfnz.gr4j import GR4JParams, simulate
from enkfnz.paths import repo_root, tables_dir
from enkfnz.verify import kge

ds = CamelsNZ(default_root())
attrs = ds.attributes()
print(attrs.shape, "stations x attributes")
attrs.loc[[21437, 16502, 93206], ["name", "lat", "lon", "uparea", "elevation", "LANDCOVER", "Records"]]

# %% [markdown]
# ## 1. Traps found when inspecting the files
# Every one of these is handled in `data.py` and pinned by `tests/test_data.py`.

# %%
import enkfnz.data as data_module
doc = data_module.__doc__
print(doc[doc.index("What we found"):][:1500])

# %%
raw = ds._read_member("CAMELS_NZ_daily_Streamflow.zip", "daily_flow_station_id_57521.csv")
print("station 57521 uses day/month/year dates; parsed:", raw.index[:3].strftime("%Y-%m-%d").tolist())
try:
    ds.load_daily(75276)
except NoFlowDataError as e:
    print("station 75276:", type(e).__name__, "(flow needs permission from the data owner)")
g = ds.load_daily(22802)
print("station 22802 (Esk): flow after Gabrielle masked ->", g.Q.loc["2023-02-05":].notna().sum(), "valid days")

# %% [markdown]
# ## 2. Screening: from 369 catchments to one
# Hard filters first (data exist, natural flow, no snow, reliable rating curve,
# 100 to 1000 km2, < 10% missing, plausible runoff ratio), then a GR4J
# calibration check on a shortlist. Results were computed by
# `scripts/02_catchments.py` and cached in `results/tables/`.

# %%
screened = pd.read_csv(tables_dir() / "02_screened_catchments.csv", index_col=0)
cc = pd.read_csv(tables_dir() / "02_calibration_check.csv", index_col="sid")
print(len(screened), "catchments pass the hard filters")
cc[["name", "x1", "x2", "x3", "x4", "kge_cal", "kge_val"]].sort_values("kge_val", ascending=False).round(3)

# %% [markdown]
# Why Hangaroa and not the best-fitting Motu (16502)?
# * validation KGE 0.71 is good enough;
# * Cyclone Gabrielle falls in the validation period and this gauge's data are
#   allowed (five Hawke's Bay gauges are not);
# * eastern catchment, sensitive to ENSO (useful for later seasonal work);
# * at Motu, Gabrielle was only the 13th largest annual peak.
#
# ## 3. Hangaroa: calibration and the Gabrielle event
# **Predict:** during 12 to 17 February 2023, is the observed runoff smaller or
# larger than the catchment rainfall in the data?

# %%
df = ds.load_daily(21437)
cal = df.loc["1994-01-01":"2009-12-31"]
params, k_cal = calibrate_gr4j(cal.P.values, cal.E.values, cal.Q.values, warmup=365, maxiter=60, popsize=10)
full = df.loc["1994-01-01":"2023-12-31"].copy()
full["Qsim"] = simulate(full.P.values, full.E.values, params)
v = full.loc["2010":]
print(params, f"\nKGE calibration {k_cal:.3f}, validation {kge(v.Qsim.values, v.Q.values):.3f}")

ev = full.loc["2023-02-12":"2023-02-17"]
print(ev[["P", "Q", "Qsim"]].round(1))
print(f"totals: rain {ev.P.sum():.0f} mm, observed flow {ev.Q.sum():.0f} mm, GR4J {ev.Qsim.sum():.0f} mm")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(full.index, full.Q, "k", lw=0.4, label="observed")
ax[0].plot(full.index, full.Qsim, "C1", lw=0.4, alpha=0.8, label="GR4J")
ax[0].axvspan(pd.Timestamp("1995-01-01"), pd.Timestamp("2009-12-31"), color="C0", alpha=0.08, label="calibration")
ax[0].set_yscale("log"); ax[0].legend(fontsize=7); ax[0].set_ylabel("Q [mm/d]")
e2 = full.loc["2023-02-08":"2023-02-22"]
ax[1].bar(e2.index, e2.P, color="C0", alpha=0.6, label="rain")
ax[1].plot(e2.index, e2.Q, "k-o", ms=3, label="observed flow")
ax[1].plot(e2.index, e2.Qsim, "C1-o", ms=3, label="GR4J")
ax[1].tick_params(axis="x", labelrotation=45, labelsize=7); ax[1].legend(fontsize=7)
ax[1].set_title("Cyclone Gabrielle")
fig.tight_layout()

# %% [markdown]
# Observed runoff is almost twice the rainfall in the data. Either the gridded
# rainfall missed much of the storm, or the rating curve overestimates the
# extreme flow, or both. No model driven by this rainfall can produce the peak,
# and updating states from flow observations cannot bring back missing rain.
#
# ## 4. R cross-checks
# `r/01_airgr_crosscheck.R`: airGR's own optimiser on the same periods.

# %%
r1 = tables_dir() / "r_airgr_calibration_21437.csv"
if r1.exists():
    r = pd.read_csv(r1)
    py = cc.loc[21437]
    print(pd.DataFrame({"airGR (R)": [r.X1[0], r.X2[0], r.X3[0], r.X4[0], r.kge_cal[0], r.kge_val[0]],
                        "enkfnz (Python)": [py.x1, py.x2, py.x3, py.x4, py.kge_cal, py.kge_val]},
                       index=["X1", "X2", "X3", "X4", "KGE cal", "KGE val"]).round(3))
else:
    print("run r/01_airgr_crosscheck.R in RStudio to create", r1.name)

# %% [markdown]
# `r/02_airgrdatassim_enkf.R`: airGRdatassim's open loop, EnKF (updating S and
# R) and particle filter, July 2022 to June 2023 (see lesson 06 for why the
# EnKF barely moved away from the open loop).

# %%
r2 = tables_dir() / "r_airgrdatassim_21437.csv"
if r2.exists():
    o = pd.read_csv(r2, parse_dates=["date"])
    for m in ["open_loop", "enkf", "pf"]:
        if f"{m}_mean" in o:
            print(f"{m:10s} KGE of ensemble mean {kge(o[f'{m}_mean'].values, o.Q_obs.values):.3f}")
else:
    print("run r/02_airgrdatassim_enkf.R in RStudio to create", r2.name)

# %% [markdown]
# ## Self-check
# <details><summary>1. Three reasons for choosing Hangaroa?</summary>
# Adequate GR4J fit (validation KGE 0.71); Gabrielle in the validation period with usable data;
# eastern, ENSO-sensitive catchment.
# </details>
# <details><summary>2. What is the difference between calibration and assimilation?</summary>
# Calibration fixes the parameters once, from a long period. Assimilation corrects the states every
# day, from the newest observation.
# </details>
