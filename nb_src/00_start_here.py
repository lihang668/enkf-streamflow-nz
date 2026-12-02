# %% [markdown]
# # 00 Start here: the big picture and an environment check
#
# **What this project does, in one sentence.** A daily rainfall-runoff model
# (GR4J) runs as an ensemble of 50 to 100 members, each driven by a slightly
# different version of the rainfall; every day, an ensemble Kalman filter
# compares the members with the observed river flow and nudges the model's
# internal stores towards it; then the ensemble forecasts the next 1 to 7 days,
# and we score those probabilistic forecasts against what really happened.
#
# **The catchment.** Hangaroa at Doneraille Park (CAMELS-NZ station 21437),
# 596 km2 of hill country in the eastern North Island, a tributary of the
# Wairoa River. Its record (1974 to 2024) includes Cyclone Gabrielle
# (February 2023).
#
# **How the notebooks are organised.** Notebooks 00 to 09 build the method
# step by step (Kalman filter, ensembles, EnKF and EnSRF, GR4J, verification,
# data); 10 and 11 are the experiments (twin experiment, real-data hindcasts).
# * Run the cells in order with Shift+Enter.
# * Cells marked **Predict** pose a question before the result is shown.
# * Cells marked **Try it** suggest a number to change and rerun.
# * Each notebook ends with self-check questions; answers are folded.
#
# | Notebook | Topic | Core idea |
# |---|---|---|
# | 00 | start here | big picture, environment check |
# | 01 | Kalman filter, one variable | combine two uncertain estimates |
# | 02 | from covariance to ensembles | unobserved variables are corrected through covariance; sample covariance and its errors |
# | 03 | stochastic EnKF and EnSRF | perturbed observations vs square root; one update by hand |
# | 04 | Lorenz-63 lab | collapse, inflation, divergence in a chaotic system |
# | 05 | GR4J physics | stores, unit hydrographs, one day by hand |
# | 06 | GR4J as a DA target | state vector, predicted observation, which state has leverage |
# | 07 | where spread comes from | perturbed rainfall, open-loop ensemble on Hangaroa |
# | 08 | scoring probabilistic forecasts | CRPS, rank histogram, calibration vs sharpness |
# | 09 | data and catchment choice | CAMELS-NZ quirks, screening, Gabrielle, R cross-check |
# | 10 | twin experiment | which states to update; the UH buffers |
# | 11 | real-data hindcasts | 1-7 day hindcasts 2010-2023, CRPSS, Brier skill, Gabrielle, IES parameters |

# %% [markdown]
# ## 1. Environment check
#
# The notebooks expect the `enkfnz` package to be installed in the active
# environment (see the README, section "Installation"). If the next cell fails
# with `ModuleNotFoundError`, that step is missing.

# %%
import sys
import numpy as np
import scipy
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

import enkfnz
from enkfnz.paths import repo_root

print("Python      ", sys.version.split()[0])
print("numpy       ", np.__version__)
print("scipy       ", scipy.__version__)
print("pandas      ", pd.__version__)
print("matplotlib  ", matplotlib.__version__)
print("enkfnz      ", enkfnz.__version__)
print("repo root found:", repo_root().name)

# %% [markdown]
# ## 2. Data check
#
# Lessons 06, 07, 09, 10 and 11 read CAMELS-NZ straight from the downloaded
# zip files. The folder is taken from the environment variable
# `CAMELS_NZ_ROOT`, or defaults to `data/CAMELS_NZ` inside the repository
# (see the README, section "Data").

# %%
from enkfnz.data import default_root

root = default_root()
print("CAMELS-NZ folder set:", "CAMELS_NZ_ROOT" if "CAMELS_NZ_ROOT" in __import__("os").environ else "default (data/CAMELS_NZ)")
for z in ["CAMELS_NZ_Catchment_Atrributes.zip", "CAMELS_NZ_daily_Streamflow.zip",
          "CAMELS_NZ_daily_Precipitation.zip", "CAMELS_NZ_daily_PET.zip"]:
    print(f"  {'ok     ' if (root / z).exists() else 'MISSING'} {z}")

# %% [markdown]
# ## 3. Where things live in the repository
#
# | Path | What it is | When you need it |
# |---|---|---|
# | `src/enkfnz/da.py` | the filters: stochastic EnKF, serial EnSRF, inflation | lessons 02 to 04 (core) |
# | `src/enkfnz/gr4j.py` | the GR4J model: whole-series `simulate`, one-day `step_ensemble` | lessons 05, 06 (core) |
# | `src/enkfnz/perturb.py` | rainfall perturbations, observation errors | lesson 07 (core) |
# | `src/enkfnz/verify.py` | NSE, KGE, CRPS, rank histogram, reliability | lesson 08 (core) |
# | `src/enkfnz/calibrate.py` | GR4J calibration (KGE, differential evolution) | lesson 09 |
# | `src/enkfnz/data.py`, `selection.py` | CAMELS-NZ reader, catchment screening | lesson 09 |
# | `src/enkfnz/lorenz63.py` | toy chaotic model | lesson 04 |
# | `tests/` | automatic checks (`pytest`) | after changing code |
# | `r/` | R cross-checks with airGR and airGRdatassim | optional |
# | `nb_src/`, `tools/` | sources of these notebooks, build and check scripts | to edit a notebook |
#
# Let us look at one function to see how the code is documented. Every module
# starts with a long docstring that explains the method; every function says
# what goes in, what comes out, and how it works.

# %%
from enkfnz import gr4j
print(gr4j.__doc__[:1800])

# %% [markdown]
# ## 4. A first taste: run GR4J for three years
#
# Synthetic rainfall and evaporation (the test data used to check our GR4J
# against the R package airGR), and the parameters calibrated for Hangaroa.

# %%
from enkfnz.gr4j import GR4JParams, simulate

forcing = pd.read_csv(repo_root() / "tests" / "data" / "airgr_forcing.csv", parse_dates=["date"])
p = GR4JParams(x1=73.0, x2=1.129, x3=34.1, x4=1.235)
Q, states = simulate(forcing.P.values, forcing.E.values, p, return_states=True)

fig, ax = plt.subplots(2, 1, figsize=(10, 4.5), sharex=True)
ax[0].bar(forcing.date, forcing.P, width=1.0, color="C0")
ax[0].invert_yaxis()
ax[0].set_ylabel("rain [mm/d]")
ax[1].plot(forcing.date, Q, "k", lw=0.8)
ax[1].set_ylabel("flow [mm/d]")
fig.tight_layout()
print(f"mean rain {forcing.P.mean():.2f} mm/d, mean flow {Q.mean():.2f} mm/d, "
      f"runoff ratio {Q.sum() / forcing.P.sum():.2f}")

# %% [markdown]
# If you see a plot and three printed lines without errors, the environment is
# ready. Continue with `01_kalman_filter_1d.ipynb`.
