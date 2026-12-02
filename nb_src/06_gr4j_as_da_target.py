# %% [markdown]
# # 06 GR4J as a data assimilation target
#
# **Goals**
# 1. Know exactly what is in the state vector the filter updates.
# 2. Understand why the model returns the flow Q of every member (the
#    "predicted observation"), instead of using an observation operator H.
# 3. Measure which state gives a flow observation leverage, and when.
# 4. Understand why updating only S and R can fail in floods (the
#    airGRdatassim result of 2026-11-09).

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from enkfnz.data import CamelsNZ, default_root
from enkfnz.gr4j import GR4JParams, GR4JLayout, clip_states, init_state, simulate, step_ensemble
from enkfnz.paths import repo_root

PAR = GR4JParams(x1=73.0, x2=1.129, x3=34.1, x4=1.235)

# %% [markdown]
# ## 1. The state vector
# One column per member. Rows: S, R, then the UH1 buffer (ceil(X4) values),
# then the UH2 buffer (ceil(2 X4) values). The buffers hold water that has
# already been produced but has not yet left: it is part of the state.
#
# **Predict:** how many rows for X4 = 1.235?

# %%
lay = GR4JLayout.from_x4(PAR.x4)
print(f"n_state = {lay.n_state}:  S row {lay.i_s}, R row {lay.i_r}, "
      f"UH1 rows {lay.sl_uh1.start}-{lay.sl_uh1.stop - 1}, UH2 rows {lay.sl_uh2.start}-{lay.sl_uh2.stop - 1}")
X = init_state(PAR, n_ens=5)
print(X.round(1))

# %% [markdown]
# ## 2. One day for all members at once
# `step_ensemble(X, P, E, params)` advances every member by one day and
# returns the new states **and each member's flow** Q. That Q is the
# predicted observation Y fed to `enkf_stochastic` / `ensrf_serial`. Flow is not
# a stored state (it is produced during the day), so instead of an operator H
# we augment the state with h(x). The gain only needs cov(X, Y) and var(Y).
#
# Different rain per member makes the members differ:

# %%
rain = np.array([0.0, 10.0, 20.0, 40.0, 80.0])
X1, Q1 = step_ensemble(X, rain, 2.0, PAR)
print("rain per member :", rain)
print("Q per member    :", Q1.round(2))
print("S per member    :", X1[lay.i_s].round(1))
print("UH1 buffer row 1:", X1[lay.sl_uh1][1].round(2), " <- water leaving tomorrow")

# %% [markdown]
# The vectorised step is the same algorithm as the whole-series `simulate`
# (a test checks agreement to 1e-12), and `simulate` matches the R package
# airGR to about 1e-13 (see `tests/test_gr4j.py`).
#
# ## 3. Keeping states physical after an update
# A Kalman update is linear and ignores physics, so it can push S below 0 or
# above X1. `clip_states` clips **and counts**. A high count means the Gaussian
# assumption is poor (for example a nearly empty store), and must be reported.

# %%
Xbad = X1.copy()
Xbad[lay.i_s] = [-5.0, 10.0, 80.0, 30.0, 50.0]     # one below 0, one above X1 = 73
Xc, counts = clip_states(Xbad, PAR)
print("before:", Xbad[lay.i_s], "\nafter :", Xc[lay.i_s], "\ncounts:", counts)

# %% [markdown]
# ## 4. Which state has leverage on flow?
# Take one day, add 10% to S (or to R) in a copy of the state, run both copies
# forward with the same rain, and look at the difference in Q. That difference
# is what the covariance cov(state, Q) captures; no leverage, no correction.
#
# We start 3 days before a big storm, once with the real rain and once with
# all rain removed.
#
# **Predict:** which one changes tomorrow's flow? Does a wetter soil store
# matter if no rain falls?

# %%
forcing = pd.read_csv(repo_root() / "tests" / "data" / "airgr_forcing.csv", parse_dates=["date"])
P, E = forcing.P.values, forcing.E.values

def leverage(day, P, horizon=15):
    X = init_state(PAR, 1)
    for t in range(day):
        X, _ = step_ensemble(X, P[t], E[t], PAR)
    out = {}
    for name, row in (("S", 0), ("R", 1)):
        Xa, Xb = X.copy(), X.copy()
        Xb[row] *= 1.10
        dq = []
        for t in range(day, day + horizon):
            Xa, qa = step_ensemble(Xa, P[t], E[t], PAR)
            Xb, qb = step_ensemble(Xb, P[t], E[t], PAR)
            dq.append((qb - qa)[0])
        out[name] = np.array(dq)
    return out, X[0, 0], X[1, 0]

w = int(np.argmax(P[300:700])) + 300           # the wettest day in a window
d = w - 3                                       # start 3 days before that storm
lev, S_d, R_d = leverage(d, P)
P_dry = P.copy(); P_dry[d:] = 0.0              # same start, but no rain from day d on
lev_dry, _, _ = leverage(d, P_dry)
print(f"start: S = {S_d:.0f} mm of {PAR.x1:.0f}, R = {R_d:.0f} mm; rain on the next days: {P[d:d + 5].round(0)}")
for lab, L in (("rain continues", lev), ("no more rain  ", lev_dry)):
    print(f"{lab}: +10% S -> dQ day1 {L['S'][0]:.3f}, max {L['S'].max():.3f}, 15-day total {L['S'].sum():.2f} | "
          f"+10% R -> dQ day1 {L['R'][0]:.3f}, 15-day total {L['R'].sum():.2f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
for a, L, title in ((ax[0], lev, "rain continues"), (ax[1], lev_dry, "no more rain")):
    a.plot(range(1, 16), L["S"], "C2-o", ms=3, label="+10% S")
    a.plot(range(1, 16), L["R"], "C1-o", ms=3, label="+10% R")
    a.set_title(title); a.set_xlabel("days ahead"); a.legend()
ax[0].set_ylabel("change in Q [mm/d]")
fig.tight_layout()

# %% [markdown]
# R acts on the very next day, whatever the weather. S (here a nearly empty
# soil store) has no effect at all until rain arrives; then a wetter soil
# turns more of the storm into runoff. Without rain, S has essentially no
# leverage: percolation scales roughly with S^5 / X1^4 and is negligible for
# a dry store. So a flow observation can only tell the filter about soil
# moisture when rain is being partitioned. The gain on S depends on the
# weather and on the state of the catchment.
#
# ## 5. Real data: where is the flood water in GR4J?
# Hangaroa, 1994 to 2023, with the calibrated parameters.
#
# **Predict:** does the routing store R ever go far above X3 = 34 mm in floods?

# %%
df = CamelsNZ(default_root()).load_daily(21437).loc["1994":"2023"]
Qh, sth = simulate(df.P.values, df.E.values, PAR, return_states=True)
Rh = pd.Series(sth["R"], df.index)
print(f"R: median {Rh.median():.1f}, 99th percentile {Rh.quantile(0.99):.1f}, max {Rh.max():.1f} mm (X3 = {PAR.x3})")
print(f"outflow of the routing store if R = X3: {PAR.x3 * (1 - 2 ** -0.25):.1f} mm/d")
ev = pd.DataFrame({"P": df.P, "Q_obs": df.Q, "Q_sim": Qh, "S": sth["S"], "R": sth["R"]},
                  index=df.index).loc["2023-02-12":"2023-02-16"]
print(ev.round(1))

# %% [markdown]
# The routing store's outflow grows like (R/X3)^4, so R limits itself near
# X3; in Gabrielle both stores were nearly full. The flood water sits in the
# **unit hydrograph buffers** (already produced, still travelling) and in the
# rainfall the forcing missed. That is why airGRdatassim's EnKF, updating only
# S and R, matched the open loop, while its particle filter (which copies whole
# states, buffers included) did better. Stage 3 therefore compares updating
# the buffers or not, as a core experiment.
#
# ## Self-check
# <details><summary>1. Which quantities are states and which are parameters?</summary>
# States: S, R and the two UH buffers (they change every day). Parameters: X1 to X4 (fixed after
# calibration).
# </details>
# <details><summary>2. Why return Q from the model step instead of building H?</summary>
# Q is not a stored state; it is produced within the day from R and the UH outflows. Returning it per
# member gives Y, and the gain needs only cov(X, Y) and var(Y): state augmentation.
# </details>
# <details><summary>3. An update pushed S below zero. Why, and what then?</summary>
# The update is linear and the distribution near an empty store is far from Gaussian. Clip, count,
# and if it happens often, consider a transformed variable (for example a logit of S/X1).
# </details>
#
# **In one sentence:** *Streamflow is not a stored state in GR4J, so I augment the state with the
# model-predicted flow and compute the gain from ensemble cross-covariances; updated stores are clipped
# to physical bounds and the clipping rate is reported.*
