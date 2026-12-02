# %% [markdown]
# # 05 GR4J physics
#
# **Goals**
# 1. Draw the structure of GR4J from memory and name what each parameter does.
# 2. Compute one wet day by hand and check it against the project code.
# 3. See how each parameter shapes the hydrograph.
#
# Reading: Perrin, Michel and Andreassian (2003), the model description; the
# docstring at the top of `src/enkfnz/gr4j.py`.
#
# ```
#        P (rain)                E (potential evapotranspiration)
#            \                   /
#        net rainfall Pn    or   net evaporation En
#                  |
#     +------------v-------------+
#     | production store S       |  capacity X1 [mm] (soil moisture)
#     +------------+-------------+
#                  | percolation
#                  v
#        Pr = Perc + (Pn - Ps)       effective rainfall
#           90% /       \ 10%
#      unit hydrograph   unit hydrograph
#      UH1 (X4 days)     UH2 (2 X4 days)
#           |                 |
#     +-----v-----+           |
#     | routing   |<-- F      +--> + F --> Qd (direct flow)
#     | store R   |   exchange F = X2 (R/X3)^3.5
#     +-----+-----+
#           v Qr                      Q = Qr + Qd  [mm/day]
# ```

# %%
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from enkfnz.gr4j import GR4JParams, GR4JLayout, simulate, step_ensemble, uh_ordinates
from enkfnz.paths import repo_root

PAR = GR4JParams(x1=73.0, x2=1.129, x3=34.1, x4=1.235)   # calibrated for Hangaroa (lesson 09)
print(PAR)

# %% [markdown]
# | Parameter | Meaning | Hangaroa |
# |---|---|---|
# | X1 | production (soil) store capacity [mm] | 73 (small: a quick-reacting catchment) |
# | X2 | groundwater exchange coefficient [mm/d]; > 0 imports water | 1.13 |
# | X3 | routing store capacity [mm] | 34 |
# | X4 | unit hydrograph time base [d] | 1.24 |
#
# ## 1. Unit hydrographs
# They only **delay** water: today's effective rainfall leaves over the next
# few days. Ordinates sum to 1.

# %%
fig, ax = plt.subplots(figsize=(6, 3))
for x4, c in [(0.8, "C0"), (PAR.x4, "C1"), (3.3, "C2")]:
    o1, o2 = uh_ordinates(x4)
    ax.step(np.arange(1, o1.size + 1), o1, where="mid", color=c, label=f"UH1, X4={x4:.2f}")
    ax.step(np.arange(1, o2.size + 1), o2, where="mid", color=c, ls="--", label=f"UH2, X4={x4:.2f}")
    print(f"X4 = {x4:.2f}: UH1 {np.round(o1, 3)}  sum {o1.sum():.3f}")
ax.set_xlabel("day after rainfall")
ax.set_ylabel("fraction released")
ax.legend(fontsize=7)
fig.tight_layout()

# %% [markdown]
# ## 2. One wet day by hand
# Start: S = 40 mm (of 73), R = 20 mm, empty unit hydrographs. Rain 30 mm, PET 2 mm.
#
# **Predict:** of the 28 mm of net rain, roughly how much enters the soil store?
# Does any of today's rain reach the outlet today?

# %%
S0, R0, P, E = 40.0, 20.0, 30.0, 2.0
x1, x2, x3, x4 = PAR.x1, PAR.x2, PAR.x3, PAR.x4
ord1, ord2 = uh_ordinates(x4)

pn = P - E                                           # net rainfall (wet day)
# Equations: Ps = X1 (1 - (S/X1)^2) tanh(pn/X1) / (1 + (S/X1) tanh(pn/X1));  S = S0 + Ps
#       Perc = S (1 - (1 + (S / (2.25 X1))^4)^(-1/4));  S = S - Perc;  Pr = Perc + (pn - Ps)
t = math.tanh(pn / x1)
ps = x1 * (1 - (S0 / x1) ** 2) * t / (1 + (S0 / x1) * t)
S = S0 + ps
perc = S * (1 - (1 + (S / (2.25 * x1)) ** 4) ** -0.25)
S = S - perc
pr = perc + (pn - ps)
print(f"Ps {ps:.2f}  Perc {perc:.3f}  Pr {pr:.2f}  S {S:.2f}")

# %%
# Equations: q9 = ord1[0] * 0.9 * pr;  q1 = ord2[0] * 0.1 * pr;  F = X2 (R0/X3)^3.5
#       R = max(R0 + q9 + F, 0);  Qr = R (1 - (1 + (R/X3)^4)^(-1/4));  R = R - Qr
#       Qd = max(q1 + F, 0);  Q = Qr + Qd
q9 = ord1[0] * 0.9 * pr
q1 = ord2[0] * 0.1 * pr
F = x2 * (R0 / x3) ** 3.5
R = max(R0 + q9 + F, 0.0)
qr = R * (1 - (1 + (R / x3) ** 4) ** -0.25)
R = R - qr
qd = max(q1 + F, 0.0)
Q = qr + qd
print(f"q9 {q9:.3f}  q1 {q1:.3f}  F {F:.3f}  Qr {qr:.3f}  Qd {qd:.3f}  Q {Q:.3f}  R {R:.2f}")

# %%
lay = GR4JLayout.from_x4(x4)
X = np.zeros((lay.n_state, 1))
X[lay.i_s], X[lay.i_r] = S0, R0
Xn, q = step_ensemble(X, P, E, PAR)
print(f"project code: S {Xn[lay.i_s, 0]:.2f}  R {Xn[lay.i_r, 0]:.2f}  Q {q[0]:.3f}")
assert np.isclose(S, Xn[lay.i_s, 0]) and np.isclose(R, Xn[lay.i_r, 0]) and np.isclose(Q, q[0])
print(f"all consistent. Only {ord1[0]:.0%} of the UH1 input leaves today; the rest waits in the buffer.")

# %% [markdown]
# ## 3. Three years of simulation
# Synthetic forcing (the data used to test our GR4J against airGR).

# %%
forcing = pd.read_csv(repo_root() / "tests" / "data" / "airgr_forcing.csv", parse_dates=["date"])
Qs, st = simulate(forcing.P.values, forcing.E.values, PAR, return_states=True)
fig, ax = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
ax[0].bar(forcing.date, forcing.P, width=1.0); ax[0].invert_yaxis(); ax[0].set_ylabel("P [mm/d]")
ax[1].plot(forcing.date, st["S"], "C2"); ax[1].axhline(PAR.x1, ls=":", color="C2"); ax[1].set_ylabel("S [mm]")
ax[2].plot(forcing.date, st["R"], "C1"); ax[2].axhline(PAR.x3, ls=":", color="C1"); ax[2].set_ylabel("R [mm]")
ax[3].plot(forcing.date, Qs, "k", lw=0.8); ax[3].set_ylabel("Q [mm/d]")
fig.tight_layout()
print(f"S range {st['S'].min():.0f}-{st['S'].max():.0f} mm (X1 = {PAR.x1:.0f});  "
      f"R range {st['R'].min():.0f}-{st['R'].max():.0f} mm (X3 = {PAR.x3:.0f})")

# %% [markdown]
# ## 4. Parameter sensitivity
# **Predict** for each parameter: if it increases, do flood peaks go up or down,
# earlier or later?

# %%
variants = {"x1": [40, 73, 300], "x2": [-2, 0, 1.129], "x3": [15, 34.1, 150], "x4": [0.8, 1.235, 3.0]}
sl = slice(400, 560)
base = dict(x1=PAR.x1, x2=PAR.x2, x3=PAR.x3, x4=PAR.x4)
fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
for ax, (name, vals) in zip(axes.flat, variants.items()):
    for v in vals:
        q = simulate(forcing.P.values, forcing.E.values, GR4JParams(**{**base, name: float(v)}))
        ax.plot(forcing.date[sl], q[sl], lw=0.9, label=f"{name} = {v}")
    ax.set_title(name)
    ax.legend(fontsize=7)
fig.tight_layout()

# %% [markdown]
# <details><summary>What to see</summary>
# Larger X1: the soil absorbs more, peaks drop. Negative X2: water is lost to outside the
# catchment, all flows drop. Larger X3: a slower routing store, flatter and longer peaks.
# Larger X4: longer unit hydrographs, later and lower peaks.
# </details>
#
# ## Self-check
# <details><summary>1. On a wet day, at which "forks" is rain split?</summary>
# (1) against PET (net rain); (2) into the soil store (Ps) or effective rain; (3) 90% to UH1 and
# the routing store, 10% to UH2 and direct flow; (4) both paths are adjusted by the exchange F.
# </details>
#
# <details><summary>2. Hangaroa has X1 = 73 mm and X2 > 0. What might that mean?</summary>
# A small, quick soil store; and a model that needs extra water, possibly compensating for gridded
# rainfall that is too low in hill country.
# </details>
