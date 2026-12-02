# %% [markdown]
# # Stage 1: getting to know GR4J
#
# Before assimilating anything, understand the model: what each store does,
# how fast it reacts, and which parameter controls what. This uses the
# synthetic forcing from the test data (3 years of daily P and E), so it runs
# without CAMELS-NZ.
#
# Questions to answer (self-check list in the plan):
# * Which quantities are states and which are parameters?
# * Which state controls tomorrow's flow most strongly? Which one barely
#   matters for the next few days? (This decides what the EnKF can correct.)
# * Are the unit-hydrograph buffers worth updating?

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from enkfnz.gr4j import GR4JParams, init_state, simulate, step_ensemble, uh_ordinates

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

forcing = pd.read_csv(ROOT / "tests" / "data" / "airgr_forcing.csv", parse_dates=["date"])
P, E = forcing.P.values, forcing.E.values
p = GR4JParams(x1=350.0, x2=0.0, x3=90.0, x4=1.7)

# %% [markdown]
# ## 1. One run: forcing, stores, flow

# %%
Q, st = simulate(P, E, p, return_states=True)
fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
axes[0].bar(forcing.date, P, width=1.0, color="C0")
axes[0].set_ylabel("P [mm/d]")
axes[0].invert_yaxis()
axes[1].plot(forcing.date, st["S"], "C2")
axes[1].axhline(p.x1, color="C2", ls=":", lw=0.8)
axes[1].set_ylabel("S [mm]\n(cap X1)")
axes[2].plot(forcing.date, st["R"], "C1")
axes[2].set_ylabel("R [mm]")
axes[3].plot(forcing.date, Q, "k", lw=0.8)
axes[3].set_ylabel("Q [mm/d]")
fig.suptitle("GR4J: slow soil store S, fast routing store R, flashy Q")
fig.tight_layout()
fig.savefig(FIG / "01_gr4j_run.png", dpi=150)

# %% [markdown]
# ## 2. Unit hydrographs
# UH1 takes 90% of effective rainfall and releases it within X4 days; UH2
# takes 10% and spreads it over 2 X4 days. They only delay water, never
# create or destroy it (ordinates sum to 1).

# %%
fig, ax = plt.subplots(figsize=(6, 3))
for x4, c in [(0.8, "C0"), (1.7, "C1"), (3.3, "C2")]:
    o1, o2 = uh_ordinates(x4)
    ax.step(np.arange(1, o1.size + 1), o1, where="mid", color=c, label=f"UH1, X4={x4}")
    ax.step(np.arange(1, o2.size + 1), o2, where="mid", color=c, ls="--", label=f"UH2, X4={x4}")
ax.set_xlabel("day after rainfall")
ax.set_ylabel("fraction released")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "01_gr4j_uh.png", dpi=150)

# %% [markdown]
# ## 3. Parameter sensitivity: change one parameter at a time

# %%
base = dict(x1=350.0, x2=0.0, x3=90.0, x4=1.7)
variants = {"x1": [150, 350, 900], "x2": [-3, 0, 2], "x3": [30, 90, 250], "x4": [0.8, 1.7, 4.0]}
sl = slice(400, 560)  # a window with a few events
fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
for ax, (name, vals) in zip(axes.flat, variants.items()):
    for v in vals:
        q = simulate(P, E, GR4JParams(**{**base, name: float(v)}))
        ax.plot(forcing.date[sl], q[sl], lw=0.9, label=f"{name}={v}")
    ax.set_title(name)
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "01_gr4j_sensitivity.png", dpi=150)

# %% [markdown]
# ## 4. State sensitivity: what would an EnKF update change?
#
# Take one day, perturb S or R by +10% in a copy of the state, and run both
# copies forward with the same forcing. The difference in Q over the next
# days shows how much "leverage" each state has on flow. This is exactly the
# cross-covariance cov(state, Q) that the Kalman gain uses: if a state does
# not change Q, the EnKF cannot learn about it from a flow observation.

# %%
def state_leverage(day: int, horizon: int = 15):
    X = init_state(p, 1)
    for t in range(day):
        X, _ = step_ensemble(X, P[t], E[t], p)
    out = {}
    for name, row in [("S", 0), ("R", 1)]:
        Xp = X.copy()
        Xp[row] *= 1.10
        Xa, Xb = X.copy(), Xp
        dq = []
        for t in range(day, day + horizon):
            Xa, qa = step_ensemble(Xa, P[t], E[t], p)
            Xb, qb = step_ensemble(Xb, P[t], E[t], p)
            dq.append((qb - qa)[0])
        out[name] = np.array(dq)
    return out

# A wet day vs the end of the driest 20-day window: compare the leverage.
wet_day = int(np.argmax(P[300:700])) + 300
dry_day = int(np.argmin(pd.Series(P).rolling(20).sum().values[300:700])) + 300
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
for ax, d, title in [(axes[0], wet_day, "after a storm"), (axes[1], dry_day, "in a dry spell")]:
    lev = state_leverage(d)
    for name, c in [("S", "C2"), ("R", "C1")]:
        ax.plot(np.arange(1, 16), lev[name], color=c, marker="o", ms=3, label=f"+10% {name}")
    ax.set_title(f"Change in Q {title}")
    ax.set_xlabel("days ahead")
    ax.legend()
axes[0].set_ylabel("dQ [mm/d]")
fig.tight_layout()
fig.savefig(FIG / "01_gr4j_state_leverage.png", dpi=150)

# %% [markdown]
# How to read the figure:
# * R (routing store) changes Q on day 1 and its effect decays over about a
#   week: short memory, large immediate leverage.
# * S (soil store) has almost no effect on day 1. Its effect appears after
#   1 to 3 days, once rain is partitioned and percolation passes through the
#   unit hydrographs, and it persists longer: by day 10 to 15 the S line is
#   above the R line. S is the long-memory state.
# * So a flow observation corrects R strongly and S weakly, but the S
#   correction is what keeps paying off at longer lead times.
#
# Caveat: the "dry spell" here is the driest 20-day window of a synthetic
# series that still rains on ~45% of days, so it is not really dry.
# Exercise: set P[d:d+15] = 0 after the chosen day and rerun. Predict first.
# What we found: the S leverage drops a lot (day 3: about 0.31 -> 0.04 mm/d)
# but not to zero, because the store is still ~60% full and keeps
# percolating. Percolation scales roughly with S^5 / X1^4, so the leverage
# approaches zero only when S is low. That is pitfall 3 in the plan: in long
# dry periods with a depleted soil store, the EnKF gain on S is small, a
# property of the physics, not a bug.

# %%
if __name__ == "__main__":
    plt.show()
