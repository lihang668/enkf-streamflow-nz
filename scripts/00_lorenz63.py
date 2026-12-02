# %% [markdown]
# # Stage 0: EnKF and EnSRF on Lorenz-63
#
# Goal: see, in a system where the truth is known, what an ensemble filter
# does and how it fails.
#
# Setup (a standard twin experiment)
# * Truth: one long Lorenz-63 run.
# * Observations: only x, every 0.25 time units, noise std 2.
# * Three ways to estimate the state:
#     1. open loop: an ensemble that never sees observations;
#     2. stochastic EnKF (perturbed observations);
#     3. serial EnSRF (deterministic square root).
#
# Questions to answer by running the cells (the self-check list in the plan):
# * Why does the open loop lose the truth even with a perfect model?
# * How do y and z get corrected when only x is observed?
# * What happens to spread vs RMSE with N = 5? How does inflation help?
#
# This file uses `# %%` cells: open it in VS Code or Spyder and run cell by
# cell, or run the whole thing with `python scripts/00_lorenz63.py`.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from enkfnz import lorenz63 as l63
from enkfnz.da import (enkf_stochastic, ensemble_stats, ensrf_serial,
                       inflate_multiplicative, rmse, spread)

FIG = Path(__file__).resolve().parents[1] / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Truth and observations

# %%
twin = l63.make_truth_and_obs(n_cycles=400, steps_per_cycle=25, obs_std=2.0,
                              obs_index=(0,), seed=42)
truth, obs = twin["truth"], twin["obs"]
print("truth shape", truth.shape, " obs shape", obs.shape)

# %% [markdown]
# ## 2. One function that runs any filter
#
# The cycle is always the same:
#
#     forecast:  push every member forward with the model
#     inflate:   stretch the forecast anomalies (optional)
#     analysis:  combine forecast ensemble with the observation
#
# For Lorenz-63 the observation operator just picks x, so the predicted
# observations are Y = X[[0], :].

# %%
def run_filter(method: str, n_ens: int, infl: float = 1.0, seed: int = 0):
    """Run one experiment and return the ensemble mean, RMSE and spread per cycle."""
    rng = np.random.default_rng(seed)
    idx = twin["H_index"]
    r_var = twin["obs_std"] ** 2

    # Initial ensemble: truth at cycle 0 plus large noise (we do not know the
    # initial state well). A deliberately poor start shows the filter converge.
    X = truth[0][:, None] + 3.0 * rng.standard_normal((3, n_ens))

    n_cyc = truth.shape[0]
    xmean = np.empty((n_cyc, 3))
    err = np.empty(n_cyc)
    spr = np.empty(n_cyc)
    for k in range(n_cyc):
        if k > 0:
            X = l63.forecast(X, twin["steps_per_cycle"], twin["dt"])
        if method != "open_loop":
            X = inflate_multiplicative(X, infl)
            Y = X[idx, :]
            if method == "enkf":
                X = enkf_stochastic(X, Y, obs[k], r_var, rng)
            elif method == "ensrf":
                X, _ = ensrf_serial(X, Y, obs[k], r_var)
        xm, _ = ensemble_stats(X)
        xmean[k] = xm
        err[k] = rmse(xm, truth[k])
        spr[k] = spread(X)
    return xmean, err, spr


# %% [markdown]
# ## 3. Compare open loop, EnKF, EnSRF (N = 20)

# %%
res = {m: run_filter(m, n_ens=20, infl=1.02) for m in ["open_loop", "enkf", "ensrf"]}
burn = 50  # skip the initial convergence when averaging
for m, (_, e, s) in res.items():
    print(f"{m:10s}  mean RMSE {e[burn:].mean():6.2f}   mean spread {s[burn:].mean():6.2f}")

# %%
t = np.arange(truth.shape[0]) * twin["steps_per_cycle"] * twin["dt"]
fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
for i, name in enumerate("xyz"):
    ax = axes[i]
    ax.plot(t, truth[:, i], "k", lw=1.2, label="truth")
    ax.plot(t, res["open_loop"][0][:, i], color="0.6", lw=0.8, label="open loop mean")
    ax.plot(t, res["ensrf"][0][:, i], "C0", lw=0.9, label="EnSRF mean")
    if i == 0:
        ax.plot(t, obs[:, 0], ".", ms=2.5, color="C3", label="obs (x only)")
    ax.set_ylabel(name)
    ax.set_xlim(0, 40)
axes[0].legend(ncol=4, fontsize=8, loc="upper right")
axes[-1].set_xlabel("model time")
fig.suptitle("Only x is observed, yet y and z are tracked through ensemble covariances")
fig.tight_layout()
fig.savefig(FIG / "00_l63_timeseries.png", dpi=150)

# %%
fig, ax = plt.subplots(figsize=(10, 3.5))
for m, c in zip(res, ["0.5", "C1", "C0"]):
    _, e, s = res[m]
    ax.plot(t, e, color=c, lw=0.9, label=f"{m} RMSE")
    ax.plot(t, s, color=c, lw=0.9, ls="--", label=f"{m} spread")
ax.set_yscale("log")
ax.set_xlabel("model time")
ax.set_ylabel("RMSE / spread")
ax.legend(ncol=3, fontsize=8)
ax.set_title("A healthy filter keeps spread close to RMSE")
fig.tight_layout()
fig.savefig(FIG / "00_l63_rmse_spread.png", dpi=150)

# %% [markdown]
# ### 3b. Sanity check against a published benchmark
#
# Before trusting any comparison, check the code on a standard setting:
# observe all three variables every 0.25 time units with R = 2 I, N = 10.
# Published EnKF results for this setup (e.g. the Sakov et al. 2012 setup in
# DAPPER) give a time-mean RMSE of roughly 0.6. If our code gave 2 here,
# something would be wrong.
#
# Note: in the x-only setting above the stochastic EnKF beat the EnSRF.
# That is not a bug (the benchmark below shows the EnSRF is fine). With
# sparse, strongly nonlinear observations, deterministic square-root filters
# can produce a few outlier members, while the random perturbations of the
# stochastic filter re-Gaussianise the ensemble. Which filter wins depends on
# the regime.

# %%
bench = l63.make_truth_and_obs(n_cycles=600, steps_per_cycle=25, obs_std=np.sqrt(2.0),
                               obs_index=(0, 1, 2), seed=3)
for method in ["enkf", "ensrf"]:
    rng = np.random.default_rng(0)
    X = bench["truth"][0][:, None] + rng.standard_normal((3, 10))
    errs = []
    for k in range(bench["truth"].shape[0]):
        if k > 0:
            X = l63.forecast(X, 25)
        X = inflate_multiplicative(X, 1.05)
        if method == "enkf":
            X = enkf_stochastic(X, X.copy(), bench["obs"][k], 2.0, rng)
        else:
            X, _ = ensrf_serial(X, X.copy(), bench["obs"][k], 2.0)
        errs.append(rmse(X.mean(axis=1), bench["truth"][k]))
    print(f"benchmark {method:6s} N=10: time-mean RMSE {np.mean(errs[100:]):.2f} (expect ~0.6)")

# %% [markdown]
# ## 4. Ensemble size and inflation sweep
#
# Small ensembles underestimate the forecast variance. The filter then trusts
# its forecast too much, gives the observation too little weight, and can
# drift away from the truth while reporting a small spread ("filter
# divergence"). Inflation is the usual fix.

# %%
sizes = [5, 10, 20, 50]
infls = [1.0, 1.02, 1.05, 1.1, 1.2]
table = {}
for method in ["enkf", "ensrf"]:
    grid = np.empty((len(sizes), len(infls)))
    for i, n in enumerate(sizes):
        for j, lam in enumerate(infls):
            # Average over 3 seeds: single runs of chaotic systems are noisy.
            vals = [run_filter(method, n, lam, seed=s)[1][burn:].mean() for s in range(3)]
            grid[i, j] = np.mean(vals)
    table[method] = grid

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
vmax = max(g.max() for g in table.values())
for ax, (method, grid) in zip(axes, table.items()):
    im = ax.imshow(grid, cmap="viridis_r", vmin=0, vmax=min(vmax, 8), aspect="auto")
    for i in range(len(sizes)):
        for j in range(len(infls)):
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="w" if grid[i, j] > 4 else "k")
    ax.set_xticks(range(len(infls)), [str(v) for v in infls])
    ax.set_yticks(range(len(sizes)), [str(v) for v in sizes])
    ax.set_xlabel("multiplicative inflation")
    ax.set_title(f"{method}: time-mean RMSE")
axes[0].set_ylabel("ensemble size N")
fig.colorbar(im, ax=axes, shrink=0.8)
fig.savefig(FIG / "00_l63_sweep.png", dpi=150, bbox_inches="tight")

for method, grid in table.items():
    print(method)
    print("   N \\ infl " + " ".join(f"{v:6.2f}" for v in infls))
    for n, row in zip(sizes, grid):
        print(f"   {n:8d} " + " ".join(f"{v:6.2f}" for v in row))

# %% [markdown]
# ## 5. Things to try yourself
# * Set `eps -= eps.mean(...)` off in `da.enkf_stochastic` and compare.
# * In `enkf_stochastic`, replace the perturbed obs by the same `y_obs` for
#   all members (no perturbation). Watch the spread collapse.
# * Observe z only instead of x (`obs_index=(2,)`). Lorenz-63 is much harder
#   to track from z alone: why? (Hint: the symmetry x, y -> -x, -y.)
# * Increase `steps_per_cycle` to 50: errors grow more between
#   observations, the Gaussian assumption gets worse.

# %%
if __name__ == "__main__":
    plt.show()
