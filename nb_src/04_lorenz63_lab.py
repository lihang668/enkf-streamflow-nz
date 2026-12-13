# %% [markdown]
# # 04 Lorenz-63 lab: success and failure of ensemble filters
#
# **Goals**
# 1. Watch an ensemble filter track a chaotic system from observations of
#    only one variable.
# 2. See ensemble collapse, the effect of inflation, and filter divergence.
# 3. Practise "predict, run, explain" on four experiments.
#
# Lorenz-63 has three variables (x, y, z). Two runs that start 1e-6 apart
# diverge within a few time units, so without observations any forecast loses
# the truth. This is a **twin experiment**: we create the truth ourselves, so
# errors can be measured exactly.

# %%
import numpy as np
import matplotlib.pyplot as plt

from enkfnz import lorenz63 as l63
from enkfnz.da import (enkf_stochastic, ensemble_stats, ensrf_serial,
                       inflate_multiplicative, rmse, spread)

# %% [markdown]
# ## 1. Truth and observations
# Observe only x, every 0.25 time units (25 RK4 steps of 0.01), noise std 2.

# %%
twin = l63.make_truth_and_obs(n_cycles=400, steps_per_cycle=25, obs_std=2.0, obs_index=(0,), seed=42)
print("truth:", twin["truth"].shape, " observations:", twin["obs"].shape)

# %% [markdown]
# ## 2. One function for every experiment
# Each cycle: forecast every member with the model, inflate, then analysis.
# The predicted observations are simply the observed rows of the state.
# Options let us switch the method, ensemble size, inflation, which variable
# is observed, the observation interval, and a broken "no perturbation" EnKF.

# %%
def run_filter(method="enkf", N=20, infl=1.02, obs_index=(0,), steps=25, no_pert=False,
               seed=0, n_cycles=400):
    tw = l63.make_truth_and_obs(n_cycles, steps, obs_std=2.0, obs_index=obs_index, seed=42)
    truth, obs, idx, r = tw["truth"], tw["obs"], list(obs_index), 4.0
    rng = np.random.default_rng(seed)
    X = truth[0][:, None] + 3.0 * rng.standard_normal((3, N))   # poor initial guess
    err, spr, mean = np.empty(n_cycles), np.empty(n_cycles), np.empty((n_cycles, 3))
    for k in range(n_cycles):
        if k > 0:
            X = l63.forecast(X, steps)
        if method != "open_loop":
            X = inflate_multiplicative(X, infl)
            Y = X[idx, :]
            if method == "ensrf":
                X, _ = ensrf_serial(X, Y, obs[k], r)
            elif no_pert:                     # deliberately wrong: same obs for all
                _, A = ensemble_stats(X)
                _, B = ensemble_stats(Y)
                K = np.linalg.solve(B @ B.T / (N - 1) + r * np.eye(len(idx)), (A @ B.T / (N - 1)).T).T
                X = X + K @ (obs[k][:, None] - Y)
            else:
                X = enkf_stochastic(X, Y, obs[k], r, rng)
        mean[k] = X.mean(axis=1)
        err[k] = rmse(mean[k], truth[k])
        spr[k] = spread(X)
    return {"mean": mean, "err": err, "spr": spr, "truth": truth, "obs": obs}

def summary(res, burn=50):
    return f"RMSE {res['err'][burn:].mean():5.2f}   spread {res['spr'][burn:].mean():5.2f}"

# %% [markdown]
# ## 3. Open loop vs stochastic EnKF vs EnSRF (N = 20)
# **Predict:** the open loop has a perfect model and a perfect start (plus noise).
# Will its error stay small?

# %%
runs = {m: run_filter(m) for m in ["open_loop", "enkf", "ensrf"]}
for m, res in runs.items():
    print(f"{m:10s} {summary(res)}")

# %%
t = np.arange(400) * 0.25
fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
for i, name in enumerate("xyz"):
    axes[i].plot(t, runs["enkf"]["truth"][:, i], "k", lw=1.2, label="truth")
    axes[i].plot(t, runs["open_loop"]["mean"][:, i], color="0.6", lw=0.8, label="open loop")
    axes[i].plot(t, runs["enkf"]["mean"][:, i], "C1", lw=0.9, label="EnKF mean")
    axes[i].plot(t, runs["ensrf"]["mean"][:, i], "C0", lw=0.9, ls="--", label="EnSRF mean")
    if i == 0:
        axes[i].plot(t, runs["enkf"]["obs"][:, 0], ".", ms=2.5, color="C3", label="obs (x only)")
    axes[i].set_ylabel(name)
    axes[i].set_xlim(0, 40)
axes[0].legend(ncol=4, fontsize=8)
axes[-1].set_xlabel("model time")
fig.suptitle("Only x is observed; y and z are corrected through ensemble covariances")
fig.tight_layout()

# %% [markdown]
# The same runs as error and spread over time. A healthy filter keeps its
# spread (its own estimate of uncertainty) close to its actual error.

# %%
fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(t, runs["ensrf"]["err"], label="EnSRF RMSE (actual error)")
ax.plot(t, runs["ensrf"]["spr"], label="EnSRF spread (self-estimated uncertainty)")
ax.plot(t, runs["enkf"]["err"], label="EnKF RMSE (actual error)")
ax.plot(t, runs["enkf"]["spr"], label="EnKF spread (self-estimated uncertainty)")
ax.set_xlabel("model time")
ax.set_ylabel("error / spread")
ax.legend(fontsize=8)
ax.set_title("Error and spread over time: the error spikes where spread is far below it")
fig.tight_layout()

# %% [markdown]
# Note the surprise: here the **stochastic EnKF beats the EnSRF**. That is not a
# bug. On the standard benchmark (all three variables observed, R = 2 I,
# N = 10) both reach a time-mean RMSE of about 0.55 to 0.6, as published.
# With sparse, strongly nonlinear observations, deterministic filters can
# produce a few outlier members, while the random perturbations of the
# stochastic filter keep the ensemble closer to Gaussian. Which filter wins
# depends on the regime.
#
# ## 4. Ensemble size and inflation
# **Predict:** for N = 5 without inflation, is spread larger or smaller than RMSE?

# %%
sizes, infls = [5, 10, 20, 50], [1.0, 1.05, 1.2]
grid = np.array([[np.mean([run_filter("enkf", N, lam, seed=s)["err"][50:].mean() for s in range(2)])
                  for lam in infls] for N in sizes])
print("time-mean RMSE, stochastic EnKF (mean of 2 seeds)")
print("    N \\ inflation " + "".join(f"{v:8.2f}" for v in infls))
for N, row in zip(sizes, grid):
    print(f"    {N:4d}          " + "".join(f"{v:8.2f}" for v in row))

# %% [markdown]
# ## 5. Five experiments (predict first, then run)
# (a) EnKF without observation perturbations; (b) observe z instead of x;
# (c) observations twice as far apart; (d) N = 5 and no inflation;
# (e) observations twice as far apart, with inflation 1.2.
# Reference: the stochastic EnKF above, and the open loop at about 7.8.

# %%
experiments = {
    "(a) no perturbation":   dict(no_pert=True),
    "(b) observe z only":    dict(obs_index=(2,)),
    "(c) obs every 0.5":     dict(steps=50),
    "(d) N=5, no inflation": dict(N=5, infl=1.0),
    "(e) obs every 0.5, inflate 1.2": dict(steps=50, infl=1.2),
}
for label, kw in experiments.items():
    vals = [run_filter("enkf", seed=s, **kw) for s in range(3)]
    e = np.mean([v["err"][50:].mean() for v in vals])
    s_ = np.mean([v["spr"][50:].mean() for v in vals])
    print(f"{label:32s} RMSE {e:5.2f}   spread {s_:5.2f}")

# %% [markdown]
# <details><summary>What to see (open after predicting)</summary>
#
# (a) Spread falls well below the RMSE and the RMSE rises: the filter grows ever more
# confident and ever more wrong. Classic collapse.<br>
# (b) Close to the open loop. Lorenz-63 is symmetric under (x, y) -> (-x, -y): z alone cannot
# tell which "wing" the system is on.<br>
# (c) Larger errors: they grow more between observations and the forecast distribution
# becomes less Gaussian. Does more inflation help? See (e).<br>
# (d) Spread much smaller than RMSE: overconfidence, with stretches where the truth is lost.<br>
# (e) No. In (c) the spread already matched the RMSE, so the larger error is not caused by
# overconfidence. Inflation 1.2 makes the spread larger than the RMSE (underconfident) and
# the RMSE slightly worse. Inflation fixes a spread that is too small; it cannot make up for
# observations that are too far apart.
# </details>
#
# ## Self-check
# <details><summary>How do you tell from the RMSE and spread curves whether a filter is healthy?</summary>
# Over time the spread should be close to the RMSE of the ensemble mean. Spread far below
# RMSE: overconfident (collapse, divergence). Far above: underconfident.
# </details>
#
# **Summary.** *With a small ensemble and no inflation, the spread collapses and the filter stops
# listening to the observations (filter divergence); a larger ensemble or inflation keeps it working.*
