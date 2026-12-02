# %% [markdown]
# # 07 Where spread comes from: an open-loop ensemble on Hangaroa
#
# **Goals**
# 1. Understand why each member gets its own version of the rainfall.
# 2. Check the two properties of the perturbation (mean one; time memory).
# 3. Run 50 GR4J members on real forcing (no data assimilation yet) and judge
#    the spread with three diagnostics that can disagree.

# %%
import numpy as np
import matplotlib.pyplot as plt

from enkfnz.data import CamelsNZ, default_root
from enkfnz.gr4j import GR4JParams, init_state, step_ensemble
from enkfnz.perturb import AR1LogNormal, perturb_observation
from enkfnz.verify import crps_ensemble, rank_histogram, spread_error

PAR = GR4JParams(x1=73.0, x2=1.129, x3=34.1, x4=1.235)

# %% [markdown]
# ## 1. The rainfall multiplier
# $P_j(t) = P_{obs}(t)\, m_j(t)$ with $m = \exp(\sigma\varepsilon - \sigma^2/2)$ and
# $\varepsilon_t = \phi\,\varepsilon_{t-1} + \sqrt{1-\phi^2}\,\eta_t$, $\eta_t \sim N(0,1)$.
#
# * multiplicative: no error on dry days, large errors in storms, P stays >= 0;
# * $-\sigma^2/2$ makes the mean exactly 1 (moment generating function of a normal);
# * the AR(1) memory: a storm under-caught today is likely under-caught tomorrow.
#
# **Predict:** for sigma = 0.3 and phi = 0.6, the mean multiplier, and the
# lag-1 autocorrelation of epsilon.

# %%
rng = np.random.default_rng(0)
pert = AR1LogNormal(n_ens=2000, sigma=0.3, phi=0.6, rng=rng)
m = np.array([pert.sample() for _ in range(500)])          # (time, members)
eps = (np.log(m) + 0.5 * 0.3**2) / 0.3                       # recover epsilon
lag1 = np.mean([np.corrcoef(eps[:-1, j], eps[1:, j])[0, 1] for j in range(200)])
print(f"mean multiplier {m.mean():.3f}, 5-95% range {np.percentile(m, 5):.2f}-{np.percentile(m, 95):.2f}, "
      f"lag-1 autocorrelation {lag1:.2f}")

# %% [markdown]
# ## 2. Open-loop ensemble
# 2009 is spin-up, 2010 to 2014 is scored.

# %%
N_ENS, SIGMA_E = 50, 0.1
df = CamelsNZ(default_root()).load_daily(21437).loc["2009-01-01":"2014-12-31"]

def run_open_loop(P, E, sigma_p, phi, rng):
    """Return the flow ensemble, shape (days, N_ENS)."""
    pert_p = AR1LogNormal(N_ENS, sigma_p, phi, rng)
    pert_e = AR1LogNormal(N_ENS, SIGMA_E, 0.9, rng)
    X = init_state(PAR, N_ENS)
    Q = np.empty((len(P), N_ENS))
    for t in range(len(P)):
        X, q = step_ensemble(X, P[t] * pert_p.sample(), E[t] * pert_e.sample(), PAR)
        Q[t] = q
    return Q

def diagnose(sigma_p, phi, seed=42, plot=False):
    rng = np.random.default_rng(seed)
    Q = run_open_loop(df.P.values, df.E.values, sigma_p, phi, rng)
    keep = df.index >= "2010-01-01"
    Q, obs = Q[keep], df.Q.values[keep]
    Qn = perturb_observation(Q, rng)      # add observation error before comparing (like with like)
    lo, hi = np.nanpercentile(Qn, [5, 95], axis=1)
    ok = np.isfinite(obs)
    inside = (obs >= lo) & (obs <= hi)
    high, low = ok & (obs > np.nanpercentile(obs, 90)), ok & (obs < np.nanpercentile(obs, 30))
    print(f"sigma {sigma_p:4.2f} phi {phi:3.1f} | 90% band covers {inside[ok].mean():4.0%} "
          f"(high flows {inside[high].mean():4.0%}, low {inside[low].mean():4.0%}) | "
          f"spread/error {spread_error(Qn, obs)['ratio']:.2f} | CRPS {np.nanmean(crps_ensemble(Qn, obs)):.3f}")
    if plot:
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [3, 1]})
        d = df.index[keep][:365]
        ax[0].fill_between(d, lo[:365], hi[:365], color="C0", alpha=0.3, label="ensemble 5-95%")
        ax[0].plot(d, obs[:365], "k", lw=0.8, label="observed")
        ax[0].set_yscale("log"); ax[0].legend(fontsize=8)
        ax[0].set_title(f"Open loop 2010, sigma = {sigma_p}, phi = {phi}")
        h = rank_histogram(Qn, obs)
        ax[1].bar(range(h.size), h); ax[1].set_title("rank histogram")
        fig.tight_layout()

# %% [markdown]
# **Predict:** with sigma = 0.3, will the 90% band contain about 90% of the
# observations? And with airGRdatassim's much larger rainfall error (it uses
# factors uniform on [0.35, 1.65], comparable to sigma around 0.65)?

# %%
diagnose(0.3, 0.6, plot=True)

# %%
for s, ph in [(0.65, 0.6), (0.3, 0.0), (0.3, 0.9)]:
    diagnose(s, ph)

# %% [markdown]
# With sigma = 0.3 the ensemble is too narrow, worst in floods. With 0.65 the
# coverage looks close to right while the spread/error ratio says "too wide".
# The two disagree because errors are very skewed: coverage counts days, the
# spread/error ratio averages squares and is dominated by a few big floods.
# One diagnostic is never enough (lesson 08).
#
# ## Self-check
# <details><summary>1. If all members used the same rainfall, what would happen? Does inflation fix it?</summary>
# Members would converge (the model forgets initial differences), spread would go to zero and the
# EnKF would ignore observations. Multiplicative inflation scales existing spread, so zero stays zero:
# you must perturb the forcing.
# </details>
# <details><summary>2. Why add observation error to the members before computing coverage?</summary>
# The observation itself is noisy. Comparing a noise-free ensemble with noisy observations makes any
# ensemble look too narrow.
# </details>
