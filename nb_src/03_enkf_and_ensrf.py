# %% [markdown]
# # 03 The stochastic EnKF and the square-root filter (EnSRF)
#
# **Goals**
# 1. See numerically why the stochastic EnKF perturbs the observations.
# 2. See why a square-root filter does the same job without random numbers.
# 3. Do one EnSRF update by hand for a hydrology-like state (S, R).
# 4. Read the project's implementation (`src/enkfnz/da.py`) and break it on purpose.
#
# This is the central lesson. Reading: Burgers et al. (1998); Whitaker and Hamill (2002).

# %%
import inspect
import numpy as np
import matplotlib.pyplot as plt

from enkfnz import da
from enkfnz.da import enkf_stochastic, ensrf_serial, ensemble_stats

# %% [markdown]
# ## 1. Same observation for everyone, or one noisy copy each?
#
# Prior N(20, 4), observation 23 with variance 1. The exact posterior variance
# is $(1-K)\cdot 4 = 0.8$ with $K = 0.8$.
#
# If every member $j$ is updated with the same $y$:
# $x^a_j - \bar x^a = (1-K)(x^f_j - \bar x^f)$, so the variance becomes
# $(1-K)^2\sigma_f^2$, too small. Giving each member its own noisy copy
# $y + \varepsilon_j$ adds back $K^2\sigma_o^2$ on average.
#
# **Predict** the three variances below (large ensemble).

# %%
XF_MEAN, VAR_F, Y, VAR_O = 20.0, 4.0, 23.0, 1.0

def update_same_obs(xf, y, var_o):
    var_f = xf.var(ddof=1)
    K = var_f / (var_f + var_o)
    return xf + K * (y - xf)

def update_perturbed_obs(xf, y, var_o, rng):
    var_f = xf.var(ddof=1)
    K = var_f / (var_f + var_o)
    y_j = y + rng.normal(0.0, np.sqrt(var_o), xf.size)
    return xf + K * (y_j - xf)

def update_sqrt(xf, y, var_o):
    """Square root: the mean moves with K, anomalies shrink by (1 - alpha K)."""
    var_f = xf.var(ddof=1)
    K = var_f / (var_f + var_o)
    alpha = 1.0 / (1.0 + np.sqrt(var_o / (var_f + var_o)))
    m = xf.mean()
    return (m + K * (y - m)) + (1.0 - alpha * K) * (xf - m)

rng = np.random.default_rng(0)
xf = rng.normal(XF_MEAN, np.sqrt(VAR_F), 200_000)
print("theory               0.800")
print(f"same obs for all   : {update_same_obs(xf, Y, VAR_O).var(ddof=1):.3f}   (= (1-K)^2 * 4 = 0.16)")
print(f"perturbed obs      : {update_perturbed_obs(xf, Y, VAR_O, rng).var(ddof=1):.3f}")
print(f"square root        : {update_sqrt(xf, Y, VAR_O).var(ddof=1):.3f}")

# %% [markdown]
# Both fixes work on average. The difference shows up with **small** ensembles.
# **Predict:** with N = 20, is the perturbed-observation variance exactly the
# target every time?

# %%
N, reps = 20, 5000
ratio_pert, ratio_sqrt = [], []
for _ in range(reps):
    xf = rng.normal(XF_MEAN, np.sqrt(VAR_F), N)
    vf = xf.var(ddof=1)
    target = (1 - vf / (vf + VAR_O)) * vf          # Kalman target for THIS prior sample
    ratio_pert.append(update_perturbed_obs(xf, Y, VAR_O, rng).var(ddof=1) / target)
    ratio_sqrt.append(update_sqrt(xf, Y, VAR_O).var(ddof=1) / target)
print(f"perturbed obs: mean {np.mean(ratio_pert):.3f}, std {np.std(ratio_pert):.3f}")
print(f"square root  : mean {np.mean(ratio_sqrt):.3f}, std {np.std(ratio_sqrt):.3f}")

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.hist(ratio_pert, bins=60, alpha=0.7, label="perturbed obs")
ax.axvline(1.0, color="k", lw=2, label="square root (always 1)")
ax.set_xlabel("analysis variance / Kalman target   (N = 20)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. One EnSRF update by hand, for (S, R)
#
# State: soil store S and routing store R [mm]. The observation is flow, which
# the model computes from the state. Each member therefore carries a
# **predicted observation** $Y_j$. Here we fake it with a toy function where
# flow depends strongly on R and weakly on S.
#
# Serial EnSRF for one scalar observation $y$ with error variance $r$
# (Whitaker and Hamill 2002):
#
# | quantity | formula |
# |---|---|
# | anomalies | $\mathbf A = \mathbf X - \bar{\mathbf x}$, $\;\mathbf b = Y - \bar y$ |
# | variance of predicted obs | $s^2 = \mathbf b\mathbf b^\top/(N-1)$ |
# | covariance state-obs | $\mathbf c = \mathbf A\mathbf b^\top/(N-1)$ |
# | gain | $\mathbf K = \mathbf c/(s^2 + r)$ |
# | mean update | $\bar{\mathbf x}^a = \bar{\mathbf x} + \mathbf K(y - \bar y)$ |
# | anomaly update | $\mathbf A^a = \mathbf A - \alpha\,\mathbf K\mathbf b$, $\;\alpha = 1/(1 + \sqrt{r/(s^2+r)})$ |
#
# **Predict:** the observed flow is above the forecast mean. Which way do S
# and R move? Which moves more?

# %%
def predicted_flow(X):
    S, R = X
    return 0.02 * R**1.5 + 0.002 * S

def ensrf_one_obs(X, Y, y, r):
    """Serial EnSRF for one scalar observation. X: (n, N), Y: (N,)."""
    N = X.shape[1]
    xbar = X.mean(axis=1)
    A = X - xbar[:, None]
    ybar = Y.mean()
    b = Y - ybar
    s2 = b @ b / (N - 1)
    c = A @ b / (N - 1)
    K = c / (s2 + r)
    alpha = 1.0 / (1.0 + np.sqrt(r / (s2 + r)))
    xbar_a = xbar + K * (y - ybar)
    A_a = A - alpha * np.outer(K, b)
    return xbar_a[:, None] + A_a

rng = np.random.default_rng(3)
X = np.vstack([rng.normal(60.0, 10.0, 30), rng.normal(25.0, 5.0, 30)])   # rows: S, R
Y = predicted_flow(X)
y_obs = Y.mean() + 1.0
r = (0.1 * y_obs) ** 2

Xa = ensrf_one_obs(X, Y, y_obs, r)
Xa_ref, _ = ensrf_serial(X, Y[None, :], [y_obs], r)
assert np.allclose(Xa, Xa_ref)
print("your update matches enkfnz.da.ensrf_serial\n")
for name, i in (("S", 0), ("R", 1)):
    print(f"{name}: mean {X[i].mean():6.2f} -> {Xa[i].mean():6.2f}   std {X[i].std(ddof=1):5.2f} -> "
          f"{Xa[i].std(ddof=1):5.2f}   corr(state, Y) = {np.corrcoef(X[i], Y)[0, 1]:+.2f}")

# %% [markdown]
# R moves a lot and its spread shrinks: flow depends mainly on R. S barely
# moves because its correlation with Y is tiny. **Try it:** change the seed in
# `default_rng(3)`; with N = 30 the sample correlation of S can wander to
# +/-0.2 by chance (lesson 02), and S then gets "corrected" by noise.
#
# ## 3. Reading the project code
#
# The project's version works for several observations at once and treats Y
# as part of an augmented state, so later observations see the effect of
# earlier ones. Read it slowly. Before reading `enkf_stochastic`, write down
# the shapes of `A`, `B`, `C_xy`, `K`, `D` for n = 3, m = 1, N = 20.

# %%
print(inspect.getsource(da.enkf_stochastic))

# %% [markdown]
# Questions while reading:
# * Why `np.linalg.solve` instead of `np.linalg.inv`? (Cheaper and more accurate.)
# * What does `eps -= eps.mean(axis=1, keepdims=True)` do? (It makes the
#   ensemble-mean update exactly the Kalman one; only the spread stays random.)

# %%
print(inspect.getsource(da.ensrf_serial))

# %% [markdown]
# ## 4. Break it on purpose
#
# What if $\alpha = 1$ (shrink anomalies as if everyone used the same
# observation)? We do not edit the package; we write the broken variant here
# and compare both with the exact Kalman answer computed from the same prior
# sample, for **two** observations processed one after the other.
#
# **Predict:** with alpha = 1, will the analysis mean be right? The covariance?

# %%
def ensrf_alpha(X, Y, y_obs, r, alpha_one=False):
    """Copy of the serial EnSRF with an option to force alpha = 1."""
    n, N = X.shape[0], X.shape[1]
    Z = np.vstack([X, Y])
    for k in range(Y.shape[0]):
        zbar, Az = ensemble_stats(Z)
        b = Z[n + k] - Z[n + k].mean()
        s2 = b @ b / (N - 1)
        K = (Az @ b / (N - 1)) / (s2 + r[k])
        alpha = 1.0 if alpha_one else 1.0 / (1.0 + np.sqrt(r[k] / (s2 + r[k])))
        Z = (zbar + K * (y_obs[k] - Z[n + k].mean()))[:, None] + Az - alpha * np.outer(K, b)
    return Z[:n]

def kalman_from_sample(X, H, r, y):
    mu, A = ensemble_stats(X)
    P = A @ A.T / (X.shape[1] - 1)
    K = P @ H.T @ np.linalg.inv(H @ P @ H.T + np.diag(r))
    return mu + K @ (y - H @ mu), (np.eye(len(mu)) - K @ H) @ P

rng = np.random.default_rng(0)
L = rng.standard_normal((3, 3))
X = rng.multivariate_normal(np.zeros(3), L @ L.T + 3 * np.eye(3), size=40).T
for m in (1, 2):
    H = rng.standard_normal((m, 3))
    r = np.array([0.5, 1.5])[:m]
    y = rng.standard_normal(m)
    mu_k, Pa_k = kalman_from_sample(X, H, r, y)
    for flag in (False, True):
        Xa = ensrf_alpha(X, H @ X, y, r, alpha_one=flag)
        mu_a, Aa = ensemble_stats(Xa)
        Pa = Aa @ Aa.T / 39
        print(f"{m} obs, alpha {'= 1   ' if flag else 'correct'}: mean error {np.abs(mu_a - mu_k).max():.1e}, "
              f"covariance error {np.abs(Pa - Pa_k).max():.1e}")

# %% [markdown]
# With **one** observation, alpha = 1 leaves the mean exact (the mean formula
# has no alpha) but the covariance too small. With **two** observations in
# series, the mean is wrong too: the over-shrunk spread after observation 1
# gives observation 2 a wrong gain. An error in the variance leaks into the
# mean. (This is what `tests/test_da.py` would catch.)
#
# ## Self-check
#
# <details><summary>1. Do the stochastic EnKF and the EnSRF give the same analysis mean?</summary>
# Yes, both use the Kalman formula for the mean. They differ in the anomalies: random
# perturbations (right on average) versus a deterministic shrink (exact every time).
# </details>
#
# <details><summary>2. When is multiplicative inflation not enough?</summary>
# When some direction has zero spread (for example all members clipped to 0): scaling zero gives
# zero. Then you need additive noise or perturbed forcing to inject spread.
# </details>
#
# <details><summary>3. With one observation per day, which filter would you choose?</summary>
# Probably the EnSRF: scalar formulas, no sampling noise. But in strongly nonlinear settings the
# stochastic version can be more robust (lesson 04), so the project compares both.
# </details>
#
# **In one sentence:** *The stochastic EnKF perturbs observations so the analysis spread is right on
# average; a square-root filter gets the same mean and the exact target covariance deterministically,
# which matters with small ensembles.*
