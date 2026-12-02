# %% [markdown]
# # 01 The Kalman filter with one variable
#
# **Goals**
# 1. Understand how two uncertain estimates are combined, and why the result
#    is better than either.
# 2. Write the two-line heart of the Kalman filter.
# 3. Run a filter in time and see the gain settle to a constant.
# 4. See what happens when the filter is told the wrong uncertainty.

# %%
import numpy as np
import matplotlib.pyplot as plt

# %% [markdown]
# ## 1. Two thermometers
#
# The temperature of a room is unknown. You have two independent estimates:
#
# * a **forecast** (prior): about $x_f = 20$ degC, variance $\sigma_f^2 = 4$;
# * an **observation**: $y = 23$ degC, error variance $\sigma_o^2 = 1$.
#
# Multiplying the two Gaussian densities (Bayes' rule) gives another Gaussian:
#
# $$x_a = x_f + K\,(y - x_f),\qquad K = \frac{\sigma_f^2}{\sigma_f^2 + \sigma_o^2},\qquad \sigma_a^2 = (1-K)\,\sigma_f^2 .$$
#
# * $K$ is the **Kalman gain**: the weight given to the observation.
# * $y - x_f$ is the **innovation**: the surprise brought by the observation.
#
# **Predict:** is $x_a$ closer to 20 or to 23? Roughly what value?

# %%
def analysis(xf, var_f, y, var_o):
    """Combine a forecast (xf, var_f) with an observation (y, var_o).

    Returns (xa, var_a, K): analysis mean, analysis variance, Kalman gain.
    """
    K = var_f / (var_f + var_o)
    xa = xf + K * (y - xf)
    var_a = (1.0 - K) * var_f
    return xa, var_a, K


xa, va, K = analysis(20.0, 4.0, 23.0, 1.0)
print(f"K = {K:.2f}, xa = {xa:.2f}, var_a = {va:.2f}, std_a = {np.sqrt(va):.2f}")
assert np.isclose(K, 0.8) and np.isclose(xa, 22.4) and np.isclose(va, 0.8)
print("check passed")

# %% [markdown]
# The posterior variance (0.8) is smaller than both the forecast (4) and the
# observation (1): two independent pieces of information are better than one.
# Let us draw the three densities.

# %%
def gauss(x, m, v):
    return np.exp(-0.5 * (x - m) ** 2 / v) / np.sqrt(2 * np.pi * v)

x = np.linspace(12, 30, 500)
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(x, gauss(x, 20, 4), label="forecast N(20, 4)")
ax.plot(x, gauss(x, 23, 1), label="observation N(23, 1)")
ax.plot(x, gauss(x, xa, va), "k", lw=2, label=f"analysis N({xa:.1f}, {va:.1f})")
ax.set_xlabel("temperature [degC]")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# **Try it.** Change `var_o` below to 0.01, 4 and 1000 and rerun. When does the
# analysis ignore the observation? What does a forecast variance of zero mean
# for a filter? (This is exactly "ensemble collapse", lesson 04.)

# %%
for var_o in [0.01, 1.0, 4.0, 1000.0]:
    xa_, va_, K_ = analysis(20.0, 4.0, 23.0, var_o)
    print(f"var_o = {var_o:8.2f}  ->  K = {K_:.3f}, xa = {xa_:.2f}, var_a = {va_:.3f}")

# %% [markdown]
# ## 2. A filter running in time
#
# Now the truth changes every day: a random walk $x_t = x_{t-1} + w_t$, with
# model error variance $Q$. We observe $y_t = x_t + v_t$ with error variance $R$.
# Each day has two steps:
#
# | step | mean | variance |
# |---|---|---|
# | forecast | $x^f_t = x^a_{t-1}$ | $P^f_t = P^a_{t-1} + Q$ |
# | analysis | $x^a_t = x^f_t + K_t(y_t - x^f_t)$ | $P^a_t = (1-K_t)P^f_t$ |
#
# The forecast step makes the variance grow (the model is imperfect); the
# analysis step shrinks it (the observation brings information).
#
# **Predict:** the observations have error std 1. Will the filter's error be
# about 1, about 0.5, or about 0.1?

# %%
def kalman_random_walk(y, Q, R, x0=0.0, P0=10.0):
    """Filter a random walk. Returns arrays of analysis means, variances and gains."""
    T = len(y)
    xa_out, Pa_out, K_out = np.empty(T), np.empty(T), np.empty(T)
    xa, Pa = x0, P0
    for t in range(T):
        xf, Pf = xa, Pa + Q
        xa, Pa, K = analysis(xf, Pf, y[t], R)
        xa_out[t], Pa_out[t], K_out[t] = xa, Pa, K
    return xa_out, Pa_out, K_out


rng = np.random.default_rng(0)
T, Q, R = 300, 0.1, 1.0
x_true = np.cumsum(rng.normal(0.0, np.sqrt(Q), T))
y = x_true + rng.normal(0.0, np.sqrt(R), T)
xa, Pa, K = kalman_random_walk(y, Q, R)

rmse_obs = np.sqrt(np.mean((y - x_true) ** 2))
rmse_kf = np.sqrt(np.mean((xa[50:] - x_true[50:]) ** 2))
print(f"RMSE of raw observations : {rmse_obs:.3f}")
print(f"RMSE of Kalman estimate  : {rmse_kf:.3f}")
print(f"filter's own claim       : {np.sqrt(Pa[50:].mean()):.3f}   (sqrt of mean analysis variance)")

# %%
fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
ax[0].plot(y, ".", ms=2, color="0.6", label="observations")
ax[0].plot(x_true, "k", lw=1, label="truth")
ax[0].plot(xa, "C0", lw=1, label="Kalman estimate")
ax[0].legend(fontsize=8)
ax[1].plot(K, "C1")
ax[1].set_ylabel("gain K")
ax[1].set_xlabel("day")
fig.tight_layout()

# %% [markdown]
# The gain settles quickly. In steady state $P_f$ solves
# $P_f^2 - QP_f - QR = 0$, so $P_f = (Q + \sqrt{Q^2 + 4QR})/2$.

# %%
Pf_inf = (Q + np.sqrt(Q**2 + 4 * Q * R)) / 2
K_inf = Pf_inf / (Pf_inf + R)
print(f"gain after 300 days {K[-1]:.4f}, analytic steady state {K_inf:.4f}")

# %% [markdown]
# ## 3. A filter that is told the wrong uncertainty
#
# The filter's "own claim" matched the real error above: it is honest about
# its uncertainty. Now tell it the model is 10 times better than it really is
# (use Q/10 inside the filter, while the truth still uses Q).
#
# **Predict:** will the real error go up or down? And the claimed error?

# %%
xa_w, Pa_w, K_w = kalman_random_walk(y, Q / 10, R)
print(f"true Q in filter : real RMSE {rmse_kf:.3f}, claimed {np.sqrt(Pa[50:].mean()):.3f}, gain {K[-1]:.3f}")
print(f"Q/10 in filter   : real RMSE {np.sqrt(np.mean((xa_w[50:] - x_true[50:])**2)):.3f}, "
      f"claimed {np.sqrt(Pa_w[50:].mean()):.3f}, gain {K_w[-1]:.3f}")

# %% [markdown]
# An overconfident filter gives the observations too little weight, lags behind
# the truth, and *claims* to be more accurate than it is. Ensemble filters hit
# the same problem when their spread is too small (lessons 04 and 07).
#
# ## Self-check
#
# <details><summary>1. What happens to K and x_a when sigma_o goes to infinity? When sigma_f goes to 0?</summary>
# K goes to 0 in both cases and x_a = x_f: the observation is ignored. sigma_f = 0 is what an
# ensemble with zero spread looks like: the filter becomes deaf to observations.
# </details>
#
# <details><summary>2. Why is the analysis variance always smaller than the forecast variance?</summary>
# Because it is (1 - K) sigma_f^2 with 0 <= K <= 1. Any finite-error observation adds information.
# </details>
#
# <details><summary>3. In the random walk, what sets the steady-state gain?</summary>
# The ratio Q / R: how fast the truth drifts compared with how noisy the observations are.
# </details>
#
# **In one sentence:** *The Kalman update is a precision-weighted average of the forecast and the
# observation; the gain is set by their relative uncertainties.*
