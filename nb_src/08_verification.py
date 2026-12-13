# %% [markdown]
# # 08 Scoring probabilistic forecasts
#
# **Goals**
# 1. Write the CRPS of an ensemble in plain numpy and see what it rewards.
# 2. Read a rank histogram.
# 3. Understand calibration (reliability) versus sharpness.
#
# Five synthetic forecasters predict the same truth $y_t = m_t + N(0,1)$, where
# $m_t$ is a predictable signal. Only one is statistically consistent.

# %%
import numpy as np
import matplotlib.pyplot as plt

from enkfnz.verify import crps_ensemble, rank_histogram, reliability_curve, spread_error

rng = np.random.default_rng(7)
T, N = 5000, 20
m = rng.normal(0.0, 2.0, T)
y = m + rng.standard_normal(T)
ens = {
    "calibrated":     m[:, None] + rng.standard_normal((T, N)),
    "overconfident":  m[:, None] + 0.3 * rng.standard_normal((T, N)),
    "underconfident": m[:, None] + 3.0 * rng.standard_normal((T, N)),
    "biased":         m[:, None] + 1.0 + rng.standard_normal((T, N)),
    "climatology":    rng.choice(y, size=(T, N)),
}

# %% [markdown]
# ## 1. The CRPS
# $$\mathrm{CRPS} = \frac1N\sum_i |x_i - y| - \frac{1}{2N^2}\sum_i\sum_j |x_i - x_j|$$
# The first term rewards accuracy, the second rewards honest spread. Same units
# as the variable; lower is better; with one member it is the absolute error.

# %%
def crps_one(members, y):
    """CRPS of one ensemble forecast (1-D array) for one observation y."""
    x = np.asarray(members, dtype=float)
    n = x.size
    return np.mean(np.abs(x - y)) - np.sum(np.abs(x[:, None] - x[None, :])) / (2 * n**2)

for t in range(5):
    assert np.isclose(crps_one(ens["calibrated"][t], y[t]),
                      crps_ensemble(ens["calibrated"][t:t + 1], y[t:t + 1])[0])
print("crps_one matches enkfnz.verify.crps_ensemble (which uses a faster sorted formula)")

# %% [markdown]
# ## 2. Five forecasters
# **Predict:** rank them by CRPS. Which two have almost the same ensemble-mean
# RMSE? Which look perfectly "calibrated"? Are they all useful?

# %%
print(f"{'forecaster':15s} {'RMSE(mean)':>10s} {'CRPS':>7s} {'spread/err':>11s}")
for name, e in ens.items():
    rmse = np.sqrt(np.mean((e.mean(axis=1) - y) ** 2))
    print(f"{name:15s} {rmse:10.3f} {crps_ensemble(e, y).mean():7.3f} {spread_error(e, y)['ratio']:11.2f}")

fig, axes = plt.subplots(1, 5, figsize=(13, 2.6), sharey=True)
for ax, (name, e) in zip(axes, ens.items()):
    h = rank_histogram(e, y)
    ax.bar(range(h.size), h / h.sum(), color="C0")
    ax.axhline(1 / (N + 1), color="k", lw=0.8, ls="--")
    ax.set_title(name, fontsize=9)
axes[0].set_ylabel("frequency")
fig.suptitle("Rank histograms (dashed: flat = consistent)", fontsize=10)
fig.tight_layout()

# %% [markdown]
# * U-shape: the truth often falls outside the ensemble, spread too small.
# * Dome: spread too large. Slope: bias.
# * Climatology is flat (perfectly calibrated) and still the worst by CRPS:
#   it is not **sharp**. Good forecasts are as sharp as possible while
#   staying calibrated (Gneiting and Raftery 2007).
#
# ## 3. Reliability diagram for an event
# Event: y > 2. Forecast probability = fraction of members above 2.
# A reliable forecast lies on the diagonal.

# %%
fig, ax = plt.subplots(figsize=(4.2, 4.2))
for name in ["calibrated", "overconfident", "underconfident"]:
    rc = reliability_curve(ens[name], y, threshold=2.0)
    ax.plot(rc["p_mean"], rc["o_freq"], "o-", ms=4, label=name)
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set_xlabel("forecast probability"); ax.set_ylabel("observed frequency")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Self-check
# <details><summary>1. Why not judge an ensemble by the RMSE of its mean?</summary>
# The RMSE ignores spread: two forecasts with the same mean and very different spread score the same,
# yet one tells the user honestly how uncertain it is.
# </details>
# <details><summary>2. Is a flat rank histogram enough?</summary>
# No. Climatology is flat. You also need sharpness; the CRPS measures both.
# </details>
# <details><summary>3. In stage 5, what are the references for the CRPS skill score, and why two?</summary>
# The open-loop ensemble (how much does assimilation add?) and persistence (is the system better than
# the simplest forecast?).
# </details>
#
# **Summary.** *Ensembles are verified with the CRPS and its skill score against open loop and
# persistence, plus rank histograms and reliability diagrams, because a forecast should be calibrated
# and as sharp as possible.*
