# %% [markdown]
# # 02 From covariance to ensembles
#
# **Goals**
# 1. See how an observation of one variable corrects another, unobserved one,
#    through their covariance. This is why a flow observation can correct
#    soil moisture.
# 2. Estimate a covariance from an ensemble (the core trick of the EnKF).
# 3. Measure how wrong that estimate is for small ensembles, including
#    spurious correlations.
#
# Reading: Katzfuss, Stroud and Wikle (2016), up to the EnKF algorithm.

# %%
import numpy as np
import matplotlib.pyplot as plt

from enkfnz.da import ensemble_stats

# %% [markdown]
# ## 1. Correcting what you do not observe
#
# State $\mathbf{x} = (S, Q)$: soil moisture and flow. We observe only $Q$, so
# $\mathbf H = [0\;\;1]$. The vector Kalman gain is
#
# $$\mathbf K = \mathbf P\mathbf H^\top(\mathbf H\mathbf P\mathbf H^\top + R)^{-1}
#   = \frac{1}{\sigma_Q^2 + R}\begin{pmatrix}\mathrm{cov}(S,Q)\\ \sigma_Q^2\end{pmatrix}.$$
#
# **Predict:** with var(S) = 400, var(Q) = 4, cov(S, Q) = 30 and R = 1, if the
# observed flow is 1 mm/d above the forecast, how much does S change?

# %%
P = np.array([[400.0, 30.0],
              [30.0, 4.0]])
H = np.array([[0.0, 1.0]])
R = np.array([[1.0]])
K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
print("K =", K.ravel())
print("innovation +1 mm/d  ->  S changes by %.1f mm, Q by %.2f mm/d" % (K[0, 0], K[1, 0]))

# %% [markdown]
# **Try it.** Set the covariance to 0 (both off-diagonal entries) and rerun:
# S no longer moves. In a long drought, flow hardly depends on the soil store,
# the covariance is small, and a flow observation says little about S.
#
# ## 2. Estimating a covariance from an ensemble
#
# The EnKF never knows the true $\mathbf P$. It estimates it from $N$ members.
# Convention in this project (and in `da.py`): **one column per member**,
# `X.shape == (n_variables, N)`.
#
# $$\bar{\mathbf x} = \frac1N\sum_j \mathbf x_j,\qquad
#   \mathbf A = \mathbf X - \bar{\mathbf x}\mathbf 1^\top \ \text{(anomalies)},\qquad
#   \mathbf P \approx \frac{\mathbf A\mathbf A^\top}{N-1}.$$

# %%
def sample_cov(X):
    """Sample covariance of an ensemble X with shape (n, N)."""
    N = X.shape[1]
    A = X - X.mean(axis=1, keepdims=True)
    return A @ A.T / (N - 1)


rng = np.random.default_rng(1)
X = rng.standard_normal((2, 5))
print(np.round(sample_cov(X), 3))
assert np.allclose(sample_cov(X), np.cov(X)), "should equal np.cov(X)"
xbar, A = ensemble_stats(X)          # the project's helper returns mean and anomalies
assert np.allclose(A @ A.T / 4, sample_cov(X))
print("matches np.cov and enkfnz.da.ensemble_stats")

# %% [markdown]
# ## 3. How good is the estimate?
#
# **Predict:**
# * Two variables with true correlation 0.9. With N = 10, what is the typical
#   error of the sample correlation? With N = 100?
# * Two *independent* variables. With N = 10, what is a typical sample
#   correlation? Would an EnKF then "correct" one using an observation of the other?

# %%
def corr(P):
    return P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])

sizes = [5, 10, 20, 50, 100, 500]
trials = 2000
res = {}
for rho in (0.9, 0.0):
    L = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    res[rho] = [np.std([corr(sample_cov(L @ rng.standard_normal((2, N)))) for _ in range(trials)])
                for N in sizes]

print("   N | std of sample corr (true 0.9) | std (true 0) | 1/sqrt(N-1)")
for i, N in enumerate(sizes):
    print(f"{N:4d} | {res[0.9][i]:.3f}                         | {res[0.0][i]:.3f}        | {1/np.sqrt(N-1):.3f}")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.loglog(sizes, res[0.0], "o-", label="true correlation 0")
ax.loglog(sizes, res[0.9], "s-", label="true correlation 0.9")
ax.loglog(sizes, 1 / np.sqrt(np.array(sizes) - 1), "k--", label="1/sqrt(N-1)")
ax.set_xlabel("ensemble size N")
ax.set_ylabel("std of sample correlation")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# Two lessons for the EnKF:
# * With N = 10, an unrelated variable shows |correlation| around 0.3 by
#   chance, and the filter would update it from noise. Large systems fight
#   this with **localisation** (we do not need it: our state has a handful of
#   variables).
# * Sampling error makes the estimated variance too small on average after
#   each update, so spread shrinks more than it should. The fix is
#   **inflation** (lessons 03 and 04).
#
# ## Self-check
#
# <details><summary>1. In one sentence: why can a flow observation correct soil moisture?</summary>
# Because S and Q covary: the gain for S is cov(S, Q) / (var(Q) + R). No covariance, no correction.
# </details>
#
# <details><summary>2. Which two difficulties of the classic Kalman filter does the ensemble avoid, and at what price?</summary>
# It avoids propagating P through a nonlinear model and storing P in high dimension. The price is
# sampling error: underestimated variance and spurious correlations when N is small.
# </details>
#
# **In one sentence:** *An ensemble replaces the covariance matrix with a sample estimate, which
# handles nonlinearity and high dimension at the cost of sampling error.*
