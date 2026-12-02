"""
Ensemble data assimilation: stochastic EnKF, serial EnSRF, and inflation.

How this module is organised
----------------------------
Every function works on an *ensemble matrix* with one column per member:

    X : array of shape (n, N)
        n = number of state variables, N = ensemble size.
        X[:, j] is member j. X[i, :] is the ensemble of state variable i.

This is the same convention as most textbooks (Evensen; Katzfuss et al. 2016),
so the code reads like the equations in the guide:

    x_mean = mean over columns              (n,)
    A      = X - x_mean[:, None]            anomalies, (n, N)
    P      = A @ A.T / (N - 1)              sample covariance, (n, n)

Observations
------------
Instead of passing an observation operator H, every update takes the
*predicted observations* of each member:

    Y : array of shape (m, N)
        Y[:, j] = h(X[:, j]), what member j "thinks" the observations are.

Why? In GR4J the observed variable (streamflow Q) is not one of the stored
state variables. It is produced *during* the model step from the routing store
and the unit hydrographs. So the natural thing is: the model returns Q for each
member, and we feed that ensemble of Q into the update. Mathematically this is
the classic "state augmentation" trick:

    z = [x; h(x)]   and   H_z = [0  I]   (a linear selector)

and the Kalman gain only needs two covariances that we can estimate from the
ensemble without ever forming H:

    C_xy = cov(X, Y) = A @ B.T / (N - 1)      (n, m)    B = anomalies of Y
    C_yy = cov(Y, Y) = B @ B.T / (N - 1)      (m, m)
    K    = C_xy @ inv(C_yy + R)               (n, m)

When h is linear (Y = H X) this is exactly the textbook K = P H^T (H P H^T + R)^-1,
because C_xy = P H^T and C_yy = H P H^T.

What lives where
----------------
    ensemble_stats        mean and anomalies
    enkf_stochastic       EnKF with perturbed observations (Burgers et al. 1998)
    ensrf_serial          square-root filter, one scalar obs at a time
                          (Whitaker and Hamill 2002), no random numbers
    inflate_multiplicative, inflate_additive, rtps
                          ways to fight spread collapse
    rmse, spread          diagnostics: is spread ~ error?
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "ensemble_stats",
    "enkf_stochastic",
    "ensrf_serial",
    "inflate_multiplicative",
    "inflate_additive",
    "rtps",
    "rmse",
    "spread",
]


# ---------------------------------------------------------------------------
# Basic ensemble statistics
# ---------------------------------------------------------------------------
def ensemble_stats(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the ensemble mean (n,) and anomaly matrix A (n, N).

    The anomaly matrix holds each member's departure from the mean. All
    covariances in the EnKF are built from it, e.g. P = A A^T / (N - 1).
    We never form P explicitly for big n, but here n is tiny so it is fine to
    think of it that way.
    """
    X = np.asarray(X, dtype=float)
    x_mean = X.mean(axis=1)
    A = X - x_mean[:, None]
    return x_mean, A


# ---------------------------------------------------------------------------
# Stochastic EnKF (perturbed observations)
# ---------------------------------------------------------------------------
def enkf_stochastic(
    X: np.ndarray,
    Y: np.ndarray,
    y_obs: np.ndarray,
    R: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Stochastic ensemble Kalman filter analysis step.

    Parameters
    ----------
    X : (n, N) forecast (prior) ensemble of states.
    Y : (m, N) predicted observations for each member, Y[:, j] = h(X[:, j]).
    y_obs : (m,) the actual observation vector.
    R : (m, m) observation error covariance, or (m,) diagonal variances,
        or a scalar for a single observation.
    rng : numpy random Generator (pass one in so results are reproducible).

    Returns
    -------
    Xa : (n, N) analysis (posterior) ensemble.

    How it works
    ------------
    1. Estimate C_xy and C_yy from the ensemble (see module docstring).
    2. Gain K = C_xy (C_yy + R)^-1.
    3. Give every member its *own* noisy copy of the observation,
           y_j = y_obs + eps_j,   eps_j ~ N(0, R),
       and update each member with the ordinary Kalman formula
           x_j^a = x_j^f + K (y_j - Y[:, j]).

    Why perturb the observations? If every member used the same y_obs, the
    analysis spread would be too small: the analysis covariance would be
    (I - KH) P (I - KH)^T instead of the correct (I - KH) P. The random eps_j
    add back the missing K R K^T term *on average*. The price is sampling noise,
    which is what the square-root filter below avoids.
    """
    X = np.asarray(X, dtype=float)
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    y_obs = np.atleast_1d(np.asarray(y_obs, dtype=float))
    m, N = Y.shape
    R = _as_cov_matrix(R, m)

    # Anomalies of states and of predicted observations.
    _, A = ensemble_stats(X)
    _, B = ensemble_stats(Y)

    # Sample covariances. Division by N - 1 gives the unbiased estimator.
    C_xy = A @ B.T / (N - 1)  # (n, m)
    C_yy = B @ B.T / (N - 1)  # (m, m)

    # Kalman gain. We solve a linear system instead of inverting:
    #   K (C_yy + R) = C_xy   <=>   (C_yy + R)^T K^T = C_xy^T
    # (C_yy + R) is symmetric, so the transpose does not matter.
    S = C_yy + R
    K = np.linalg.solve(S, C_xy.T).T  # (n, m)

    # Perturbed observations: one noisy copy of y_obs per member, drawn from
    # N(0, R). Cholesky factor L gives eps = L z with z ~ N(0, I).
    L = np.linalg.cholesky(R)
    eps = L @ rng.standard_normal((m, N))
    # Optional but common: remove the sample mean of eps so that the ensemble
    # mean is updated exactly as in the Kalman filter. This reduces noise.
    eps -= eps.mean(axis=1, keepdims=True)
    Y_obs_pert = y_obs[:, None] + eps  # (m, N)

    # Innovation of each member, then the update. Broadcasting does all members
    # at once: K (n, m) @ D (m, N) -> (n, N).
    D = Y_obs_pert - Y
    return X + K @ D


# ---------------------------------------------------------------------------
# Serial ensemble square-root filter (EnSRF)
# ---------------------------------------------------------------------------
def ensrf_serial(
    X: np.ndarray,
    Y: np.ndarray,
    y_obs: np.ndarray,
    r_var: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Serial EnSRF (Whitaker and Hamill 2002) for uncorrelated observations.

    Parameters
    ----------
    X : (n, N) prior ensemble.
    Y : (m, N) predicted observations.
    y_obs : (m,) observations.
    r_var : (m,) observation error variances (R must be diagonal), or scalar.

    Returns
    -------
    Xa : (n, N) analysis ensemble.
    Ya : (m, N) updated predicted observations (handy for diagnostics).

    How it works
    ------------
    If R is diagonal, assimilating m observations together gives the same
    answer as assimilating them one at a time, each time using the result of
    the previous one as the new prior. With a single *scalar* observation
    everything becomes scalar algebra, no matrix inverse at all.

    For one observation y with error variance r and ensemble predictions
    Y_j (row vector of length N):

        ybar  = mean(Y_j)              b = Y_j - ybar     (anomalies, length N)
        s2    = var(Y_j)               prior variance of the predicted obs
        c     = A b^T / (N - 1)        cov(state, predicted obs), length n
        K     = c / (s2 + r)           Kalman gain, length n

    Mean update, the usual Kalman formula:
        xbar_a = xbar + K (y - ybar)

    Anomaly update, *deterministic* (no perturbed obs):
        A_a = A - alpha K b
        alpha = 1 / (1 + sqrt(r / (s2 + r)))

    The factor alpha is chosen so that the analysis covariance is exactly
    (I - K H) P, the correct Kalman value. Check it yourself in the guide:
    with alpha = 1 you get the "same obs for everyone" filter whose spread is
    too small; alpha < 1 shrinks the anomalies less.

    Because Y is treated as part of an augmented state z = [x; y], we also
    update the remaining rows of Y with the same formula. That way, when we
    move to observation k + 1, its predicted values already reflect the
    information from observation k.
    """
    X = np.array(X, dtype=float, copy=True)
    Y = np.array(np.atleast_2d(Y), dtype=float, copy=True)
    y_obs = np.atleast_1d(np.asarray(y_obs, dtype=float))
    m, N = Y.shape
    r_var = np.broadcast_to(np.asarray(r_var, dtype=float), (m,))

    # Stack state and predicted obs into one augmented ensemble Z (n + m, N).
    n = X.shape[0]
    Z = np.vstack([X, Y])

    for k in range(m):
        z_mean, Az = ensemble_stats(Z)
        y_k = Z[n + k, :]  # predicted values of observation k, length N
        ybar = y_k.mean()
        b = y_k - ybar  # anomalies of predicted obs k
        s2 = b @ b / (N - 1)  # its ensemble variance
        r = r_var[k]

        # Covariance between every augmented variable and predicted obs k.
        c = Az @ b / (N - 1)  # (n + m,)
        K = c / (s2 + r)

        # Mean update (Kalman).
        z_mean_a = z_mean + K * (y_obs[k] - ybar)
        # Anomaly update (square root, no random numbers).
        alpha = 1.0 / (1.0 + np.sqrt(r / (s2 + r)))
        Az_a = Az - alpha * np.outer(K, b)

        Z = z_mean_a[:, None] + Az_a

    return Z[:n, :], Z[n:, :]


# ---------------------------------------------------------------------------
# Inflation: counteracting spread collapse
# ---------------------------------------------------------------------------
def inflate_multiplicative(X: np.ndarray, factor: float) -> np.ndarray:
    """Multiplicative inflation: stretch anomalies about the mean.

        x_j <- xbar + lambda (x_j - xbar),   lambda >= 1

    The covariance is multiplied by lambda^2. Usually applied to the forecast
    ensemble just before the analysis. Typical lambda for small ensembles:
    1.01 to 1.1. It compensates for sampling error (small N underestimates
    variance after each update) and for model error that the ensemble does not
    represent.
    """
    x_mean, A = ensemble_stats(X)
    return x_mean[:, None] + factor * A


def inflate_additive(
    X: np.ndarray, std: np.ndarray | float, rng: np.random.Generator
) -> np.ndarray:
    """Additive inflation: add independent noise N(0, std^2) to every member.

    This is a crude stand-in for model error. Unlike multiplicative inflation
    it can create spread in directions where the ensemble has none (for
    example a store that collapsed to the same value in every member).
    `std` can be a scalar or an (n,) vector of per-variable standard deviations.
    """
    X = np.asarray(X, dtype=float)
    std = np.broadcast_to(np.asarray(std, dtype=float), (X.shape[0],))
    noise = std[:, None] * rng.standard_normal(X.shape)
    noise -= noise.mean(axis=1, keepdims=True)  # keep the mean unchanged
    return X + noise


def rtps(Xf: np.ndarray, Xa: np.ndarray, alpha: float) -> np.ndarray:
    """Relaxation to prior spread (Whitaker and Hamill 2012).

    After the analysis, rescale the analysis anomalies so that each variable's
    spread moves a fraction alpha back towards its forecast spread:

        sigma_target = (1 - alpha) sigma_a + alpha sigma_f

    alpha = 0: no change. alpha = 1: analysis spread equals forecast spread.
    Useful when observations are dense and the analysis over-shrinks spread.
    Included for completeness; in our scalar-observation problem plain
    multiplicative inflation is usually enough.
    """
    _, Af = ensemble_stats(Xf)
    xa_mean, Aa = ensemble_stats(Xa)
    sf = Af.std(axis=1, ddof=1)
    sa = Aa.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(sa > 0, ((1 - alpha) * sa + alpha * sf) / sa, 1.0)
    return xa_mean[:, None] + scale[:, None] * Aa


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def rmse(x_est: np.ndarray, x_true: np.ndarray) -> float:
    """Root mean square error of an estimate (e.g. the ensemble mean)."""
    d = np.asarray(x_est, dtype=float) - np.asarray(x_true, dtype=float)
    return float(np.sqrt(np.mean(d**2)))


def spread(X: np.ndarray) -> float:
    """Ensemble spread: sqrt of the mean ensemble variance over variables.

    In a well-calibrated filter, time-averaged spread ~ time-averaged RMSE of
    the ensemble mean (more precisely, sqrt((N+1)/N) * spread ~ RMSE). Spread
    much smaller than RMSE means overconfidence (collapse); much larger means
    underconfidence.
    """
    X = np.asarray(X, dtype=float)
    return float(np.sqrt(np.mean(X.var(axis=1, ddof=1))))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _as_cov_matrix(R, m: int) -> np.ndarray:
    """Turn a scalar, a vector of variances, or a matrix into an (m, m) matrix."""
    R = np.asarray(R, dtype=float)
    if R.ndim == 0:
        return np.eye(m) * float(R)
    if R.ndim == 1:
        return np.diag(R)
    return R
