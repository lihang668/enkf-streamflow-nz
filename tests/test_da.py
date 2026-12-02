"""Tests for the EnKF and EnSRF on a linear-Gaussian problem with a known answer.

For a linear observation y = H x + e, e ~ N(0, R), and a Gaussian prior with
mean mu and covariance P, the exact posterior is

    K      = P H^T (H P H^T + R)^-1
    mu_a   = mu + K (y - H mu)
    P_a    = (I - K H) P

The filters only see a sample of the prior, so we compare against the Kalman
formulas computed from the *sample* mean and covariance of that same prior.
"""

import numpy as np

from enkfnz.da import (enkf_stochastic, ensemble_stats, ensrf_serial,
                       inflate_multiplicative, rtps)


def _setup(n=3, m=2, N=40, seed=0):
    rng = np.random.default_rng(seed)
    L = rng.standard_normal((n, n))
    P_true = L @ L.T + n * np.eye(n)
    X = rng.multivariate_normal(np.zeros(n), P_true, size=N).T  # (n, N)
    H = rng.standard_normal((m, n))
    r = np.array([0.5, 1.5])[:m]
    y = rng.standard_normal(m)
    return X, H, r, y, rng


def _kalman_from_sample(X, H, r, y):
    mu, A = ensemble_stats(X)
    N = X.shape[1]
    P = A @ A.T / (N - 1)
    S = H @ P @ H.T + np.diag(r)
    K = P @ H.T @ np.linalg.inv(S)
    return mu + K @ (y - H @ mu), (np.eye(len(mu)) - K @ H) @ P


def test_ensrf_matches_kalman_exactly():
    """Square-root filter: mean and covariance equal the Kalman values exactly
    (to round-off) for ANY ensemble size, because nothing is random."""
    X, H, r, y, _ = _setup()
    Xa, _ = ensrf_serial(X, H @ X, y, r)
    mu_k, Pa_k = _kalman_from_sample(X, H, r, y)
    mu_a, Aa = ensemble_stats(Xa)
    np.testing.assert_allclose(mu_a, mu_k, atol=1e-10)
    np.testing.assert_allclose(Aa @ Aa.T / (X.shape[1] - 1), Pa_k, atol=1e-10)


def test_stochastic_enkf_mean_exact_cov_approx():
    """Stochastic EnKF: with mean-removed perturbations the analysis mean is
    exact; the covariance is right only on average (sampling noise)."""
    X, H, r, y, rng = _setup(N=4000)
    Xa = enkf_stochastic(X, H @ X, y, r, rng)
    mu_k, Pa_k = _kalman_from_sample(X, H, r, y)
    mu_a, Aa = ensemble_stats(Xa)
    np.testing.assert_allclose(mu_a, mu_k, atol=1e-10)
    Pa = Aa @ Aa.T / (X.shape[1] - 1)
    assert np.max(np.abs(Pa - Pa_k)) / np.max(np.abs(Pa_k)) < 0.1


def test_inflation_preserves_mean_scales_spread():
    X, *_ = _setup()
    Xi = inflate_multiplicative(X, 1.2)
    np.testing.assert_allclose(Xi.mean(1), X.mean(1))
    np.testing.assert_allclose(Xi.std(1), 1.2 * X.std(1))


def test_rtps_limits():
    X, H, r, y, _ = _setup()
    Xa, _ = ensrf_serial(X, H @ X, y, r)
    np.testing.assert_allclose(rtps(X, Xa, 0.0), Xa)
    np.testing.assert_allclose(rtps(X, Xa, 1.0).std(1, ddof=1), X.std(1, ddof=1))
