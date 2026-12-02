"""
Forcing perturbations and observation error models.

Why perturb forcing?
--------------------
An ensemble filter only works if the ensemble spread represents the real
forecast uncertainty. In a rainfall-runoff model the dominant source of
uncertainty is the rainfall itself (gauges and gridded products miss storms,
get totals wrong by tens of percent). So each ensemble member is driven by
its own plausible version of the rainfall:

    P_j(t) = P_obs(t) * m_j(t)

with a positive, mean-one multiplier m_j(t). Without this, all members run
the same model with the same input and quickly collapse onto each other;
the EnKF then believes the model is perfect and ignores the observations.

Why a log-normal multiplier with AR(1) memory?
    * multiplicative: errors scale with rain (no error on dry days, big error
      in storms), and P stays >= 0;
    * log-normal: m = exp(sigma * eps - sigma^2 / 2) has mean exactly 1 when
      eps ~ N(0, 1), so the ensemble is unbiased on average;
    * AR(1) in time: eps_t = phi eps_{t-1} + sqrt(1 - phi^2) eta_t. A storm
      system that is under-caught today is likely under-caught tomorrow too.
      The sqrt(1 - phi^2) factor keeps var(eps_t) = 1 for any phi.
"""

from __future__ import annotations

import numpy as np

__all__ = ["AR1LogNormal", "obs_error_std", "perturb_observation"]


class AR1LogNormal:
    """Time-correlated, mean-one, log-normal multiplicative noise for N members.

    Usage
    -----
        pert = AR1LogNormal(n_ens=50, sigma=0.3, phi=0.6, rng=rng)
        for t in range(nt):
            P_ens = P_obs[t] * pert.sample()   # (N,) one value per member

    Parameters
    ----------
    sigma : standard deviation of log(m). 0.3 means roughly +/-30% typical
        error; 0.5 to 0.6 is common for rainfall in hydrological EnKF studies.
    phi : lag-1 autocorrelation of the underlying Gaussian, 0 = white noise.
    """

    def __init__(self, n_ens: int, sigma: float, phi: float, rng: np.random.Generator):
        if not 0.0 <= phi < 1.0:
            raise ValueError("phi must be in [0, 1)")
        self.n_ens = n_ens
        self.sigma = sigma
        self.phi = phi
        self.rng = rng
        # Start from the stationary distribution N(0, 1).
        self.eps = rng.standard_normal(n_ens)

    def sample(self) -> np.ndarray:
        """Advance the AR(1) process one step and return multipliers (N,)."""
        eta = self.rng.standard_normal(self.n_ens)
        self.eps = self.phi * self.eps + np.sqrt(1.0 - self.phi**2) * eta
        return np.exp(self.sigma * self.eps - 0.5 * self.sigma**2)


def obs_error_std(q: np.ndarray | float, a: float = 0.05, b: float = 0.10) -> np.ndarray:
    """Heteroscedastic streamflow observation error: sigma = a + b * Q.

    Streamflow is not measured directly: water level is measured and turned
    into discharge with a rating curve. The relative error is roughly
    constant (b ~ 5-15%), with a small floor a for low flows. At very high
    flows the rating curve is extrapolated, and real errors can be larger
    than b * Q (pitfall 4 in the plan). Units of a follow Q (mm/day here).
    """
    return a + b * np.asarray(q, dtype=float)


def perturb_observation(
    q_true: np.ndarray, rng: np.random.Generator, a: float = 0.05, b: float = 0.10
) -> np.ndarray:
    """Create synthetic observations for a twin experiment: Q + N(0, sigma^2).

    Negative values are clipped to zero (a gauge never reports negative flow).
    """
    q_true = np.asarray(q_true, dtype=float)
    sd = obs_error_std(q_true, a, b)
    return np.maximum(q_true + sd * rng.standard_normal(q_true.shape), 0.0)
