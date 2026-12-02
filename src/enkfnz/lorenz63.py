"""
Lorenz-63: the classic toy model for learning data assimilation.

Why this model?
---------------
Three variables (x, y, z), chaotic: two runs that start 1e-6 apart diverge
completely within a few model time units. Without observations, any forecast
eventually loses track of the truth. With observations of only x, a good
filter can still track y and z, because the ensemble learns the
*covariance* between x and the other variables. That is the core idea of
the EnKF in one picture.

Equations (Lorenz 1963), standard parameters sigma = 10, rho = 28, beta = 8/3:

    dx/dt = sigma (y - x)
    dy/dt = x (rho - z) - y
    dz/dt = x y - beta z

We integrate with 4th-order Runge-Kutta (RK4), time step dt = 0.01.

All functions accept a single state (3,) or an ensemble (3, N): numpy
broadcasting does the rest, so the same code advances one member or a
hundred.
"""

from __future__ import annotations

import numpy as np

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0

__all__ = ["rhs", "rk4_step", "forecast", "make_truth_and_obs"]


def rhs(X: np.ndarray) -> np.ndarray:
    """Time derivative dX/dt. X is (3,) or (3, N)."""
    x, y, z = X[0], X[1], X[2]
    return np.array([SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z])


def rk4_step(X: np.ndarray, dt: float) -> np.ndarray:
    """One RK4 step: four slope evaluations, weighted average.

    k1 = f(X)
    k2 = f(X + dt/2 k1)
    k3 = f(X + dt/2 k2)
    k4 = f(X + dt k3)
    X_new = X + dt/6 (k1 + 2 k2 + 2 k3 + k4)
    """
    k1 = rhs(X)
    k2 = rhs(X + 0.5 * dt * k1)
    k3 = rhs(X + 0.5 * dt * k2)
    k4 = rhs(X + dt * k3)
    return X + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def forecast(X: np.ndarray, n_steps: int, dt: float = 0.01) -> np.ndarray:
    """Advance X (single state or ensemble) by n_steps RK4 steps."""
    for _ in range(n_steps):
        X = rk4_step(X, dt)
    return X


def make_truth_and_obs(
    n_cycles: int,
    steps_per_cycle: int = 25,
    dt: float = 0.01,
    obs_std: float = 2.0,
    obs_index: tuple[int, ...] = (0,),
    seed: int = 0,
    spinup_steps: int = 2000,
) -> dict:
    """Create a 'nature run' (the truth) and noisy observations of it.

    This is a twin experiment (OSSE): we generate the truth ourselves, so we
    can measure the filter's error exactly, something impossible with real
    data.

    Parameters
    ----------
    n_cycles : number of assimilation cycles.
    steps_per_cycle : model steps between observations (25 x 0.01 = 0.25
        time units, a fairly hard setting where errors grow noticeably).
    obs_std : standard deviation of observation noise.
    obs_index : which variables are observed; (0,) means only x.
    spinup_steps : steps run before recording, so the truth is on the attractor.

    Returns
    -------
    dict with
        "truth" : (n_cycles, 3) true state at each observation time
        "obs"   : (n_cycles, m) observations
        "H_index", "obs_std", "dt", "steps_per_cycle"
    """
    rng = np.random.default_rng(seed)
    x = np.array([1.0, 1.0, 1.0])
    x = forecast(x, spinup_steps, dt)

    truth = np.empty((n_cycles, 3))
    for k in range(n_cycles):
        x = forecast(x, steps_per_cycle, dt)
        truth[k] = x
    idx = np.array(obs_index)
    obs = truth[:, idx] + obs_std * rng.standard_normal((n_cycles, idx.size))
    return {
        "truth": truth,
        "obs": obs,
        "H_index": idx,
        "obs_std": obs_std,
        "dt": dt,
        "steps_per_cycle": steps_per_cycle,
    }
