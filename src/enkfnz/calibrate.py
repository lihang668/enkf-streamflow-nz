"""
GR4J calibration by maximising KGE.

Calibration means: find the parameter set (X1, X2, X3, X4) for which the
simulated flow best matches observations over a calibration period. This is
separate from data assimilation: calibration fixes the *parameters* once,
the EnKF then corrects the *states* every day.

Method: scipy's differential evolution, a population-based global optimiser.
GR4J's objective surface has several local optima (X2 and X3 trade off), so
a local method started from a poor guess can get stuck. DE needs only
bounds, no gradient, and with ~4 parameters it converges in a few thousand
model runs (tens of seconds with the scalar `simulate`).

Warm-up: the stores start from an arbitrary level, so the first year of
simulation is discarded before computing the score.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import differential_evolution

from .gr4j import GR4JParams, simulate
from .verify import kge

__all__ = ["DEFAULT_BOUNDS", "calibrate_gr4j"]

# Wide but physically sensible ranges, similar to those used in airGR studies.
DEFAULT_BOUNDS = [
    (10.0, 2500.0),  # X1 production store capacity [mm]
    (-10.0, 5.0),    # X2 exchange coefficient [mm/day]
    (5.0, 600.0),    # X3 routing store capacity [mm]
    (0.5, 6.0),      # X4 unit hydrograph time base [day]
]


def calibrate_gr4j(
    P: np.ndarray,
    E: np.ndarray,
    Q_obs: np.ndarray,
    warmup: int = 365,
    bounds=DEFAULT_BOUNDS,
    seed: int = 0,
    maxiter: int = 200,
    popsize: int = 15,
) -> tuple[GR4JParams, float]:
    """Return (best parameters, best KGE).

    P, E, Q_obs : daily series [mm/day] covering warm-up + calibration period.
    Q_obs may contain NaN (missing days are skipped in the score).
    """
    Q_obs = np.asarray(Q_obs, dtype=float)

    def objective(theta):
        q = simulate(P, E, GR4JParams.from_array(theta))
        score = kge(q[warmup:], Q_obs[warmup:])
        # DE minimises, so return 1 - KGE (0 is perfect). Guard against NaN
        # (e.g. a parameter set that gives zero flow everywhere).
        return 1.0 - score if np.isfinite(score) else 10.0

    res = differential_evolution(
        objective, bounds, seed=seed, maxiter=maxiter, popsize=popsize,
        tol=1e-6, polish=True, updating="deferred", workers=1,
    )
    return GR4JParams.from_array(res.x), float(1.0 - res.fun)
