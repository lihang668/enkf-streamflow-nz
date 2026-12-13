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

__all__ = ["DEFAULT_BOUNDS", "calibrate_gr4j", "PDM_BOUNDS", "calibrate_pdm"]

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


# ---------------------------------------------------------------------------
# PDM
# ---------------------------------------------------------------------------
# Search space for the seven free PDM parameters (time in days). Parameters
# spanning orders of magnitude are searched in log10.
PDM_BOUNDS = {
    "fc": (0.5, 2.0, False),     # rainfall factor [-]
    "cmax": (10.0, 2000.0, True),  # maximum store capacity [mm]
    "b": (0.05, 3.0, False),     # Pareto shape [-]
    "kg": (5.0, 2.0e4, True),    # drainage time constant [day] (bg = 1)
    "k1": (0.1, 30.0, True),     # surface store 1 [day]
    "k2": (0.1, 30.0, True),     # surface store 2 [day]
    "kb": (1.0e2, 1.0e8, True),  # baseflow time constant [day mm^2]
}


def _pdm_from_theta(theta: np.ndarray) -> dict:
    """Search vector(s) -> natural parameter values. theta: (7,) or (7, S)."""
    out = {}
    for row, (name, (lo, hi, log)) in zip(theta, PDM_BOUNDS.items()):
        out[name] = 10.0 ** row if log else row
    return out


def _kge_rows(q: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """KGE of each column of q (T, S) against obs (T,), skipping NaN in obs."""
    ok = np.isfinite(obs)
    q, o = q[ok], obs[ok][:, None]
    mq, mo = q.mean(0), o.mean()
    sq, so = q.std(0), o.std()
    cov = ((q - mq) * (o - mo)).mean(0)
    r = cov / np.where(sq > 0, sq * so, np.nan)
    return 1.0 - np.sqrt((r - 1.0) ** 2 + (sq / so - 1.0) ** 2 + (mq / mo - 1.0) ** 2)


def calibrate_pdm(
    P: np.ndarray,
    E: np.ndarray,
    Q_obs: np.ndarray,
    warmup: int = 365,
    seed: int = 0,
    maxiter: int = 60,
    popsize: int = 10,
):
    """Calibrate the seven free PDM parameters by maximising KGE.

    Same method, objective and warm-up as `calibrate_gr4j`. The whole DE
    population is run at once with the vectorised `pdm.step_ensemble`
    (one column per candidate), which makes the 7-parameter search about as
    fast as the 4-parameter GR4J one. Fixed: cmin = 0, be = 2, bg = 1, st = 0.

    Returns (PDMParams, best KGE).
    """
    from .pdm import PDMParams, init_state, prepare_params, simulate, step_ensemble

    P = np.asarray(P, dtype=float)
    E = np.asarray(E, dtype=float)
    Q_obs = np.asarray(Q_obs, dtype=float)
    obs = Q_obs[warmup:]
    names = list(PDM_BOUNDS)
    bounds = [(np.log10(lo), np.log10(hi)) if log else (lo, hi) for lo, hi, log in PDM_BOUNDS.values()]
    ref = PDMParams(cmax=100.0, b=0.5, kg=100.0, k1=1.0, k2=1.0, kb=1e5)

    def run_population(theta):                       # theta (7, S)
        ov = _pdm_from_theta(theta)
        S = theta.shape[1]
        X = init_state(ref, S, overrides=ov)
        pp = prepare_params(ref, ov, S)
        Q = np.empty((P.size, S))
        for t in range(P.size):
            X, Q[t] = step_ensemble(X, P[t], E[t], ref, prepared=pp)
        return Q

    def one(theta1):
        par = PDMParams(**{k: float(v) for k, v in _pdm_from_theta(theta1).items()})
        k = kge(simulate(P, E, par)[warmup:], obs)
        return 1.0 - k if np.isfinite(k) else 10.0

    def objective(theta):
        theta = np.asarray(theta, dtype=float)
        if theta.ndim == 1:
            return one(theta)
        if theta.shape[1] == 1:                      # polishing: one candidate at a time,
            return np.array([one(theta[:, 0])])      # the scalar model is faster
        k = _kge_rows(run_population(theta)[warmup:], obs)
        return np.where(np.isfinite(k), 1.0 - k, 10.0)

    res = differential_evolution(
        objective, bounds, seed=seed, maxiter=maxiter, popsize=popsize,
        tol=1e-6, polish=True, updating="deferred", vectorized=True,
    )
    best = PDMParams(**{k: float(v) for k, v in _pdm_from_theta(res.x).items()})
    return best, float(1.0 - res.fun)
