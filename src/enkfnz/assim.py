"""
Run GR4J with daily data assimilation: the filter loop (stage 3).

This module glues together the pieces from lessons 03 to 07:

    for each day t:
        1. forecast: every member takes one GR4J step with its own perturbed
           rainfall and PET  ->  prior states X, predicted flow Y = Q_t (N,)
        2. analysis: if a flow observation exists for day t, update the
           states with the EnKF or the EnSRF (da.py), using Y as the
           predicted observation
        3. clip the states back to physical ranges and count the clips

Which state variables are updated is the key design choice here:

    update="SR"   only the production store S and the routing store R
                  (what airGRdatassim's EnKF does with "Prod" and "Rout")
    update="all"  S, R *and* the unit-hydrograph buffers

The UH buffers hold water that has already left the soil but has not yet
reached the outlet. In a flood most of the water in GR4J sits there, not in
R (lesson 06, section 5: R never went far above X3 in 30 years). If the
filter may not touch the buffers, it cannot correct a flood that is already
on its way. The twin experiment in notebook 10 tests this.

Timing convention (same as `step_ensemble`): the observation Q_t is the flow
during day t. It is produced by the step from the start-of-day state, and we
update the *end-of-day* state with it. Y is therefore the flow each member
just produced, and the gain uses cov(end-of-day state, Q_t). This is the
state-augmentation trick from da.py: no observation operator H is needed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .da import enkf_stochastic, ensrf_serial, inflate_multiplicative
from .gr4j import GR4JLayout, GR4JParams, clip_states, init_state, step_ensemble
from .perturb import AR1LogNormal, obs_error_std

__all__ = ["FilterConfig", "run_filter", "hindcast"]


@dataclass(frozen=True)
class FilterConfig:
    """Settings of one filter run. Change one field at a time with
    `dataclasses.replace(cfg, method="ensrf")`, so experiments differ in
    exactly one thing.

    method : "open" (no assimilation), "enkf" (stochastic EnKF with
        perturbed observations) or "ensrf" (serial square-root filter).
    update : "SR" or "all", see the module docstring.
    n_ens : ensemble size.
    sigma_p, phi_p : rainfall multiplier, log-normal AR(1) (lesson 07).
    sigma_e, phi_e : same for PET.
    obs_a, obs_b : observation error std a + b * Q [mm/day] (perturb.py).
    inflation : multiplicative inflation of the analysis anomalies
        (1.0 = none). With perturbed forcing the spread is regenerated every
        day, so we start without inflation.
    seed : random seed; same seed -> same perturbations, so two configs
        that differ only in `method` see the same rainfall ensemble.
    relative : if True, the update acts on the fill ratios S/X1 and R/X3
        instead of S and R in mm (UH buffers stay in mm). With a single
        parameter set this is a pure rescaling and gives the same result.
        With per-member X1, X3 (a parameter ensemble) it matters: GR4J's
        outflow depends on S/X1 and R/X3, so the covariance between "how
        full" and "how much flow" is meaningful across members, whereas the
        covariance between R in mm and flow is polluted by the X3 differences.
    """

    method: str = "enkf"
    update: str = "all"
    n_ens: int = 50
    sigma_p: float = 0.3
    phi_p: float = 0.6
    sigma_e: float = 0.1
    phi_e: float = 0.9
    obs_a: float = 0.05
    obs_b: float = 0.10
    inflation: float = 1.0
    seed: int = 0
    relative: bool = False

    def but(self, **kw) -> "FilterConfig":
        """Shorthand for dataclasses.replace(self, **kw)."""
        return replace(self, **kw)


def run_filter(
    P: np.ndarray,
    E: np.ndarray,
    q_obs: np.ndarray,
    params: GR4JParams,
    cfg: FilterConfig = FilterConfig(),
    x1: np.ndarray | None = None,
    x2: np.ndarray | None = None,
    x3: np.ndarray | None = None,
    x4: np.ndarray | None = None,
    X0: np.ndarray | None = None,
    keep_states: bool = False,
) -> dict:
    """Run the forecast-analysis loop over a whole series.

    Parameters
    ----------
    P, E : (T,) daily forcing the filter believes [mm/day]. Each member
        multiplies them by its own AR(1) log-normal factors.
    q_obs : (T,) flow observations [mm/day]; NaN = no observation that day
        (the members just keep running).
    params : GR4JParams, default parameters for all members.
    cfg : FilterConfig.
    x1, x2, x3, x4 : optional (N,) per-member parameters (e.g. an IES
        posterior, one parameter set per member). With x4 the UH buffers are
        sized for the largest X4.
    X0 : optional (n_state, N) initial ensemble; default: all members at the
        default initial state (spread grows from the forcing perturbations).
    keep_states : if True, also return the analysis ensemble of every day,
        shape (T, n_state, N). Needed to start forecasts (stage 4).

    Returns
    -------
    dict with
        "Q_prior"   (T, N) flow of each member before seeing that day's
                    observation. This is the honest 1-day-ahead forecast
                    and what we verify.
        "S", "R"    (T,) ensemble means of the analysis S and R.
        "S_spread", "R_spread"  (T,) ensemble standard deviations.
        "clips"     dict of total clip counts per variable group.
        "uh_clip_mm" water added by clipping negative UH buffers to zero,
                    summed over the run, mean over members [mm]. Compare it
                    with the total flow: clipping must not be what "helps".
        "n_updates" number of days with an analysis step.
        "X_post"    (T, n_state, N), only if keep_states.
    """
    if cfg.method not in ("open", "enkf", "ensrf"):
        raise ValueError("method must be 'open', 'enkf' or 'ensrf'")
    if cfg.update not in ("SR", "all"):
        raise ValueError("update must be 'SR' or 'all'")

    P = np.asarray(P, dtype=float)
    E = np.asarray(E, dtype=float)
    q_obs = np.asarray(q_obs, dtype=float)
    T, N = P.size, cfg.n_ens
    lay = GR4JLayout.from_x4(params.x4 if x4 is None else x4)
    rows = slice(0, 2) if cfg.update == "SR" else slice(0, lay.n_state)

    X1v = np.full(N, params.x1) if x1 is None else np.asarray(x1, dtype=float)
    X3v = np.full(N, params.x3) if x3 is None else np.asarray(x3, dtype=float)

    rng = np.random.default_rng(cfg.seed)
    # Separate generators for forcing and for the filter's own random numbers
    # (perturbed observations), so that "open", "enkf" and "ensrf" runs with
    # the same seed get exactly the same rainfall ensemble.
    rng_force, rng_filter = rng.spawn(2)
    pert_p = AR1LogNormal(N, cfg.sigma_p, cfg.phi_p, rng_force)
    pert_e = AR1LogNormal(N, cfg.sigma_e, cfg.phi_e, rng_force)

    if X0 is None:
        X = init_state(params, N, x1=x1, x3=x3, x4=x4)
    else:
        X = np.array(X0, dtype=float, copy=True)
    Q_prior = np.empty((T, N))
    S_m, R_m, S_sd, R_sd = (np.empty(T) for _ in range(4))
    clips = {"S_low": 0, "S_high": 0, "R_low": 0, "UH_low": 0}
    n_updates = 0
    uh_clip_mm = 0.0
    X_post = np.empty((T, lay.n_state, N)) if keep_states else None

    for t in range(T):
        # 1. forecast step
        X, q = step_ensemble(X, P[t] * pert_p.sample(), E[t] * pert_e.sample(),
                             params, x1=x1, x3=x3, x2=x2, x4=x4)
        Q_prior[t] = q

        # 2. analysis step
        if cfg.method != "open" and np.isfinite(q_obs[t]):
            r_var = obs_error_std(q_obs[t], cfg.obs_a, cfg.obs_b) ** 2
            Xs = X[rows].copy()
            if cfg.relative:
                Xs[0] /= X1v
                Xs[1] /= X3v
            if cfg.method == "enkf":
                Xs = enkf_stochastic(Xs, q[None, :], np.array([q_obs[t]]), r_var, rng_filter)
            else:
                Xs, _ = ensrf_serial(Xs, q[None, :], np.array([q_obs[t]]), r_var)
            if cfg.inflation != 1.0:
                Xs = inflate_multiplicative(Xs, cfg.inflation)
            if cfg.relative:
                Xs[0] *= X1v
                Xs[1] *= X3v
            X[rows] = Xs
            n_updates += 1

        # 3. keep states physical, and count how often that was needed
        uh_clip_mm += float(np.sum(np.maximum(-X[2:], 0.0))) / N
        X, c = clip_states(X, params, x1=x1, x4=x4)
        for k in clips:
            clips[k] += c[k]

        S_m[t], R_m[t] = X[lay.i_s].mean(), X[lay.i_r].mean()
        S_sd[t], R_sd[t] = X[lay.i_s].std(ddof=1), X[lay.i_r].std(ddof=1)
        if keep_states:
            X_post[t] = X

    out = {"Q_prior": Q_prior, "S": S_m, "R": R_m, "S_spread": S_sd,
           "R_spread": R_sd, "clips": clips, "n_updates": n_updates,
           "uh_clip_mm": uh_clip_mm}
    if keep_states:
        out["X_post"] = X_post
    return out


def hindcast(
    X_post: np.ndarray,
    P: np.ndarray,
    E: np.ndarray,
    params: GR4JParams,
    cfg: FilterConfig = FilterConfig(),
    leads: int = 7,
    init: np.ndarray | None = None,
    x1: np.ndarray | None = None,
    x2: np.ndarray | None = None,
    x3: np.ndarray | None = None,
    x4: np.ndarray | None = None,
    seed: int = 12345,
) -> tuple[np.ndarray, np.ndarray]:
    """Forecasts of 1 to `leads` days, started from every analysis (stage 4).

    For each start day t0 in `init`, take the analysis ensemble X_post[t0]
    (end of day t0, after that day's observation was used) and run every
    member forward over days t0+1 ... t0+leads with its own perturbed
    rainfall and PET. No observations are used during the forecast.

    Rainfall: we use the *observed* rainfall of the coming days as if it were
    a perfect rainfall forecast, and keep perturbing it with the same error
    model as in the filter. This isolates what the initial states contribute.
    Real forecasts would use a (much less accurate) rainfall forecast, so
    these skills are an upper bound for operational use.

    All start days are run at once: the B start days times N members become
    B*N columns of one big ensemble, so each lead is a single vectorised
    `step_ensemble` call.

    Parameters
    ----------
    X_post : (T, n_state, N) from run_filter(..., keep_states=True).
    P, E : (T,) the same forcing series that was given to run_filter.
    params, cfg : as in run_filter (cfg gives N and the perturbation model).
    leads : forecast horizon in days.
    init : start-day indices; default every t with t + leads < T.
    x1, x2, x3, x4 : per-member parameters, same as in run_filter.
    seed : seed of the forecast perturbations.

    Returns
    -------
    F : (leads, B, N) forecast flow [mm/day]; F[L-1, b] is valid on day
        init[b] + L.
    init : (B,) the start-day indices used.
    """
    P = np.asarray(P, dtype=float)
    E = np.asarray(E, dtype=float)
    T, n, N = X_post.shape
    if init is None:
        init = np.arange(T - leads)
    init = np.asarray(init, dtype=int)
    if init.max() + leads >= T:
        raise ValueError("some start days have no forcing for the whole horizon")
    B = init.size

    # (B, n, N) -> (n, B, N) -> (n, B*N): column b*N + j is member j of start b.
    X = X_post[init].transpose(1, 0, 2).reshape(n, B * N).copy()

    def tile(v):
        return None if v is None else np.tile(np.asarray(v, dtype=float), B)

    kw = dict(x1=tile(x1), x2=tile(x2), x3=tile(x3), x4=tile(x4))
    rng = np.random.default_rng(seed)
    pert_p = AR1LogNormal(B * N, cfg.sigma_p, cfg.phi_p, rng)
    pert_e = AR1LogNormal(B * N, cfg.sigma_e, cfg.phi_e, rng)

    F = np.empty((leads, B, N))
    for L in range(1, leads + 1):
        p = np.repeat(P[init + L], N) * pert_p.sample()
        e = np.repeat(E[init + L], N) * pert_e.sample()
        X, q = step_ensemble(X, p, e, params, **kw)
        F[L - 1] = q.reshape(B, N)
    return F, init
