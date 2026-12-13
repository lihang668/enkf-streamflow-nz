"""
Daily data assimilation with the PDM: the same filter loop as assim.py.

Kept separate from assim.py so that the GR4J code behind the published
results stays untouched. Everything that is not model-specific is shared:
FilterConfig, the forcing perturbations (AR(1) log-normal), the observation
error model, and the EnKF / EnSRF updates in da.py. With the same
`cfg.seed`, a PDM run sees exactly the same rainfall and PET multipliers as a
GR4J run, so the two models can be compared day by day.

Which states to update (cfg.update):
    "S1S3"  the soil store S1 and the groundwater store S3: the slowly
            changing stores, the PDM counterpart of GR4J's "SR"
    "all"   S1, both surface stores S2a and S2b, and S3

The PDM's fast water sits in the two surface stores. Unlike GR4J's
unit-hydrograph buffers they are ordinary stores, but they play the same role
in a flood: water that has already left the soil and will reach the gauge in
the next day or two. So the GR4J finding (updating the fast water hurts on
average when the model's peaks are a day early or late) may carry over.

Moore (2007) describes the alternative used in UK forecasting practice: "empirical state
correction", which shares the flow error between the surface and groundwater
stores in proportion to their flows, with gains tuned off-line. The EnKF does
the same job with gains computed from the ensemble covariances.
"""

from __future__ import annotations

import numpy as np

from .assim import FilterConfig
from .da import enkf_stochastic, ensrf_serial, inflate_multiplicative
from .pdm import N_STATE, PDMParams, clip_states, init_state, prepare_params, step_ensemble
from .perturb import AR1LogNormal, obs_error_std

__all__ = ["UPDATE_ROWS", "run_filter_pdm", "hindcast_pdm"]

UPDATE_ROWS = {"S1S3": [0, 3], "all": [0, 1, 2, 3]}


def run_filter_pdm(
    P: np.ndarray,
    E: np.ndarray,
    q_obs: np.ndarray,
    params: PDMParams,
    cfg: FilterConfig = FilterConfig(update="all"),
    X0: np.ndarray | None = None,
    keep_states: bool = False,
) -> dict:
    """Forecast-analysis loop over a whole series (PDM version of assim.run_filter).

    Parameters and returns as in `assim.run_filter`, except:
    cfg.update must be "S1S3" or "all"; the returned state means are
    "S1", "S3" (and spreads); "clip_mm" is the water created by clipping
    negative stores to zero, summed over the run, mean over members [mm].
    """
    if cfg.method not in ("open", "enkf", "ensrf"):
        raise ValueError("method must be 'open', 'enkf' or 'ensrf'")
    if cfg.update not in UPDATE_ROWS:
        raise ValueError(f"update must be one of {list(UPDATE_ROWS)}")
    if cfg.relative:
        raise ValueError("relative updates are not implemented for the PDM")

    P = np.asarray(P, dtype=float)
    E = np.asarray(E, dtype=float)
    q_obs = np.asarray(q_obs, dtype=float)
    T, N = P.size, cfg.n_ens
    rows = UPDATE_ROWS[cfg.update]

    # Same random-number layout as assim.run_filter (see the comment there).
    rng = np.random.default_rng(cfg.seed)
    rng_force, rng_filter = rng.spawn(2)
    pert_p = AR1LogNormal(N, cfg.sigma_p, cfg.phi_p, rng_force)
    pert_e = AR1LogNormal(N, cfg.sigma_e, cfg.phi_e, rng_force)

    pp = prepare_params(params, None, N)
    X = init_state(params, N) if X0 is None else np.array(X0, dtype=float, copy=True)
    Q_prior = np.empty((T, N))
    S1_m, S3_m, S1_sd, S3_sd = (np.empty(T) for _ in range(4))
    clips = {"S1_low": 0, "S1_high": 0, "S2_low": 0, "S3_low": 0}
    clip_mm = 0.0
    n_updates = 0
    X_post = np.empty((T, N_STATE, N)) if keep_states else None

    for t in range(T):
        X, q = step_ensemble(X, P[t] * pert_p.sample(), E[t] * pert_e.sample(), params, prepared=pp)
        Q_prior[t] = q

        if cfg.method != "open" and np.isfinite(q_obs[t]):
            r_var = obs_error_std(q_obs[t], cfg.obs_a, cfg.obs_b) ** 2
            Xs = X[rows].copy()
            if cfg.method == "enkf":
                Xs = enkf_stochastic(Xs, q[None, :], np.array([q_obs[t]]), r_var, rng_filter)
            else:
                Xs, _ = ensrf_serial(Xs, q[None, :], np.array([q_obs[t]]), r_var)
            if cfg.inflation != 1.0:
                Xs = inflate_multiplicative(Xs, cfg.inflation)
            X[rows] = Xs
            n_updates += 1

        X, c, added = clip_states(X, params)
        clip_mm += added / N
        for k in clips:
            clips[k] += c[k]
        S1_m[t], S3_m[t] = X[0].mean(), X[3].mean()
        S1_sd[t], S3_sd[t] = X[0].std(ddof=1), X[3].std(ddof=1)
        if keep_states:
            X_post[t] = X

    out = {"Q_prior": Q_prior, "S1": S1_m, "S3": S3_m, "S1_spread": S1_sd, "S3_spread": S3_sd,
           "clips": clips, "clip_mm": clip_mm, "n_updates": n_updates}
    if keep_states:
        out["X_post"] = X_post
    return out


def hindcast_pdm(
    X_post: np.ndarray,
    P: np.ndarray,
    E: np.ndarray,
    params: PDMParams,
    cfg: FilterConfig = FilterConfig(update="all"),
    leads: int = 7,
    init: np.ndarray | None = None,
    seed: int = 12345,
) -> tuple[np.ndarray, np.ndarray]:
    """1 to `leads` day forecasts from every analysis (PDM version of assim.hindcast).

    Same design and same perturbation layout as `assim.hindcast`: observed
    rainfall of the coming days, perturbed with the filter's error model
    ("hindcasts with observed rainfall"); all start days run at once as
    columns of one ensemble. Returns F (leads, B, N) and init (B,).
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
    X = X_post[init].transpose(1, 0, 2).reshape(n, B * N).copy()
    pp = prepare_params(params, None, B * N)

    rng = np.random.default_rng(seed)
    pert_p = AR1LogNormal(B * N, cfg.sigma_p, cfg.phi_p, rng)
    pert_e = AR1LogNormal(B * N, cfg.sigma_e, cfg.phi_e, rng)

    F = np.empty((leads, B, N))
    for L in range(1, leads + 1):
        p = np.repeat(P[init + L], N) * pert_p.sample()
        e = np.repeat(E[init + L], N) * pert_e.sample()
        X, q = step_ensemble(X, p, e, params, prepared=pp)
        F[L - 1] = q.reshape(B, N)
    return F, init
