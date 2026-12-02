"""
Forecast verification: deterministic and probabilistic scores.

Conventions
-----------
    obs : (T,)    observed values, NaN where missing (NaNs are skipped)
    sim : (T,)    a single deterministic series (e.g. ensemble mean)
    ens : (T, N)  an ensemble forecast, one row per time, one column per member

Deterministic scores (one simulated series vs observations)
    nse, log_nse, kge

Probabilistic scores (an ensemble vs observations)
    crps_ensemble   continuous ranked probability score, per time step
    skill_score     generic 1 - score / reference_score (e.g. CRPSS)
    rank_histogram  is the ensemble spread right?
    brier_score     probability forecast of a yes/no event (Q > threshold)
    reliability_curve  when we say 30%, does it happen 30% of the time?
    spread_error    mean spread vs RMSE of the mean
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "nse",
    "log_nse",
    "kge",
    "crps_ensemble",
    "skill_score",
    "rank_histogram",
    "brier_score",
    "reliability_curve",
    "spread_error",
]


def _valid(obs, *others):
    """Mask out time steps where the observation (or any input) is NaN."""
    obs = np.asarray(obs, dtype=float)
    m = np.isfinite(obs)
    for o in others:
        o = np.asarray(o, dtype=float)
        m &= np.all(np.isfinite(o.reshape(o.shape[0], -1)), axis=1)
    return m


# ---------------------------------------------------------------------------
# Deterministic
# ---------------------------------------------------------------------------
def nse(sim, obs) -> float:
    """Nash-Sutcliffe efficiency: 1 - sum (sim - obs)^2 / sum (obs - mean(obs))^2.

    1 is perfect; 0 means "no better than always predicting the observed
    mean"; negative is worse than that. Dominated by high flows because errors
    are squared.
    """
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    m = _valid(obs, sim)
    s, o = sim[m], obs[m]
    return float(1.0 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))


def log_nse(sim, obs, eps: float | None = None) -> float:
    """NSE on log-transformed flows: emphasises low flows.

    eps avoids log(0); default is 1% of the mean observed flow, a common
    choice (Pushpalatha et al. 2012 discuss options).
    """
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    m = _valid(obs, sim)
    if eps is None:
        eps = 0.01 * np.nanmean(obs[m])
    return nse(np.log(sim[m] + eps), np.log(obs[m] + eps))


def kge(sim, obs, return_components: bool = False):
    """Kling-Gupta efficiency (Gupta et al. 2009).

        KGE = 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2)

        r     = correlation(sim, obs)          timing / shape
        alpha = std(sim) / std(obs)            variability
        beta  = mean(sim) / mean(obs)          bias (water balance)

    Splitting the score into three parts tells you *why* a model is off.
    KGE > -0.41 is better than the mean-flow benchmark (Knoben et al. 2019).
    """
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    m = _valid(obs, sim)
    s, o = sim[m], obs[m]
    r = np.corrcoef(s, o)[0, 1]
    alpha = s.std() / o.std()
    beta = s.mean() / o.mean()
    val = 1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    if return_components:
        return float(val), {"r": float(r), "alpha": float(alpha), "beta": float(beta)}
    return float(val)


# ---------------------------------------------------------------------------
# Probabilistic
# ---------------------------------------------------------------------------
def crps_ensemble(ens, obs, fair: bool = False) -> np.ndarray:
    """CRPS of an ensemble forecast at each time step, shape (T,).

    Definition: the integrated squared difference between the forecast CDF
    and the observation's step-function CDF,
        CRPS = integral (F(x) - 1{x >= y})^2 dx.
    For an ensemble (empirical CDF) this equals (Gneiting and Raftery 2007)

        CRPS = mean_i |x_i - y|  -  1/(2 N^2) sum_i sum_j |x_i - x_j|
               \\_ accuracy _/       \\_ reward for honest spread _/

    It has the units of the variable, lower is better, and for a single
    member it reduces to the absolute error, so it generalises the MAE.

    fair=True uses 1/(2 N (N-1)) in the second term (Ferro 2014). That version
    does not penalise small ensembles, useful when comparing N = 20 with N = 100.

    The double sum is O(N^2); we use the sorted-ensemble identity
        sum_i sum_j |x_i - x_j| = 2 sum_i (2i - N - 1) x_(i),  i = 1..N
    which is O(N log N).
    """
    ens = np.asarray(ens, dtype=float)
    obs = np.asarray(obs, dtype=float)
    if ens.ndim == 1:
        ens = ens[None, :]
        obs = np.atleast_1d(obs)
    T, N = ens.shape
    term1 = np.mean(np.abs(ens - obs[:, None]), axis=1)
    xs = np.sort(ens, axis=1)
    w = 2 * np.arange(1, N + 1) - N - 1  # (2i - N - 1)
    pair_sum = 2.0 * xs @ w  # sum_i sum_j |x_i - x_j|, per time step
    denom = 2.0 * N * (N - 1) if fair else 2.0 * N**2
    crps = term1 - pair_sum / denom
    crps[~np.isfinite(obs)] = np.nan
    return crps


def skill_score(score, score_ref) -> float:
    """Generic skill score, 1 - mean(score) / mean(score_ref).

    1 = perfect, 0 = same as the reference, negative = worse. With CRPS this
    is the CRPSS. References in this project: open-loop ensemble (no DA) and
    persistence (tomorrow = today).
    """
    return float(1.0 - np.nanmean(score) / np.nanmean(score_ref))


def rank_histogram(ens, obs, rng: np.random.Generator | None = None) -> np.ndarray:
    """Counts of the observation's rank among the N members (N + 1 bins).

    Flat histogram: spread is consistent with errors.
    U-shape: obs often outside the ensemble -> spread too small (overconfident).
    Dome: obs rarely at the edges -> spread too large.
    Sloped: bias.
    Ties (e.g. many members at exactly 0 flow) are broken at random.
    """
    ens = np.asarray(ens, dtype=float)
    obs = np.asarray(obs, dtype=float)
    rng = np.random.default_rng(0) if rng is None else rng
    m = _valid(obs, ens)
    ens, obs = ens[m], obs[m]
    N = ens.shape[1]
    below = np.sum(ens < obs[:, None], axis=1)
    ties = np.sum(ens == obs[:, None], axis=1)
    ranks = below + np.array([rng.integers(0, t + 1) for t in ties])
    return np.bincount(ranks, minlength=N + 1)


def brier_score(ens, obs, threshold: float) -> float:
    """Brier score for the event 'value > threshold'.

    The forecast probability is the fraction of members above the threshold:
        p_t = (1/N) #{x_i > threshold},   o_t = 1 if obs > threshold else 0
        BS  = mean_t (p_t - o_t)^2         0 = perfect, lower is better
    """
    ens = np.asarray(ens, dtype=float)
    obs = np.asarray(obs, dtype=float)
    m = _valid(obs, ens)
    p = np.mean(ens[m] > threshold, axis=1)
    o = (obs[m] > threshold).astype(float)
    return float(np.mean((p - o) ** 2))


def reliability_curve(ens, obs, threshold: float, n_bins: int = 10):
    """Data for a reliability diagram for the event 'value > threshold'.

    Group time steps by forecast probability; in each group compare the mean
    forecast probability with the observed frequency. A reliable forecast
    lies on the diagonal. Also returns counts (sharpness: how often each
    probability is issued). Bins with no forecasts give NaN.
    """
    ens = np.asarray(ens, dtype=float)
    obs = np.asarray(obs, dtype=float)
    m = _valid(obs, ens)
    p = np.mean(ens[m] > threshold, axis=1)
    o = (obs[m] > threshold).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    p_mean = np.full(n_bins, np.nan)
    o_freq = np.full(n_bins, np.nan)
    count = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        sel = idx == b
        count[b] = sel.sum()
        if count[b]:
            p_mean[b] = p[sel].mean()
            o_freq[b] = o[sel].mean()
    return {"p_mean": p_mean, "o_freq": o_freq, "count": count, "edges": edges}


def spread_error(ens, obs) -> dict:
    """Mean ensemble spread vs RMSE of the ensemble mean.

    For a statistically consistent ensemble of size N:
        RMSE(mean) ~ sqrt((N + 1) / N) * mean spread
    The returned ratio uses that correction, so 1 means consistent,
    < 1 overconfident, > 1 underconfident.
    """
    ens = np.asarray(ens, dtype=float)
    obs = np.asarray(obs, dtype=float)
    m = _valid(obs, ens)
    ens, obs = ens[m], obs[m]
    N = ens.shape[1]
    rmse = np.sqrt(np.mean((ens.mean(axis=1) - obs) ** 2))
    spr = np.sqrt(np.mean(ens.var(axis=1, ddof=1)))
    return {"rmse": float(rmse), "spread": float(spr),
            "ratio": float(np.sqrt((N + 1) / N) * spr / rmse)}
