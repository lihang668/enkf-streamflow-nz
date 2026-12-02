"""Tests for the filter loop (enkfnz.assim), on a short synthetic twin."""

import numpy as np
import pytest

from enkfnz.assim import FilterConfig, run_filter
from enkfnz.gr4j import GR4JParams, simulate
from enkfnz.perturb import AR1LogNormal, perturb_observation

PAR = GR4JParams(x1=73.0, x2=1.129, x3=34.1, x4=1.235)


@pytest.fixture(scope="module")
def twin():
    rng = np.random.default_rng(3)
    nt = 900
    P_obs = rng.gamma(0.35, 10.0, nt)
    E_obs = 2.5 + 1.5 * np.sin(2 * np.pi * np.arange(nt) / 365.0)
    tp = AR1LogNormal(1, 0.3, 0.6, rng)
    P_true = P_obs * np.array([tp.sample()[0] for _ in range(nt)])
    Q_true = simulate(P_true, E_obs, PAR)
    y = perturb_observation(Q_true, rng)
    return P_obs, E_obs, Q_true, y


def _rmse(out, q, start=365):
    return np.sqrt(np.mean((out["Q_prior"][start:].mean(1) - q[start:]) ** 2))


def test_open_loop_makes_no_updates(twin):
    P, E, _, y = twin
    out = run_filter(P, E, y, PAR, FilterConfig(method="open", n_ens=20))
    assert out["n_updates"] == 0 and out["uh_clip_mm"] == 0.0


def test_same_seed_same_forcing_across_methods(twin):
    # Before the first observation is used, open and enkf must be identical.
    P, E, _, y = twin
    y_late = y.copy()
    y_late[:50] = np.nan
    a = run_filter(P, E, y_late, PAR, FilterConfig(method="open", n_ens=20, seed=4))
    b = run_filter(P, E, y_late, PAR, FilterConfig(method="enkf", n_ens=20, seed=4))
    np.testing.assert_array_equal(a["Q_prior"][:51], b["Q_prior"][:51])
    assert not np.array_equal(a["Q_prior"][51:], b["Q_prior"][51:])


def test_filter_beats_open_loop_and_full_update_beats_SR(twin):
    P, E, q, y = twin
    base = FilterConfig(n_ens=40, seed=2)
    r_open = _rmse(run_filter(P, E, y, PAR, base.but(method="open")), q)
    r_sr = _rmse(run_filter(P, E, y, PAR, base.but(update="SR")), q)
    r_all = _rmse(run_filter(P, E, y, PAR, base), q)
    r_srf = _rmse(run_filter(P, E, y, PAR, base.but(method="ensrf")), q)
    assert r_all < r_sr < r_open
    assert abs(r_srf - r_all) < 0.1 * r_all


def test_keep_states_shape_and_bad_config(twin):
    P, E, _, y = twin
    out = run_filter(P[:30], E[:30], y[:30], PAR, FilterConfig(n_ens=10), keep_states=True)
    assert out["X_post"].shape == (30, 7, 10)
    with pytest.raises(ValueError):
        run_filter(P[:5], E[:5], y[:5], PAR, FilterConfig(method="pf"))


def test_relative_update_is_pure_rescaling_with_shared_params(twin):
    P, E, _, y = twin
    a = run_filter(P, E, y, PAR, FilterConfig(n_ens=20, seed=3))
    b = run_filter(P, E, y, PAR, FilterConfig(n_ens=20, seed=3, relative=True))
    np.testing.assert_allclose(a["Q_prior"], b["Q_prior"], rtol=1e-9, atol=1e-9)


def test_hindcast_equals_continued_simulation_without_noise(twin):
    # Zero forcing noise, open loop: a forecast from day t0 must equal the
    # same model simply continuing past t0.
    from enkfnz.assim import hindcast
    P, E, _, y = twin
    cfg = FilterConfig(method="open", n_ens=3, sigma_p=0.0, sigma_e=0.0)
    out = run_filter(P, E, y, PAR, cfg, keep_states=True)
    F, init = hindcast(out["X_post"], P, E, PAR, cfg, leads=5, init=np.array([400, 600]))
    q = simulate(P, E, PAR)
    for b, t0 in enumerate(init):
        for L in range(1, 6):
            np.testing.assert_allclose(F[L - 1, b], q[t0 + L], atol=1e-10)


def test_hindcast_per_member_params_shapes(twin):
    from enkfnz.assim import hindcast
    P, E, _, y = twin
    rng = np.random.default_rng(1)
    kw = dict(x1=rng.uniform(60, 90, 8), x3=rng.uniform(25, 45, 8), x4=rng.uniform(1.1, 1.7, 8))
    cfg = FilterConfig(n_ens=8, relative=True)
    out = run_filter(P[:200], E[:200], y[:200], PAR, cfg, keep_states=True, **kw)
    F, init = hindcast(out["X_post"], P[:200], E[:200], PAR, cfg, leads=7, **kw)
    assert F.shape == (7, 193, 8) and np.all(np.isfinite(F)) and np.all(F >= 0)
