"""Tests for the batch and ensemble interfaces used by parameter-ensemble runs.

run_gr4j, per-member parameters in step_ensemble, PERIODS, load_forcing.
"""

import numpy as np
import pytest

from enkfnz.data import CALIBRATED_PARAMS, PERIODS, default_root, load_forcing
from enkfnz.gr4j import GR4JParams, init_state, run_gr4j, simulate, step_ensemble
from enkfnz.verify import kge

THETA = np.array(CALIBRATED_PARAMS[21437])


def _synthetic_forcing(nt=500, seed=1):
    rng = np.random.default_rng(seed)
    P = rng.gamma(0.4, 8.0, nt)
    E = 2.0 + 1.5 * np.sin(2 * np.pi * np.arange(nt) / 365.0)
    return P, E


def test_run_gr4j_single_equals_simulate():
    P, E = _synthetic_forcing()
    q = run_gr4j(THETA, P, E)
    assert q.shape == P.shape
    assert np.array_equal(q, simulate(P, E, GR4JParams.from_array(THETA)))
    assert np.array_equal(q, run_gr4j(GR4JParams.from_array(THETA), P, E))


def test_run_gr4j_batch_rows_independent_and_x4_may_differ():
    P, E = _synthetic_forcing()
    T = np.vstack([THETA, THETA * [1.3, 1.0, 0.8, 1.0], THETA * [1.0, -0.5, 1.0, 2.0]])
    Q = run_gr4j(T, P, E)
    assert Q.shape == (3, P.size)
    for i in range(3):
        assert np.array_equal(Q[i], run_gr4j(T[i], P, E))


def test_run_gr4j_rejects_bad_shapes():
    P, E = _synthetic_forcing(10)
    with pytest.raises(ValueError):
        run_gr4j(np.ones(3), P, E)
    with pytest.raises(ValueError):
        run_gr4j(np.ones((2, 5)), P, E)


def test_step_ensemble_per_member_x2_equals_scalar():
    P, E = _synthetic_forcing(400)
    par = GR4JParams.from_array(THETA)
    x2 = np.array([THETA[1], 0.5, -1.0, -3.0])
    X = init_state(par, x2.size)
    out = []
    for t in range(P.size):
        X, q = step_ensemble(X, P[t], E[t], par, x2=x2)
        out.append(q)
    out = np.array(out).T
    for i, v in enumerate(x2):
        ref = simulate(P, E, GR4JParams(THETA[0], v, THETA[2], THETA[3]))
        np.testing.assert_allclose(out[i], ref, rtol=0, atol=1e-10)


def test_periods_are_contiguous_and_disjoint():
    import pandas as pd
    w, c, v = (PERIODS[k] for k in ("warmup", "calib", "valid"))
    assert pd.Timestamp(w[1]) + pd.Timedelta(days=1) == pd.Timestamp(c[0])
    assert pd.Timestamp(c[1]) + pd.Timedelta(days=1) == pd.Timestamp(v[0])


@pytest.mark.skipif(not (default_root() / "CAMELS_NZ_daily_Streamflow.zip").exists(),
                    reason="CAMELS-NZ zips not found (set CAMELS_NZ_ROOT)")
def test_load_forcing_and_calibration_reproduce():
    df = load_forcing(21437)
    assert list(df.columns) == ["P", "E", "Q"]
    assert str(df.index[0].date()) == PERIODS["warmup"][0]
    assert str(df.index[-1].date()) == PERIODS["valid"][1]
    assert df[["P", "E"]].notna().all().all()
    q = run_gr4j(THETA, df.P.values, df.E.values)
    cal = (df.index >= PERIODS["calib"][0]) & (df.index <= PERIODS["calib"][1])
    val = df.index >= PERIODS["valid"][0]
    # Values recorded in results/tables/02_calibration_check.csv
    assert kge(q[cal], df.Q.values[cal]) == pytest.approx(0.8678, abs=1e-4)
    assert kge(q[val], df.Q.values[val]) == pytest.approx(0.7107, abs=1e-4)


def test_step_ensemble_all_four_params_per_member_equals_scalar():
    # Option A (2026-11-23): every member its own X1-X4, incl. X4 (UH length).
    P, E = _synthetic_forcing(400, seed=7)
    rng = np.random.default_rng(0)
    n = 30
    theta = np.column_stack([
        rng.uniform(150, 300, n), rng.uniform(0.3, 2.0, n),
        rng.uniform(15, 60, n), rng.uniform(0.6, 2.7, n),   # n1 1..3, n2 2..6
    ])
    par = GR4JParams.from_array(THETA)
    kw = dict(x1=theta[:, 0], x2=theta[:, 1], x3=theta[:, 2], x4=theta[:, 3])
    X = init_state(par, n, x1=kw["x1"], x3=kw["x3"], x4=kw["x4"])
    out = []
    for t in range(P.size):
        X, q = step_ensemble(X, P[t], E[t], par, **kw)
        out.append(q)
    out = np.array(out).T
    ref = run_gr4j(theta, P, E)
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-10)


def test_uh_ordinates_ensemble_matches_scalar_and_pads_with_zeros():
    from enkfnz.gr4j import GR4JLayout, uh_ordinates, uh_ordinates_ensemble
    x4 = np.array([0.7, 1.0, 1.36, 1.69, 2.5])
    lay = GR4JLayout.from_x4(x4)
    o1, o2 = uh_ordinates_ensemble(x4, lay)
    assert o1.shape == (lay.n1, x4.size) and o2.shape == (lay.n2, x4.size)
    for j, v in enumerate(x4):
        a1, a2 = uh_ordinates(v)
        np.testing.assert_allclose(o1[: a1.size, j], a1, atol=1e-14)
        np.testing.assert_allclose(o2[: a2.size, j], a2, atol=1e-14)
        assert np.all(o1[a1.size:, j] == 0) and np.all(o2[a2.size:, j] == 0)


def test_step_ensemble_rejects_wrong_layout():
    par = GR4JParams.from_array(THETA)
    X = init_state(par, 3)                         # layout of X4 = 1.23
    with pytest.raises(ValueError):
        step_ensemble(X, 5.0, 2.0, par, x4=np.array([1.2, 1.3, 2.6]))
