"""Regression tests for GR4J against airGR 1.7.9 (see tests/data/make_airgr_reference.R)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import enkfnz.gr4j as gr4j
from enkfnz.gr4j import GR4JParams, init_state, simulate, step_ensemble, uh_ordinates

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def ref():
    forcing = pd.read_csv(DATA / "airgr_forcing.csv")
    out = pd.read_csv(DATA / "airgr_reference.csv")
    params = pd.read_csv(DATA / "airgr_params.csv")
    return forcing, out, params


def _run(forcing, p):
    return simulate(forcing.P.values, forcing.E.values, p,
                    S0=0.6 * p.x1, R0=0.4 * p.x3, return_states=True)


def test_matches_airgr(ref):
    """Agreement to 1e-5 mm/day with the paper's split of 0.9.

    The remaining ~1e-6 difference comes from airGR storing 0.9 as a
    single-precision constant (see the next test).
    """
    forcing, out, params = ref
    for i, row in params.iterrows():
        p = GR4JParams(*row.values)
        Q, st = _run(forcing, p)
        k = i + 1
        np.testing.assert_allclose(Q, out[f"Q_{k}"], atol=1e-5)
        np.testing.assert_allclose(st["S"], out[f"S_{k}"], atol=1e-8)
        np.testing.assert_allclose(st["R"], out[f"R_{k}"], atol=1e-5)


def test_matches_airgr_exactly_with_float32_split(ref, monkeypatch):
    """With airGR's single-precision 0.9, results agree to machine precision.

    This shows the implementation is the same algorithm, not just close.
    """
    monkeypatch.setattr(gr4j, "SPLIT_UH1", float(np.float32(0.9)))
    forcing, out, params = ref
    for i, row in params.iterrows():
        p = GR4JParams(*row.values)
        Q, st = _run(forcing, p)
        np.testing.assert_allclose(Q, out[f"Q_{i+1}"], atol=1e-10)
        np.testing.assert_allclose(st["R"], out[f"R_{i+1}"], atol=1e-10)


def test_ensemble_step_equals_scalar(ref):
    """The vectorised step reproduces the scalar simulation for every member."""
    forcing, _, params = ref
    p = GR4JParams(*params.iloc[1].values)
    Q_ref = simulate(forcing.P.values, forcing.E.values, p, S0=0.6 * p.x1, R0=0.4 * p.x3)
    X = init_state(p, n_ens=4, S0=0.6 * p.x1, R0=0.4 * p.x3)
    for t in range(len(forcing)):
        X, q = step_ensemble(X, forcing.P[t], forcing.E[t], p)
        np.testing.assert_allclose(q, Q_ref[t], atol=1e-12)


@pytest.mark.parametrize("x4", [0.6, 1.0, 1.7, 2.0, 3.3, 5.6])
def test_uh_ordinates_sum_to_one(x4):
    """Mass conservation in the unit hydrographs."""
    o1, o2 = uh_ordinates(x4)
    assert o1.sum() == pytest.approx(1.0)
    assert o2.sum() == pytest.approx(1.0)
    assert np.all(o1 >= 0) and np.all(o2 >= 0)


def test_sane_long_run_without_exchange():
    """With X2 = 0 (no groundwater exchange) the model cannot create water:
    over a long random run, Q stays finite and non-negative and the runoff
    coefficient sum(Q) / sum(P) lies between 0 and 1.
    """
    p = GR4JParams(300.0, 0.0, 80.0, 2.2)
    rng = np.random.default_rng(1)
    P = rng.gamma(0.5, 10.0, 5000)
    E = np.full(5000, 2.0)
    Q = simulate(P, E, p)
    assert np.all(np.isfinite(Q)) and np.all(Q >= 0)
    # Long-run runoff coefficient must be between 0 and 1 when X2 = 0.
    assert 0.0 < Q.sum() / P.sum() < 1.0
