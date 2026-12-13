"""Tests for the PDM (src/enkfnz/pdm.py).

What is checked, and against what:
* water balance closes (rain - evaporation - flow - storage change = 0);
* the Pareto soil-store formulas against direct numerical integration of the
  capacity distribution;
* runoff production against an independent implementation: the HyMod soil
  store in SPOTPY, which uses the same probability-distributed store
  (reference output in tests/data, made by tests/data/make_hymod_reference.py);
* each routing store against an exact or finely integrated solution;
* the scalar and the vectorised versions agree, also with per-member parameters;
* states stay physical under extreme forcing.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad, solve_ivp

from enkfnz.pdm import (
    PDMParams,
    _cubic_step,
    clip_states,
    cstar_from_storage,
    init_state,
    simulate,
    smax,
    step_ensemble,
    storage_from_cstar,
    water_balance,
)

DATA = Path(__file__).resolve().parent / "data"
BASE = PDMParams(cmax=200.0, b=0.5, kg=300.0, k1=1.5, k2=0.8, kb=5e4, fc=1.1)
CASES = [
    BASE,
    BASE.but(cmin=20.0, b=1.5, st=10.0, bg=1.3, kg=2000.0),
    BASE.but(cmax=40.0, b=3.0, k1=0.3, k2=0.2, kb=1e3, fc=0.8),
]


def _forcing(T=4000, seed=1):
    rng = np.random.default_rng(seed)
    P = rng.gamma(0.4, 8.0, T)
    E = 2.0 + 1.5 * np.sin(2 * np.pi * np.arange(T) / 365.0)
    return P, E


@pytest.mark.parametrize("par", CASES)
def test_water_balance_closes(par):
    P, E = _forcing()
    Q, out = simulate(P, E, par, return_all=True)
    wb = water_balance(out, Q)
    assert abs(wb["closure"]) < 1e-8 * wb["rain"]
    assert wb["flow"] > 0 and wb["evap"] > 0


@pytest.mark.parametrize("cmin,cmax,b", [(0.0, 150.0, 0.6), (30.0, 300.0, 1.2), (0.0, 80.0, 0.05)])
def test_storage_formula_matches_numerical_integral(cmin, cmax, b):
    """S(C*) = mean over stores of min(c, C*), with c ~ Pareto(cmin, cmax, b)."""
    def pdf(c):
        return b / (cmax - cmin) * ((cmax - c) / (cmax - cmin)) ** (b - 1.0)

    for cstar in np.linspace(0.0, cmax, 9):
        lo = cmin * 1.0
        # stores below cmin do not exist; every store holds min(c, C*)
        num = quad(lambda c: min(c, cstar) * pdf(c), lo, cmax, limit=200)[0]
        assert storage_from_cstar(cstar, cmin, cmax, b) == pytest.approx(num, rel=1e-6, abs=1e-8)
    assert storage_from_cstar(cmax, cmin, cmax, b) == pytest.approx(smax(cmin, cmax, b))


def test_cstar_and_storage_are_inverse():
    for cmin, cmax, b in [(0.0, 150.0, 0.6), (30.0, 300.0, 1.2)]:
        s = np.linspace(0.0, smax(cmin, cmax, b), 50)
        assert np.allclose(storage_from_cstar(cstar_from_storage(s, cmin, cmax, b), cmin, cmax, b), s,
                           atol=1e-9)


def test_runoff_production_matches_hymod():
    """With no evaporation and no drainage, PDM direct runoff and storage equal
    HyMod's (SPOTPY implementation) day by day."""
    ref = pd.read_csv(DATA / "hymod_excess_reference.csv")
    P = ref["P"].to_numpy()
    for cmax, b in [(150.0, 0.6), (400.0, 0.2), (60.0, 2.0)]:
        par = PDMParams(cmax=cmax, b=b, kg=np.inf, k1=1.0, k2=1.0, kb=1e3)
        _, out = simulate(P, np.zeros_like(P), par, state0=(0.0, 0.0, 0.0, 0.0), return_all=True)
        assert np.allclose(out["V"], ref[f"V_{cmax:g}_{b:g}"], rtol=1e-9, atol=1e-9)
        assert np.allclose(out["S1"], ref[f"S_{cmax:g}_{b:g}"], rtol=1e-9, atol=1e-9)


def test_equal_capacities_give_no_runoff_until_full():
    """b -> 0: every store has capacity cmax, so no direct runoff while S < cmax."""
    par = PDMParams(cmax=100.0, b=1e-9, kg=np.inf, k1=1.0, k2=1.0, kb=1e3)
    P = np.full(30, 5.0)
    _, out = simulate(P, np.zeros(30), par, state0=(0.0, 0.0, 0.0, 0.0), return_all=True)
    assert np.all(out["V"][:19] < 1e-6)                       # 19 x 5 mm = 95 mm < 100 mm
    assert out["V"][-1] == pytest.approx(5.0, rel=1e-6)       # full: rain passes through


def test_surface_stores_conserve_volume_and_reach_steady_state():
    """A constant direct-runoff input leaves the two linear stores at the same rate."""
    par = PDMParams(cmax=1e-6, b=0.5, kg=np.inf, k1=2.0, k2=3.0, kb=1e-3)   # tiny soil store: V = rain
    P = np.zeros(400)
    P[:200] = 4.0
    Q, out = simulate(P, np.zeros(400), par, state0=(0.0, 0.0, 0.0, 0.0), return_all=True)
    assert out["qs"][199] == pytest.approx(4.0, rel=1e-6)            # steady state
    assert out["qs"].sum() == pytest.approx(P.sum(), rel=1e-6)       # everything drains


def test_cubic_store_against_fine_integration():
    kb = 1e4                                  # recession time scale of about 4.5 days
    s0 = (2.0 * kb) ** (1 / 3)                # baseflow 2 mm/day
    d = np.random.default_rng(0).gamma(0.5, 2.0, 200)
    s, sr = s0, s0
    for t in range(200):
        s = _cubic_step(s, d[t], kb)
        sol = solve_ivp(lambda _, y: [d[t] - y[0] ** 3 / kb], [0, 1], [sr], rtol=1e-11, atol=1e-12)
        sr = sol.y[0, -1]
        assert s == pytest.approx(sr, rel=5e-3)


def test_scalar_and_ensemble_agree():
    P, E = _forcing(T=1500, seed=4)
    for par in CASES:
        Q, out = simulate(P, E, par, return_all=True)
        X = init_state(par, 3)
        Qe = np.empty((P.size, 3))
        for t in range(P.size):
            X, Qe[t] = step_ensemble(X, P[t], E[t], par)
        assert np.allclose(Qe, Q[:, None], rtol=0, atol=1e-10)
        end = [out[k][-1] for k in ("S1", "S2a", "S2b", "S3")]
        assert np.allclose(X[:, 0], end, atol=1e-9)


def test_per_member_parameters():
    P, E = _forcing(T=800, seed=5)
    cm = np.array([80.0, 200.0, 500.0])
    kb = np.array([1e4, 5e4, 1e5])
    X = init_state(BASE, 3, overrides={"cmax": cm, "kb": kb})
    Qe = np.empty((P.size, 3))
    for t in range(P.size):
        X, Qe[t] = step_ensemble(X, P[t], E[t], BASE, overrides={"cmax": cm, "kb": kb})
    for j in range(3):
        Q = simulate(P, E, BASE.but(cmax=cm[j], kb=kb[j]))
        assert np.allclose(Qe[:, j], Q, atol=1e-10)


def test_states_stay_physical_under_extreme_forcing():
    P, E = _forcing(T=3000, seed=7)
    par = CASES[2]
    Q, out = simulate(5 * P, 3 * E, par, return_all=True)
    sm = smax(par.cmin, par.cmax, par.b)
    assert np.all(np.isfinite(Q)) and np.all(Q >= 0)
    assert out["S1"].min() >= 0 and out["S1"].max() <= sm + 1e-9
    assert min(out["S2a"].min(), out["S2b"].min(), out["S3"].min()) >= 0
    assert abs(water_balance(out, Q)["closure"]) < 1e-8 * out["rain"].sum()


def test_clip_states_counts_and_bounds():
    X = np.array([[-1.0, 50.0, 1000.0], [-0.5, 1.0, 2.0], [0.0, -2.0, 1.0], [5.0, 5.0, -3.0]])
    Xc, counts, added = clip_states(X, BASE)
    assert counts == {"S1_low": 1, "S1_high": 1, "S2_low": 2, "S3_low": 1}
    assert added == pytest.approx(1.0 + 0.5 + 2.0 + 3.0)
    assert Xc.min() >= 0 and Xc[0].max() <= smax(0.0, BASE.cmax, BASE.b)


# ---------------------------------------------------------------------------
# Filter loop (pdm_assim.py)
# ---------------------------------------------------------------------------
from enkfnz.assim import FilterConfig  # noqa: E402
from enkfnz.pdm_assim import hindcast_pdm, run_filter_pdm  # noqa: E402


def _twin(T=600, seed=11):
    P, E = _forcing(T=T, seed=seed)
    Q_true = simulate(P, E, BASE)
    rng = np.random.default_rng(seed)
    q_obs = Q_true * (1.0 + 0.1 * rng.standard_normal(T))
    return P, E, Q_true, q_obs


def test_filter_improves_on_open_loop_in_a_twin():
    P, E, Q_true, q_obs = _twin()
    wrong = BASE.but(fc=0.8)                     # the filter's model sees too little rain
    cfg = FilterConfig(n_ens=40, seed=3)
    rmse = {}
    for name, c in {"open": cfg.but(method="open", update="all"),
                    "enkf": cfg.but(method="enkf", update="all"),
                    "ensrf": cfg.but(method="ensrf", update="S1S3")}.items():
        out = run_filter_pdm(P, E, q_obs, wrong, c)
        rmse[name] = np.sqrt(np.mean((out["Q_prior"].mean(1)[100:] - Q_true[100:]) ** 2))
    assert rmse["enkf"] < 0.8 * rmse["open"]
    assert rmse["ensrf"] < rmse["open"]


def test_same_seed_gives_same_forcing_ensemble():
    P, E, _, q_obs = _twin(T=200)
    cfg = FilterConfig(n_ens=10, seed=5, method="open", update="all")
    a = run_filter_pdm(P, E, q_obs, BASE, cfg)["Q_prior"]
    b = run_filter_pdm(P, E, q_obs, BASE, cfg.but(update="S1S3"))["Q_prior"]
    assert np.array_equal(a, b)                  # open loop: the update choice is irrelevant


def test_hindcast_starts_from_the_analysis():
    P, E, _, q_obs = _twin(T=120)
    cfg = FilterConfig(n_ens=8, seed=2, update="all", sigma_p=0.0, sigma_e=0.0)
    out = run_filter_pdm(P, E, q_obs, BASE, cfg, keep_states=True)
    F, init = hindcast_pdm(out["X_post"], P, E, BASE, cfg, leads=3, init=np.array([50, 80]))
    X, q = step_ensemble(out["X_post"][50], P[51], E[51], BASE)
    assert np.allclose(F[0, 0], q)
