import numpy as np
import pytest

from enkfnz.verify import brier_score, crps_ensemble, kge, nse, rank_histogram


def test_crps_single_member_is_absolute_error():
    ens = np.array([[3.0], [1.0]])
    obs = np.array([1.0, 4.0])
    np.testing.assert_allclose(crps_ensemble(ens, obs), [2.0, 3.0])


def test_crps_matches_brute_force():
    rng = np.random.default_rng(0)
    ens = rng.normal(size=(50, 7))
    obs = rng.normal(size=50)
    N = ens.shape[1]
    t1 = np.abs(ens - obs[:, None]).mean(1)
    t2 = np.abs(ens[:, :, None] - ens[:, None, :]).sum((1, 2))
    np.testing.assert_allclose(crps_ensemble(ens, obs), t1 - t2 / (2 * N**2))
    np.testing.assert_allclose(crps_ensemble(ens, obs, fair=True), t1 - t2 / (2 * N * (N - 1)))


def test_crps_matches_properscoring():
    ps = pytest.importorskip("properscoring")
    rng = np.random.default_rng(1)
    ens = rng.gamma(2.0, size=(100, 20))
    obs = rng.gamma(2.0, size=100)
    np.testing.assert_allclose(crps_ensemble(ens, obs), ps.crps_ensemble(obs, ens), atol=1e-12)


def test_perfect_scores():
    q = np.array([1.0, 3.0, 2.0, 5.0])
    assert nse(q, q) == pytest.approx(1.0)
    assert kge(q, q) == pytest.approx(1.0)


def test_rank_histogram_flat_for_consistent_ensemble():
    rng = np.random.default_rng(2)
    ens = rng.normal(size=(20000, 9))
    obs = rng.normal(size=20000)
    h = rank_histogram(ens, obs)
    assert h.size == 10
    assert h.min() / h.max() > 0.9


def test_brier_bounds():
    ens = np.array([[0.0, 2.0], [3.0, 3.0]])
    obs = np.array([5.0, 0.0])
    assert brier_score(ens, obs, 1.0) == pytest.approx(((0.5 - 1) ** 2 + 1) / 2)
