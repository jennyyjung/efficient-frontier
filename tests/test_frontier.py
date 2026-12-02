import numpy as np
import pytest

import frontier as ef


@pytest.fixture(scope="module")
def est():
    return ef.estimate(ef.demo_prices())


@pytest.fixture(scope="module")
def front(est):
    return ef.trace_frontier(est.mu, est.cov, n_points=300)


def test_frontier_weights_are_long_only_and_fully_invested(front):
    assert np.allclose(front.weights.sum(axis=1), 1.0)
    assert (front.weights >= -1e-9).all()


def test_efficient_branch_is_increasing_in_risk_and_return(front):
    r, v = front.returns[front.efficient], front.vols[front.efficient]
    assert np.all(np.diff(r) > 0)
    assert np.all(np.diff(v) >= -1e-9)


def test_global_min_variance_is_lowest_risk(est, front):
    w = ef.min_variance(est.mu, est.cov)
    gmv_vol = ef.port_vol(w, est.cov)
    assert gmv_vol <= est.vol.min() + 1e-9
    assert gmv_vol <= front.vols.min() + 1e-7


def test_unconstrained_gmv_matches_closed_form(est):
    inv = np.linalg.inv(est.cov)
    analytic = inv @ np.ones(len(est.mu))
    analytic /= analytic.sum()
    numeric = ef.min_variance(est.mu, est.cov, allow_short=True)
    assert np.allclose(numeric, analytic, atol=1e-5)


def test_no_random_portfolio_beats_the_frontier(est, front):
    W = ef.random_portfolios(len(est.mu), 10_000, seed=0)
    rets = W @ est.mu
    vols = np.sqrt(np.einsum("ij,jk,ik->i", W, est.cov, W))
    assert ef.frontier_gap(front, rets, vols).min() > -1e-6


def test_max_sharpe_beats_every_random_portfolio(est):
    rf = 0.04
    w = ef.max_sharpe(est.mu, est.cov, rf)
    best = (ef.port_return(w, est.mu) - rf) / ef.port_vol(w, est.cov)
    W = ef.random_portfolios(len(est.mu), 10_000, seed=1)
    sharpe = (W @ est.mu - rf) / np.sqrt(np.einsum("ij,jk,ik->i", W, est.cov, W))
    assert best >= sharpe.max() - 1e-9
