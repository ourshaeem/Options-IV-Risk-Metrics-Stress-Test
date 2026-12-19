"""Stress Test 3: covariance conditioning, minimum-variance weights and shrinkage."""
import numpy as np
import pytest

from quantstress.portfolio import (condition_number, etf_covariance, min_variance_weights,
                                   perturbation_test, shrink_covariance)

RHOS = [0.5, 0.8, 0.95, 0.99, 0.999, 0.9999]


@pytest.mark.parametrize("rho", RHOS)
def test_covariance_is_symmetric_positive_definite(rho):
    cov = etf_covariance(rho)
    assert np.allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov)[0] > 0


@pytest.mark.parametrize("rho", RHOS)
def test_condition_number_matches_numpy(rho):
    cov = etf_covariance(rho)
    assert condition_number(cov) == pytest.approx(np.linalg.cond(cov, 2), rel=1e-8)


@pytest.mark.parametrize("rho", RHOS)
def test_min_variance_weights_satisfy_first_order_condition(rho):
    cov = etf_covariance(rho)
    w = min_variance_weights(cov)
    assert w.sum() == pytest.approx(1.0, abs=1e-12)
    g = cov @ w                                   # optimality: Sigma w is a multiple of 1
    assert np.allclose(g, g.mean(), rtol=1e-8)


@pytest.mark.parametrize("rho", RHOS)
def test_shrinkage_keeps_trace_and_caps_condition_number(rho):
    cov = etf_covariance(rho)
    reg = shrink_covariance(cov, 0.05)
    assert np.trace(reg) == pytest.approx(np.trace(cov))
    lam_max, mu = np.linalg.eigvalsh(cov)[-1], np.trace(cov) / 3
    cap = (0.95 * lam_max + 0.05 * mu) / (0.05 * mu)
    assert condition_number(reg) <= min(condition_number(cov), cap) + 1e-9


def test_raw_weights_blow_up_but_shrunk_weights_do_not():
    cov = etf_covariance(0.9999)
    assert np.abs(min_variance_weights(cov)).sum() > 10           # > 10x gross leverage
    assert np.abs(min_variance_weights(shrink_covariance(cov))).sum() < 1.5


def test_shrinkage_stabilises_weights_under_noise():
    cov = etf_covariance(0.9999)
    swing_raw, _ = perturbation_test(cov, trials=100)
    swing_reg, not_pd_reg = perturbation_test(cov, trials=100, alpha=0.05)
    assert swing_raw > 1.0 and swing_reg < 1e-3
    assert not_pd_reg == 0.0
