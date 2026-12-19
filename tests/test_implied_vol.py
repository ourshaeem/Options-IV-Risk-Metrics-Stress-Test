"""Stress Test 1: Black-Scholes pricing and the implied-volatility solvers."""
import numpy as np
import pytest

from quantstress.black_scholes import (bs_call, bs_vega, call_price_bounds,
                                       float_class)
from quantstress.iv_solvers import (TOL, bisection_iv, brent_iv, hybrid_iv,
                                    newton_iv)

S, R = 580.0, 0.045
ATM = dict(K=580.0, T=30 / 365, sigma_true=0.18, sigma0=0.50)
OTM = dict(K=720.0, T=14 / 365, sigma_true=0.42, sigma0=0.15)


def market_price(p):
    return float(bs_call(S, p["K"], R, p["T"], p["sigma_true"]))


def run(solver, p, *args, **kwargs):
    """Call an IV solver on regime p at that regime's market price."""
    return solver(market_price(p), S, p["K"], R, p["T"], *args, **kwargs)


def test_bs_call_matches_textbook_value():
    # Hull, Options, Futures & Other Derivatives: S=42, K=40, r=10%,
    # T=0.5, sigma=20%  ->  c = 4.76
    assert bs_call(42.0, 40.0, 0.10, 0.5, 0.20) == pytest.approx(4.7594,
                                                                abs=1e-4)


@pytest.mark.parametrize("K, T, sigma", [(580.0, 30 / 365, 0.18),
                                         (720.0, 14 / 365, 0.42),
                                         (450.0, 1.0, 0.30)])
def test_vega_matches_central_difference(K, T, sigma):
    h = 1e-6
    fd = (bs_call(S, K, R, T, sigma + h) - bs_call(S, K, R, T, sigma - h))
    assert bs_vega(S, K, R, T, sigma) == pytest.approx(fd / (2 * h),
                                                       rel=1e-6)


def test_vega_underflows_to_exactly_zero():
    # sigma = 5.7e8 (Newton's first OTM step) gives d1 ~ 5.6e7 >> 38.6
    with np.errstate(under="ignore"):
        assert bs_vega(S, OTM["K"], R, OTM["T"], 5.7e8) == 0.0


def test_float_class():
    assert float_class(1.0) == "normal"
    assert float_class(1e-310) == "subnormal"
    assert float_class(0.0).startswith("zero")
    assert float_class(np.inf) == "inf"
    assert float_class(np.nan) == "NaN"


@pytest.mark.parametrize("regime", [ATM, OTM], ids=["ATM", "deep-OTM"])
@pytest.mark.parametrize("solver", [bisection_iv, brent_iv])
def test_bracketing_solvers_always_converge(solver, regime):
    res = run(solver, regime)
    assert res.converged and res.residual < TOL
    assert res.sigma == pytest.approx(regime["sigma_true"], abs=1e-11)


def test_newton_is_fast_at_the_money():
    res = run(newton_iv, ATM, ATM["sigma0"])
    assert res.converged and res.iterations <= 4
    assert res.sigma == pytest.approx(0.18, abs=1e-14)


def test_newton_diverges_silently_on_deep_otm_call():
    res = run(newton_iv, OTM, OTM["sigma0"])
    assert res.status == "diverged"
    assert res.iterations == 2
    assert np.isneginf(res.sigma) and np.isnan(res.residual)


def test_trapping_ieee_exceptions_exposes_the_underflow():
    with pytest.raises(FloatingPointError, match="underflow"):
        run(newton_iv, OTM, OTM["sigma0"], fp_errors="raise")


def test_hybrid_solves_both_regimes():
    for regime in (ATM, OTM):
        res = run(hybrid_iv, regime, regime["sigma0"])
        assert res.converged and res.residual < TOL
        assert res.sigma == pytest.approx(regime["sigma_true"], abs=1e-13)
    # in the OTM regime the Vega guard rejects the very first Newton step
    assert run(hybrid_iv, OTM, OTM["sigma0"]).steps[0] == "bisect"


def test_hybrid_never_fails_across_an_option_chain():
    for m in np.linspace(0.75, 1.25, 11):
        for days in (2, 7, 30, 90, 365):
            for sigma_true in (0.10, 0.40, 0.90):
                K, T = m * S, days / 365
                C = float(bs_call(S, K, R, T, sigma_true))
                if C - call_price_bounds(S, K, R, T)[0] < 0.005:
                    continue        # no time value: sigma not identifiable
                res = hybrid_iv(C, S, K, R, T, sigma0=0.15)
                assert res.converged, (m, days, sigma_true)
                assert abs(res.sigma - sigma_true) < 1e-8


def test_hybrid_rejects_prices_that_violate_no_arbitrage():
    with pytest.raises(ValueError):
        hybrid_iv(600.0, S, 580.0, R, 30 / 365)  # a call never costs > S
    with pytest.raises(ValueError):
        hybrid_iv(50.0, S, 500.0, R, 30 / 365)   # below intrinsic ~81.8
