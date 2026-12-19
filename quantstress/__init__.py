"""quantstress - floating-point stress tests for option implied volatility, risk metrics
and portfolio weights.

CSc 30100 Scientific Programming & Numerical Issues - final project.

    black_scholes  Black-Scholes call price, Vega, no-arbitrage bounds
    iv_solvers     bisection, Newton-Raphson, safeguarded hybrid, Brent
    variance       naive one-pass, Welford, two-pass + Kahan, exact reference
    portfolio      SPY/QQQ/IVV covariance, kappa_2, min-variance weights, shrinkage
"""
from .black_scholes import bs_call, bs_vega, call_price_bounds, d1_d2, float_class
from .iv_solvers import IVResult, bisection_iv, brent_iv, hybrid_iv, newton_iv
from .portfolio import (condition_number, etf_covariance, min_variance_weights,
                        perturbation_test, shrink_covariance)
from .variance import (exact_sum, exact_variance, kahan_sum, naive_variance,
                       two_pass_kahan_variance, welford_variance)

__all__ = [
    "bs_call", "bs_vega", "call_price_bounds", "d1_d2", "float_class",
    "IVResult", "bisection_iv", "brent_iv", "hybrid_iv", "newton_iv",
    "condition_number", "etf_covariance", "min_variance_weights", "perturbation_test",
    "shrink_covariance",
    "exact_sum", "exact_variance", "kahan_sum", "naive_variance", "two_pass_kahan_variance",
    "welford_variance",
]
