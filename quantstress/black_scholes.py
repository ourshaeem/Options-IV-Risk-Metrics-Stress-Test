"""Black-Scholes European call price, Vega, and no-arbitrage bounds.

Everything is computed in IEEE 754 binary64 (float64) through NumPy.  NumPy
uses the IEEE 754 *default* exception handling: overflow, underflow, division
by zero and invalid operations only raise a status flag and return +-inf, 0.0
or NaN -- they do not stop the program.  A pricing engine built this way never
crashes on a bad input; it silently poisons every number computed from it.
Stress Test 1 is about exactly that behaviour.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr  # normal CDF Phi(x), accurate in both tails

INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def d1_d2(S, K, r, T, sigma):
    """Return (d1, d2):  d1 = [ln(S/K) + (r + sigma^2/2) T] / (sigma sqrt T),
    d2 = d1 - sigma sqrt T."""
    sigma = np.asarray(sigma, dtype=np.float64)
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def bs_call(S, K, r, T, sigma):
    """European call price  C = S*Phi(d1) - K*exp(-rT)*Phi(d2)."""
    d1, d2 = d1_d2(S, K, r, T, sigma)
    return S * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)


def bs_vega(S, K, r, T, sigma):
    """Vega = dC/dsigma = S sqrt(T) phi(d1),  phi(d) = exp(-d^2/2)/sqrt(2pi).

    Numerical hazard: once |d1| > 37.64, exp(-d1^2/2) drops below the
    smallest normal float64 (2.2e-308) and is stored as a subnormal with
    fewer significant bits; once |d1| > 38.60 it underflows to exactly 0.0.
    Vega is then 0 and the Newton step  err / vega  becomes +-inf.
    """
    d1, _ = d1_d2(S, K, r, T, sigma)
    return S * np.sqrt(T) * INV_SQRT_2PI * np.exp(-0.5 * d1 * d1)


def call_price_bounds(S, K, r, T):
    """No-arbitrage bounds of a European call: max(S - K e^(-rT), 0) < C < S."""
    return max(S - K * np.exp(-r * T), 0.0), float(S)


def float_class(x) -> str:
    """Classify a float64 the way IEEE 754 does: normal, subnormal, zero,
    inf or NaN."""
    x = float(x)
    if np.isnan(x):
        return "NaN"
    if np.isinf(x):
        return "inf"
    if x == 0.0:
        return "zero (underflow)"
    if abs(x) < np.finfo(np.float64).tiny:   # tiny = 2^-1022, smallest normal
        return "subnormal"
    return "normal"
