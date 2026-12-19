"""Implied-volatility solvers: find sigma such that C_BS(sigma) = C_mkt.

There is no closed-form inverse of the Black-Scholes formula, so sigma must
be found numerically.  All four solvers share the stopping rule

        |C_BS(sigma) - C_mkt| < 1e-12        (IEEE 754 float64)

    bisection_iv  linear convergence, cannot fail inside a valid bracket
    newton_iv     quadratic convergence, NO safeguards  (the failure case)
    hybrid_iv     safeguarded Newton + bisection        (the production fix)
    brent_iv      SciPy's brentq, derivative-free bracketing reference
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from .black_scholes import bs_call, bs_vega, call_price_bounds

TOL = 1e-12                     # stopping rule on the price residual (USD)
SIGMA_LO, SIGMA_HI = 1e-5, 5.0  # safe volatility bracket: 0.001 % ... 500 %
VEGA_MIN = 1e-7                 # Newton steps with Vega below this: untrusted


@dataclass
class IVResult:
    method: str
    sigma: float        # final iterate (NaN or +-inf if the solver blew up)
    iterations: int     # number of update steps taken
    residual: float     # |C_BS(sigma) - C_mkt| at the final iterate
    status: str         # "converged" | "diverged" | "max_iter"
    history: list = field(default_factory=list)  # (n, |f(sigma_n)|) pairs
    steps: list = field(default_factory=list)    # hybrid: "newton"/"bisect"

    @property
    def converged(self) -> bool:
        return self.status == "converged"


def bisection_iv(C_mkt, S, K, r, T, lo=SIGMA_LO, hi=SIGMA_HI, tol=TOL,
                 max_iter=200):
    """Bisection: halve [lo, hi] every step.  Slow (linear) but guaranteed."""
    f = lambda s: bs_call(S, K, r, T, s) - C_mkt
    if f(lo) > 0 or f(hi) < 0:
        raise ValueError("implied volatility is not inside [lo, hi]")
    history = []
    for n in range(1, max_iter + 1):
        mid = 0.5 * (lo + hi)
        err = f(mid)
        history.append((n, abs(err)))
        if abs(err) < tol:
            return IVResult("Bisection", mid, n, abs(err), "converged",
                            history)
        if err > 0:     # C_BS increases with sigma: the root is below mid
            hi = mid
        else:
            lo = mid
    return IVResult("Bisection", mid, max_iter, abs(err), "max_iter", history)


def newton_iv(C_mkt, S, K, r, T, sigma0, tol=TOL, max_iter=100,
              fp_errors="ignore"):
    """Textbook Newton-Raphson  sigma <- sigma - f(sigma) / vega(sigma).

    NO safeguards.  fp_errors="ignore" reproduces IEEE 754 default handling
    (set a flag, return inf/NaN, keep going); fp_errors="raise" turns the
    first floating-point exception into a FloatingPointError.
    """
    name, sigma, history = "Newton-Raphson", np.float64(sigma0), []
    with np.errstate(all=fp_errors):
        for n in range(max_iter + 1):
            err = bs_call(S, K, r, T, sigma) - C_mkt
            history.append((n, abs(err)))
            if abs(err) < tol:
                return IVResult(name, sigma, n, abs(err), "converged",
                                history)
            if not np.isfinite(err):    # sigma hit +-inf / NaN: it is dead
                return IVResult(name, sigma, n, abs(err), "diverged",
                                history)
            vega = bs_vega(S, K, r, T, sigma)
            sigma = sigma - err / vega  # vega ~ 0  =>  step ~ +-inf
    return IVResult(name, sigma, max_iter, abs(err), "max_iter", history)


def hybrid_iv(C_mkt, S, K, r, T, sigma0=0.2, lo=SIGMA_LO, hi=SIGMA_HI,
              tol=TOL, vega_min=VEGA_MIN, max_iter=100):
    """Safeguarded Newton-bisection: Newton's speed when it is safe,
    bisection's guarantee always."""
    # STEP 1 - arbitrage & bracket check: a root must exist in [lo, hi]
    c_min, c_max = call_price_bounds(S, K, r, T)
    if not c_min < C_mkt < c_max:
        raise ValueError(f"C_mkt = {C_mkt:.6g} is outside the no-arbitrage "
                         f"bounds ({c_min:.6g}, {c_max:.6g})")
    f = lambda s: bs_call(S, K, r, T, s) - C_mkt
    if f(lo) > 0 or f(hi) < 0:
        raise ValueError("implied volatility is not inside [lo, hi]")

    sigma = sigma0 if lo < sigma0 < hi else 0.5 * (lo + hi)
    history, steps = [], []
    for n in range(max_iter + 1):
        # STEP 2 - evaluate the residual; its sign says which side we are on
        err = f(sigma)
        history.append((n, abs(err)))
        if abs(err) < tol:
            return IVResult("Hybrid", sigma, n, abs(err), "converged",
                            history, steps)
        if err > 0:
            hi = sigma      # price too high  =>  root is below sigma
        else:
            lo = sigma      # price too low   =>  root is above sigma
        # STEP 3 - guardrail: form a Newton candidate only if Vega is safe
        vega = bs_vega(S, K, r, T, sigma)
        cand = sigma - err / vega if vega > vega_min else np.nan
        # STEP 4 - accept Newton only strictly inside the bracket, else
        #          bisect.  NaN fails every comparison, so it falls through.
        if lo < cand < hi:
            sigma = cand
            steps.append("newton")
        else:
            sigma = 0.5 * (lo + hi)
            steps.append("bisect")
    return IVResult("Hybrid", sigma, max_iter, abs(err), "max_iter",
                    history, steps)


def brent_iv(C_mkt, S, K, r, T, lo=SIGMA_LO, hi=SIGMA_HI, xtol=1e-15,
             max_iter=200):
    """SciPy brentq: inverse quadratic interpolation + secant + bisection.
    Needs no derivative, keeps a bracket, converges superlinearly."""
    f = lambda s: bs_call(S, K, r, T, s) - C_mkt
    root, info = brentq(f, lo, hi, xtol=xtol, maxiter=max_iter,
                        full_output=True)
    status = "converged" if info.converged else "max_iter"
    return IVResult("Brent (SciPy)", root, info.iterations, abs(f(root)),
                    status)
