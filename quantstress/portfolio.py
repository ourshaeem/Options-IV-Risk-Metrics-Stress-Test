"""Global minimum-variance portfolio for SPY / QQQ / IVV.

    etf_covariance        covariance with corr(SPY, IVV) = rho (always PSD)
    condition_number      kappa_2(Sigma) = lambda_max / lambda_min
    min_variance_weights  solve Sigma z = 1 by factorisation, w = z / sum(z)
    shrink_covariance     ridge / Ledoit-Wolf style shrinkage towards mu I
    perturbation_test     how far the weights move under 0.01 % noise
"""
from __future__ import annotations

import numpy as np

TICKERS = ("SPY", "QQQ", "IVV")
VOLS = np.array([0.180, 0.234, 0.181])  # annual vols: IVV ~ SPY, QQQ ~ 1.3x
QQQ_MARKET_CORR = 0.85                  # corr(QQQ, S&P 500 factor)


def etf_covariance(rho, vols=VOLS, c=QQQ_MARKET_CORR):
    """Sigma = D R D for [SPY, QQQ, IVV] with corr(SPY, IVV) = rho.

    One-factor model, so R is positive semi-definite for every rho:
      SPY = sqrt(rho) M + sqrt(1-rho) e1,  IVV = sqrt(rho) M + sqrt(1-rho) e2
      QQQ = c M + sqrt(1-c^2) e3    =>    corr(SPY, QQQ) = c sqrt(rho)
    """
    q = c * np.sqrt(rho)
    R = np.array([[1.0,   q, rho],
                  [  q, 1.0,   q],
                  [rho,   q, 1.0]])
    return R * np.outer(vols, vols)


def condition_number(cov):
    """2-norm condition number of an SPD matrix: lambda_max / lambda_min."""
    lam = np.linalg.eigvalsh(cov)       # symmetric solver: real, ascending
    return lam[-1] / lam[0]


def min_variance_weights(cov):
    """Global minimum-variance weights: solve Sigma z = 1 by LU factorisation
    (LAPACK gesv) -- never form inv(Sigma) -- then w = z / sum(z)."""
    z = np.linalg.solve(cov, np.ones(cov.shape[0]))
    return z / z.sum()


def shrink_covariance(cov, alpha=0.05):
    """Ridge / Ledoit-Wolf style shrinkage towards mu I, mu = tr(Sigma) / p.

    Every eigenvalue becomes (1 - alpha) lambda + alpha mu, so lambda_min
    can no longer approach 0 and kappa_2 is capped near
    ((1 - alpha) lambda_max + alpha mu) / (alpha mu).
    """
    p = cov.shape[0]
    mu = np.trace(cov) / p              # average variance keeps the scale
    return (1.0 - alpha) * cov + alpha * mu * np.eye(p)


def perturbation_test(cov, eps=1e-4, trials=500, alpha=None, seed=30100):
    """Inject symmetric relative noise of size eps into every entry of Sigma
    and measure how far the weights move: ||w(Sigma + dSigma) - w(Sigma)||.

    alpha=None solves with the raw matrix; alpha=0.05 shrinks every matrix
    first.  Returns (median weight swing, fraction of noisy matrices that
    are not positive definite).
    """
    rng = np.random.default_rng(seed)
    if alpha is None:
        prepare = lambda S: S
    else:
        prepare = lambda S: shrink_covariance(S, alpha)
    w0 = min_variance_weights(prepare(cov))
    swings, not_pd = np.empty(trials), 0
    for t in range(trials):
        E = rng.standard_normal(cov.shape)
        noisy = cov * (1.0 + eps * (E + E.T) / 2.0)   # symmetric noise
        not_pd += np.linalg.eigvalsh(prepare(noisy))[0] <= 0.0
        w = min_variance_weights(prepare(noisy))
        swings[t] = np.linalg.norm(w - w0)
    return float(np.median(swings)), not_pd / trials
