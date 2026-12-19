"""Sample-variance algorithms and the exact reference used to grade them.

    naive_variance           textbook one-pass [sum x^2 - (sum x)^2/n] / (n-1)
    welford_variance         Welford's online update (one pass, O(1) memory)
    two_pass_kahan_variance  centre first, then sum squared deviations (Kahan)
    exact_variance           ground truth in exact integer arithmetic

Every algorithm runs in the precision of its input array (float32 or
float64): NumPy scalars of type x.dtype.type round every operation to it.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np


def naive_variance(x):
    """Textbook one-pass formula  s^2 = [sum x^2 - (sum x)^2 / n] / (n - 1).

    np.sum uses pairwise summation, so the error measured here comes from
    the final subtraction (catastrophic cancellation), not summation drift.
    """
    x = np.asarray(x)
    n = x.size
    s1 = np.sum(x)          # ~ n * mu
    s2 = np.sum(x * x)      # ~ n * mu^2   -- huge when mu >> sigma
    return (s2 - s1 * s1 / n) / (n - 1)   # two nearly equal huge numbers


def welford_variance(x):
    """Welford's online algorithm: one pass, O(1) memory, and it never
    squares a large price level."""
    x = np.asarray(x)
    T = x.dtype.type                # every operation in the data's precision
    mean, m2 = T(0), T(0)
    for k, xk in enumerate(x, start=1):
        delta = xk - mean           # deviation from the running mean: small
        mean += delta / T(k)        # updated running mean
        m2 += delta * (xk - mean)   # old x new deviation: never negative
    return m2 / T(x.size - 1)


def kahan_sum(values):
    """Kahan compensated summation: error bound O(eps), independent of n."""
    values = np.asarray(values)
    T = values.dtype.type
    total, c = T(0), T(0)           # c: the low-order bits lost so far
    for v in values:
        y = v - c                   # re-inject what was lost last time
        t = total + y               # big + small: low bits of y drop off...
        c = (t - total) - y         # ...and are recovered algebraically
        total = t
    return total


def two_pass_kahan_variance(x):
    """Two-pass algorithm: subtract the mean first, then sum the squared
    deviations.  Both passes use Kahan summation."""
    x = np.asarray(x)
    T = x.dtype.type
    mean = kahan_sum(x) / T(x.size)     # pass 1: compensated mean
    d = x - mean                        # centred data: the offset is gone
    return kahan_sum(d * d) / T(x.size - 1)   # pass 2: small squares


def recursive_sum_checkpoints(values, checkpoints):
    """Plain left-to-right running sum, as a streaming loop computes it;
    the error bound grows like O(n eps)."""
    partial = np.cumsum(values, dtype=values.dtype)   # strictly sequential
    return np.array([partial[n - 1] for n in checkpoints])


def kahan_sum_checkpoints(values, checkpoints):
    """Kahan running sum, recorded at the requested prefix lengths."""
    T = values.dtype.type
    total, c, out, wanted = T(0), T(0), [], set(checkpoints)
    for n, v in enumerate(values, start=1):
        y = v - c
        t = total + y
        c = (t - total) - y
        total = t
        if n in wanted:
            out.append(total)
    return np.array(out)


def exact_variance(x) -> float:
    """Exact sample variance of the stored floats, rounded once at the end.

    Every IEEE 754 number is a ratio p / 2^k, so after scaling by a common
    power of two the data are integers, and Python's big integers make the
    textbook formula exact.
    """
    ratios = [float(v).as_integer_ratio() for v in np.ravel(x)]  # p_i / q_i
    D = max(q for _, q in ratios)       # common power-of-two denominator
    a = [p * (D // q) for p, q in ratios]   # x_i = a_i / D, a_i integers
    n, s1, s2 = len(a), sum(a), sum(v * v for v in a)
    # one correctly rounded division at the very end
    return float(Fraction(n * s2 - s1 * s1, n * (n - 1) * D * D))


def exact_sum(values) -> float:
    """Correctly rounded sum (Shewchuk's algorithm, via math.fsum)."""
    return math.fsum(np.asarray(values, dtype=np.float64).tolist())
