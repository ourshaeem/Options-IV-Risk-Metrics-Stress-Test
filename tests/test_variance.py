"""Stress Test 2: variance algorithms, Kahan summation and the exact reference."""
import statistics
from fractions import Fraction

import numpy as np
import pytest

from quantstress.variance import (exact_variance, kahan_sum, naive_variance,
                                  recursive_sum_checkpoints, two_pass_kahan_variance,
                                  welford_variance)

rng = np.random.default_rng(30100)
Z = rng.standard_normal(10_000)


def rel(value, exact):
    return abs(float(value) - exact) / exact


def test_exact_variance_small_example():
    assert exact_variance(np.array([1.0, 2.0, 3.0, 4.0])) == 5 / 3


def test_exact_variance_agrees_with_rational_arithmetic():
    x = rng.normal(1e6, 3.0, size=300)
    reference = float(statistics.variance([Fraction(v) for v in x]))   # exact rationals
    assert exact_variance(x) == reference


@pytest.mark.parametrize("offset", [0.0, 1e4, 1e8, 1e9])
def test_stable_algorithms_survive_large_offsets(offset):
    x = offset + Z
    exact = exact_variance(x)
    assert rel(welford_variance(x), exact) < 1e-7
    assert rel(two_pass_kahan_variance(x), exact) < 1e-14
    assert rel(np.var(x, ddof=1), exact) < 1e-14


def test_naive_formula_collapses_at_large_offset():
    x = 1e8 + Z
    assert rel(naive_variance(x), exact_variance(x)) > 0.1   # no correct digits left
    assert naive_variance(1e9 + Z) == 0.0                     # total cancellation


def test_naive_float32_variance_goes_negative():
    x = (10_000 + Z).astype(np.float32)
    s2 = naive_variance(x)
    assert s2 < 0
    with np.errstate(invalid="ignore"):
        assert np.isnan(np.sqrt(s2))                          # volatility = NaN
    assert rel(welford_variance(x), exact_variance(x)) < 1e-4


def test_algorithms_keep_the_input_precision():
    x32 = (100 + Z[:100]).astype(np.float32)
    for fn in (naive_variance, welford_variance, two_pass_kahan_variance):
        assert isinstance(fn(x32), np.float32)


def test_kahan_removes_summation_drift_in_float32():
    tenth = np.full(100_000, 0.1, dtype=np.float32)
    exact = 100_000 * float(np.float32(0.1))                  # exact sum of the stored values
    recursive = recursive_sum_checkpoints(tenth, [tenth.size])[0]
    assert rel(recursive, exact) > 1e-4                       # recursive sum drifts
    assert rel(kahan_sum(tenth), exact) < 1e-7                # Kahan: within one rounding
