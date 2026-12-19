#!/usr/bin/env python3
"""Run all three stress tests and regenerate every table (results/) and figure (figures/).

    python run_all.py

Everything is deterministic (fixed seed 30100), so the numbers in results/ are
exactly the ones quoted in the report.
"""
from __future__ import annotations

import platform
import time

import matplotlib
import numpy as np
import scipy

from quantstress.experiments import covariance_experiment, iv_experiment, variance_experiment
from quantstress.experiments.common import RESULTS, md_table, sci, write_json, write_text


def synthesis_table(s1: dict, s2: dict, s3: dict) -> str:
    headers = ["Financial task", "Numerical hazard", "Naive failure (measured)",
               "Robust fix", "Measured improvement"]
    rows = [
        ["Black-Scholes implied volatility",
         "Vega -> 0: exp(-d1^2/2) underflows for |d1| > 38.6",
         f"Newton: sigma_2 = -inf, residual NaN at n = {s1['newton_otm_iters']}; "
         f"{s1['chain_newton_failures']} of {s1['chain_quoted']} chain options fail (stressed market)",
         "Safeguarded Newton-bisection hybrid; Brent as derivative-free check",
         f"Converges in {s1['hybrid_otm_iters']} iterations (residual "
         f"{sci(s1['hybrid_otm_residual'])}); {s1['chain_hybrid_failures']} of "
         f"{s1['chain_quoted']} chain failures"],
        ["Sample variance and volatility (risk-metric inputs)",
         "Catastrophic cancellation in sum(x^2) - (sum x)^2 / n",
         f"float32 at $10,000: s^2 = {s2['naive_f32_10000']:.2f} (volatility NaN); "
         f"float64 at offset 1e9: s^2 = {s2['naive_f64_1e9']:g}",
         "Welford online update; two-pass with Kahan summation",
         f"Welford float32 at $10,000: rel. error {sci(s2['welford_f32_10000_err'], 1)}; "
         f"two-pass float64: <= {sci(s2['two_pass_f64_worst_err'], 1)}"],
        ["Minimum-variance portfolio weights",
         f"Ill-conditioned Sigma: kappa_2 = {s3['kappa_raw_9999']:,.0f} at rho = 0.9999",
         f"0.01% noise moves weights by ||dw|| = {s3['swing_raw_9999']:.1f}; weights "
         f"{s3['w_raw_9999'][0]:+.0%} SPY / {s3['w_raw_9999'][2]:+.0%} IVV; "
         f"{s3['not_pd_9999']:.0%} of noisy Sigma not positive definite",
         "5% shrinkage towards mu*I + factorisation solve (no explicit inverse)",
         f"kappa_2 {s3['kappa_ratio']:,.0f}x lower; ||dw|| {s3['swing_ratio']:,.0f}x smaller"],
    ]
    return md_table(headers, rows, ["l"] * 5)


def main() -> None:
    start = time.perf_counter()
    s1 = iv_experiment.run()
    s2 = variance_experiment.run()
    s3 = covariance_experiment.run()
    env = (f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
           f"Matplotlib {matplotlib.__version__}, {platform.platform()}")
    summary = "\n\n".join(["# Consolidated findings (slide 10, measured)", synthesis_table(s1, s2, s3),
                           f"Environment: {env}"])
    write_text(RESULTS / "summary.md", summary)
    write_json(RESULTS / "summary.json", {"stress_test_1": s1, "stress_test_2": s2,
                                          "stress_test_3": s3, "environment": env})
    print(summary)
    print(f"\nAll experiments finished in {time.perf_counter() - start:.1f} s. "
          "Tables: results/   Figures: figures/")


if __name__ == "__main__":
    main()
