# Options Implied Volatility & Risk Metrics: a floating-point and numerical-stability stress test

CSc 30100 Scientific Programming & Numerical Issues · Fall 2026 · Shaeem Rockcliffe

Three standard quantitative-finance computations are exact in real arithmetic but fragile
in IEEE 754 floating point. This project reproduces each failure and explains it with
numerical analysis (conditioning, cancellation, underflow, convergence order). It then
measures how much accuracy and stability a robust algorithm recovers.

| Stress test | Naive method: measured failure | Robust method: measured result |
|---|---|---|
| 1. Black-Scholes implied volatility | Newton-Raphson on a deep OTM call: Vega underflows to 0, sigma goes to -inf, the residual is NaN at iteration 2. Fails on 122 of 266 options in a stressed option chain. | Safeguarded Newton-bisection hybrid: converges in 10 iterations (residual 5.3e-15) with 0 failures on the chain |
| 2. Sample variance / volatility | One-pass formula sum(x^2) - (sum x)^2/n: s^2 = -13.11 in float32 at a $10,000 price level, so volatility = NaN | Welford: relative error 2.2e-5 in float32. Two-pass + Kahan: at most 2.6e-15 in float64 |
| 3. Minimum-variance portfolio weights | kappa_2(Sigma) = 34,068 at rho(SPY, IVV) = 0.9999. Noise of 0.01% moves the weights by 16.4, i.e. 1,640 percentage points | 5% shrinkage: kappa_2 = 53.7 and the weight swing is 0.00065, 25,034 times smaller |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py                          # every table and figure, about 2 seconds
python -m pytest                           # 52 tests, under 1 second
python tools/make_code_screenshots.py      # code images for the report (add --dark)
```

`run_all.py` is deterministic (seed 30100), so the numbers in `results/` are exactly
the numbers quoted in the report.

## Project layout

```
quantstress/
  black_scholes.py      Black-Scholes call price, Vega, no-arbitrage bounds, IEEE class
  iv_solvers.py         bisection, unguarded Newton, safeguarded hybrid, Brent
  variance.py           naive one-pass, Welford, Kahan, two-pass, exact reference
  portfolio.py          SPY/QQQ/IVV covariance, kappa_2, min-variance weights, shrinkage
  plotting.py           shared, colour-blind-safe figure style
  experiments/
    iv_experiment.py          Stress Test 1  -> fig1, fig2, results/stress_test_1_*
    variance_experiment.py    Stress Test 2  -> fig3, fig4, results/stress_test_2_*
    covariance_experiment.py  Stress Test 3  -> fig5, results/stress_test_3_*
run_all.py              runs all three and writes results/summary.md (slide 10)
tests/                  52 pytest tests: correctness and documented failure modes
tools/make_code_screenshots.py   renders code regions to PNG for the report
results/                generated tables (Markdown, CSV, JSON)
figures/                generated figures (PNG, 220 dpi)
report_assets/          code screenshots used in the report
```

## Where each slide lives in the code

| Slide | Content | Code and output |
|---|---|---|
| 3 | Black-Scholes, Vega, Newton update, underflow | `black_scholes.py`, `iv_solvers.newton_iv` |
| 4 | Solver comparison and convergence plot | `experiments/iv_experiment.py` -> `figures/fig1_iv_convergence.png`, Table 1 |
| 5 | Safeguarded hybrid, Brent | `iv_solvers.hybrid_iv`, `iv_solvers.brent_iv` |
| 6-7 | Naive vs Welford vs two-pass + Kahan | `variance.py` -> `figures/fig3_variance_cancellation.png`, `fig4_summation_drift.png` |
| 8-9 | Conditioning, shrinkage, 0.01% perturbation test | `portfolio.py` -> `figures/fig5_covariance_conditioning.png`, Table 6 |
| 10 | Consolidated findings | `results/summary.md` |
| (new) | The same failures across a 350-option chain | `iv_experiment.chain_sweep` -> `figures/fig2_option_chain_newton_vs_hybrid.png` |

## Method notes

- **Ground truth is exact.** The reference variance is computed in exact integer
  arithmetic on the numbers actually stored (`variance.exact_variance`), so every
  reported error belongs to the algorithm, not to the reference. Option prices are
  generated from a known sigma_true, so forward errors |sigma - sigma_true| are measurable.
- **Errors are measured in float64.** Under NumPy 2's promotion rules (NEP 50),
  `float32_value - python_float` is computed in float32, which would round the
  measured error itself away. Results are converted with `float()` first.
- **Iterations** means the number of update steps sigma_n -> sigma_n+1. Counting price
  evaluations instead gives one more: "4 iterations" for Newton at the money.
- **Synthetic data.** Prices, option chains and covariance matrices are generated from
  documented models (see each module), not downloaded market data.
- **Machine dependence.** The naive formula's output is rounding noise, so its exact
  value (for example -13.11) can differ with CPU or NumPy version, because the summation
  order changes. The failure itself is reproducible. All other numbers are stable.

## References

- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002.
- D. Goldberg, "What every computer scientist should know about floating-point arithmetic," *ACM Computing Surveys* 23(1), 1991.
- IEEE Std 754-2019, *IEEE Standard for Floating-Point Arithmetic*.
- B. P. Welford, "Note on a method for calculating corrected sums of squares and products," *Technometrics* 4(3), 1962.
- W. Kahan, "Further remarks on reducing truncation errors," *Communications of the ACM* 8(1), 1965.
- T. F. Chan, G. H. Golub, R. J. LeVeque, "Algorithms for computing the sample variance: analysis and recommendations," *The American Statistician* 37(3), 1983.
- R. P. Brent, *Algorithms for Minimization without Derivatives*, Prentice-Hall, 1973.
- S. Manaster, G. Koehler, "The calculation of implied variances from the Black-Scholes model: a note," *Journal of Finance* 37(1), 1982.
- O. Ledoit, M. Wolf, "A well-conditioned estimator for large-dimensional covariance matrices," *Journal of Multivariate Analysis* 88(2), 2004.
- F. Black, M. Scholes, "The pricing of options and corporate liabilities," *Journal of Political Economy* 81(3), 1973.
