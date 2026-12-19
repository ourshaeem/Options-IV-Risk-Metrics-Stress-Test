# Stress Test 1 - Implied volatility root finding

Stopping rule for every solver: |C_BS(sigma) - C_mkt| < 1e-12 (float64). *Iterations* = number of update steps sigma_n -> sigma_n+1 (Brent: SciPy's count).

- **Regime A: ATM call**: S = 580, K = 580, T = 30/365, r = 4.5%, sigma_true = 18%, sigma0 = 50%, C_mkt = 13.0184092770, Vega(sigma0) = 66.02
- **Regime B: deep OTM call**: S = 580, K = 720, T = 14/365, r = 4.5%, sigma_true = 42%, sigma0 = 15%, C_mkt = 0.0758116981, Vega(sigma0) = 1.337e-10

## Table 1 - Solver comparison

| Regime | Solver | Iterations | \|C_BS - C_mkt\| | \|sigma - sigma_true\| | Status | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| A: ATM call | Bisection | 48 | 1.71e-13 | 2.66e-15 | converged |  |
| A: ATM call | Newton-Raphson | 3 | 0 | 2.78e-17 | converged |  |
| A: ATM call | Hybrid | 3 | 0 | 2.78e-17 | converged | 0 bisection + 3 Newton steps |
| A: ATM call | Brent (SciPy) | 6 | 0 | 1.94e-16 | converged |  |
| B: deep OTM call | Bisection | 42 | 7.86e-13 | 4.70e-13 | converged |  |
| B: deep OTM call | Newton-Raphson | 2 | NaN | NaN | diverged | sigma -> -inf |
| B: deep OTM call | Hybrid | 10 | 5.33e-15 | 1.72e-15 | converged | 1 bisection + 9 Newton steps |
| B: deep OTM call | Brent (SciPy) | 20 | 4.44e-16 | 2.22e-16 | converged |  |

## IEEE 754 exceptions: flagged, not trapped

Newton on Regime B with `np.errstate(all='raise')` stops immediately with:

    FloatingPointError: underflow encountered in exp

It is raised at n = 1: f(sigma0) = -0.0758117 and Vega(sigma0) = 1.337e-10 give sigma1 = 5.669e+08; there d1 = 5.551e+07, so exp(-d1^2/2) = exp(-1.54e+15) underflows and Vega = 0. With the default (`'ignore'`, i.e. IEEE 754 default handling) the same code runs on: the next step divides by 0 (sigma2 = -inf), and the residual at sigma2 is NaN - no error is ever raised.

## Where exp(-d1^2/2) underflows

Smallest normal float64 = 2^-1022 = 2.225e-308; smallest subnormal = 2^-1074 = 4.941e-324. exp(-d1^2/2) is subnormal for |d1| > 37.6403 and rounds to exactly 0.0 for |d1| > 38.6040.

| d1 | exp(-d1^2/2) | IEEE 754 class |
| ---: | ---: | :--- |
| 10 | 1.929e-22 | normal |
| 20 | 1.384e-87 | normal |
| 30 | 3.694e-196 | normal |
| 37 | 5.314e-298 | normal |
| 37.64 | 2.251e-308 | normal |
| 37.65 | 1.545e-308 | subnormal |
| 38 | 2.75e-314 | subnormal |
| 38.6 | 4.941e-324 | subnormal |
| 38.61 | 0 | zero (underflow) |
| 40 | 0 | zero (underflow) |

## Table 2 - Synthetic option chain (25 strikes x 14 expiries, sigma0 = 15%)

Options whose time value is below $0.005 are treated as not quoted.

| Market | Solver | Quoted | Converged | Diverged (NaN/inf) | Other failures | Median iters | Max iters | Max \|sigma err\| |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| calm (ATM IV 18%) | Newton-Raphson (unguarded) | 181 | 165 | 16 | 0 | 4 | 13 | 1.40e-12 |
| calm (ATM IV 18%) | Hybrid | 181 | 181 | 0 | 0 | 5 | 12 | 1.40e-12 |
| stressed (ATM IV 40%) | Newton-Raphson (unguarded) | 266 | 144 | 122 | 0 | 5 | 11 | 1.97e-14 |
| stressed (ATM IV 40%) | Hybrid | 266 | 266 | 0 | 0 | 6 | 12 | 6.92e-13 |

Figures: `figures/fig1_iv_convergence.png`, `figures/fig2_option_chain_newton_vs_hybrid.png`
