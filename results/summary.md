# Consolidated findings (slide 10, measured)

| Financial task | Numerical hazard | Naive failure (measured) | Robust fix | Measured improvement |
| :--- | :--- | :--- | :--- | :--- |
| Black-Scholes implied volatility | Vega -> 0: exp(-d1^2/2) underflows for \|d1\| > 38.6 | Newton: sigma_2 = -inf, residual NaN at n = 2; 122 of 266 chain options fail (stressed market) | Safeguarded Newton-bisection hybrid; Brent as derivative-free check | Converges in 10 iterations (residual 5.33e-15); 0 of 266 chain failures |
| Sample variance and volatility (risk-metric inputs) | Catastrophic cancellation in sum(x^2) - (sum x)^2 / n | float32 at $10,000: s^2 = -13.11 (volatility NaN); float64 at offset 1e9: s^2 = 0 | Welford online update; two-pass with Kahan summation | Welford float32 at $10,000: rel. error 2.2e-05; two-pass float64: <= 2.6e-15 |
| Minimum-variance portfolio weights | Ill-conditioned Sigma: kappa_2 = 34,068 at rho = 0.9999 | 0.01% noise moves weights by \|\|dw\|\| = 16.4; weights +2415% SPY / -2297% IVV; 18% of noisy Sigma not positive definite | 5% shrinkage towards mu*I + factorisation solve (no explicit inverse) | kappa_2 635x lower; \|\|dw\|\| 25,034x smaller |

Environment: Python 3.13.5, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, macOS-27.0.1-arm64-arm-64bit-Mach-O
