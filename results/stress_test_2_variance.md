# Stress Test 2 - Catastrophic cancellation in the sample variance

Data: z ~ N(0, 1), n = 10,000, seed 30100; exact sample variance of z = 1.018863. Each cell shows the computed s^2 and, in brackets, its relative error against the exact variance of the stored data (exact integer arithmetic).

## Table 3 - float64, data = offset + z

| Offset | kappa | Naive one-pass | Welford | Two-pass + Kahan | Naive correct digits | Predicted 15.95 - 2 log10(kappa) | Naive granularity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1e4 | 9.91e+03 | 1.01886 (1.7e-08) | 1.01886 (3.6e-13) | 1.01886 (0) | 7.8 | 8.0 | 1.22e-08 |
| 1e6 | 9.91e+05 | 1.0187 (1.6e-04) | 1.01886 (3.3e-11) | 1.01886 (2.2e-16) | 3.8 | 4.0 | 0.0002 |
| 1e8 | 9.91e+07 | 1.63856 (6.1e-01) | 1.01886 (3.2e-09) | 1.01886 (0) | 0.2 | 0.0 | 1.64 |
| 1e9 | 9.91e+08 | 0 (1.0e+00) | 1.01886 (7.3e-09) | 1.01886 (2.6e-15) | 0.0 | 0.0 | 210 |

np.var(x, ddof=1) (NumPy's own two-pass algorithm) has a worst relative error of 2.6e-15 over the whole sweep.

## Table 4 - float32 at S&P-500-scale price levels

| Level | Exact s^2 | Naive (float32) | Naive volatility sqrt(s^2) | Welford (float32) | Two-pass + Kahan (float32) | Naive granularity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| $100 | 1.018863 | 1.0185 (3.5e-04) | 1.0092 | 1.018865 (1.0e-06) | 1.018864 (7.6e-08) | 0.0008001 |
| $1,000 | 1.018864 | 1.0241 (5.1e-03) | 1.0120 | 1.018856 (7.7e-06) | 1.018864 (2.5e-08) | 0.1024 |
| $5,000 | 1.018860 | 3.2771 (2.2e+00) | 1.8103 | 1.018906 (4.5e-05) | 1.018860 (5.3e-08) | 1.639 |
| $10,000 | 1.018863 | -13.1085 (1.4e+01) | NaN | 1.018886 (2.2e-05) | 1.018863 (6.2e-08) | 6.554 |

## Table 5 - float32 running sum of 2,000,000 prices ($580 +- $2)

Relative error of the sum; float32 unit roundoff u = 5.96e-08.

| n | Recursive (np.cumsum) | Pairwise (np.sum) | Kahan |
| :--- | ---: | ---: | ---: |
| 100 | 1.16e-07 | 4.84e-08 | 1.90e-08 |
| 1,000 | 1.71e-07 | 4.46e-08 | 4.46e-08 |
| 10,000 | 1.56e-06 | 4.56e-09 | 4.56e-09 |
| 100,000 | 1.63e-06 | 2.98e-08 | 2.98e-08 |
| 250,000 | 4.81e-04 | 3.28e-08 | 3.28e-08 |
| 500,000 | 3.42e-03 | 3.56e-08 | 3.56e-08 |
| 1,000,000 | 5.16e-03 | 3.91e-08 | 3.91e-08 |
| 2,000,000 | 1.24e-03 | 4.83e-08 | 4.83e-08 |

Figures: `figures/fig3_variance_cancellation.png`, `figures/fig4_summation_drift.png`
