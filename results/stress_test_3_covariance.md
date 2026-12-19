# Stress Test 3 - Covariance conditioning and minimum-variance weights

Assets SPY, QQQ, IVV; vols 18.0%, 23.4%, 18.1%; corr(QQQ, market factor) = 0.85; shrinkage alpha = 0.05; noise eps = 0.0001 (relative, symmetric, every entry); 500 trials per rho (median reported).

## Table 6 - Conditioning, weight stability and leverage

| rho(SPY,IVV) | kappa2(raw) | kappa2(shrunk) | median \|\|dw\|\| raw | median \|\|dw\|\| shrunk | raw weights [SPY, QQQ, IVV] | shrunk weights [SPY, QQQ, IVV] | raw gross leverage | noisy Sigma not PD | observed amplification |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5000 | 5.6 | 5.0 | 0.0001148 | 9.8e-05 | [+52%, -3%, +51%] | [+50%, +0%, +49%] | 1.1x | 0% | 2 |
| 0.8000 | 15.7 | 12.1 | 0.0002833 | 0.00021 | [+58%, -14%, +56%] | [+55%, -8%, +53%] | 1.3x | 0% | 3 |
| 0.9500 | 66.8 | 29.7 | 0.0009049 | 0.00039 | [+65%, -20%, +54%] | [+58%, -11%, +53%] | 1.4x | 0% | 10 |
| 0.9900 | 339.4 | 46.4 | 0.005342 | 0.00056 | [+88%, -21%, +33%] | [+60%, -12%, +52%] | 1.4x | 0% | 56 |
| 0.9990 | 3,405.6 | 52.9 | 0.2741 | 0.00064 | [+328%, -21%, -206%] | [+60%, -12%, +52%] | 5.6x | 0% | 707 |
| 0.9999 | 34,068.2 | 53.7 | 16.39 | 0.00065 | [+2415%, -19%, -2297%] | [+60%, -12%, +52%] | 47.3x | 18% | 4,916 |

At rho = 0.9999 shrinkage lowers kappa2 by 635x and the median weight swing by 25,034x. Theoretical cap on kappa2(shrunk) as lambda_min -> 0: 53.8. 'Observed amplification' = (||dw|| / ||w||) / eps; perturbation theory bounds it by roughly kappa2.

## Model-risk check

Weights optimised at rho = 0.9999 but held when the true correlation is 0.999 (annualised volatility): raw 16.65% expected -> 24.55% realised; shrunk 17.88% expected -> 17.88% realised; true optimum 17.72%.

Figure: `figures/fig5_covariance_conditioning.png`
