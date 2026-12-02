NC-SGLM, 384 evaluations of the stochastic gradient per step, h = 2^-9, T = 1e5 per chain, 32 chains: maximal bias of the posterior means and largest relative variance error over the coordinates against NUTS, with 2 standard errors, and running time of the run.

| | RC-SGLM | SC-SGLM | IC-SGLM | CC-SGLM | SGLM |
|---|---|---|---|---|---|
| maximal bias | 0.000391 ± 0.0003 | 0.00111 ± 0.0003 | 0.00138 ± 0.0003 | 0.000723 ± 0.0003 | 0.00301 ± 0.0002 |
| variance error | 0.00274 ± 0.0006 | 0.00571 ± 0.0006 | 0.00909 ± 0.0004 | 0.00532 ± 0.0005 | 0.0312 ± 0.0006 |
| running time (min) | 11.1 | 11.4 | 11.2 | 8.0 | 6.8 |
