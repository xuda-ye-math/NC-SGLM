NC-SGLD, 384 evaluations of the stochastic gradient per step, h = 2^-9, T = 1e5 per chain, 32 chains: maximal bias of the posterior means and largest relative variance error over the coordinates against NUTS, with 2 standard errors, and running time of the run.

| | RC-SGLD | SC-SGLD | IC-SGLD | CC-SGLD | SGLD |
|---|---|---|---|---|---|
| maximal bias | 0.00309 ± 0.0003 | 0.00318 ± 0.0003 | 0.00304 ± 0.0003 | 0.00291 ± 0.0003 | 0.0059 ± 0.0003 |
| variance error | 0.0249 ± 0.0005 | 0.0249 ± 0.0004 | 0.0254 ± 0.0003 | 0.0251 ± 0.0004 | 0.0527 ± 0.0005 |
| running time (min) | 14.8 | 14.8 | 14.7 | 9.6 | 6.8 |
