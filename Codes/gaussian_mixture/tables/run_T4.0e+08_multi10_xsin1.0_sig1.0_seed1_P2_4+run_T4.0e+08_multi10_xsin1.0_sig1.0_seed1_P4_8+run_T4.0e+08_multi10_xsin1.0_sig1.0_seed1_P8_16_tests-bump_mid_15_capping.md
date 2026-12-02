Capping probability of RC-SGLM under 1e+08 exact samples of pi (capping_multi10_xsin1.0_sig1.0_seed1.csv), and bias of SGLM / bias of RC-SGLM for bump_mid_15 with 2 standard errors, pooled over run_T4.0e+08_multi10_xsin1.0_sig1.0_seed1_P2_4, run_T4.0e+08_multi10_xsin1.0_sig1.0_seed1_P4_8, run_T4.0e+08_multi10_xsin1.0_sig1.0_seed1_P8_16.

| gradients per step | row | h = 2^-1 | h = 2^-1.5 | h = 2^-2 | h = 2^-2.5 | h = 2^-3 | h = 2^-3.5 | h = 2^-4 |
|---|---|---|---|---|---|---|---|---|
| 4 | capping probability, RC-SGLM (P = 2) | 3.0e-01 | 2.3e-01 | 1.6e-01 | 1.1e-01 | 6.7e-02 | 3.8e-02 | 1.9e-02 |
| 4 | SGLM (P = 4) / RC-SGLM (P = 2) | 0.675 ± 0.0003 | 0.635 ± 0.0005 | 0.773 ± 0.001 | 1.06 ± 0.002 | 1.51 ± 0.005 | 2.32 ± 0.02 | 3.97 ± 0.08 |
| 8 | capping probability, RC-SGLM (P = 4) | 1.6e-01 | 9.2e-02 | 4.7e-02 | 2.0e-02 | 6.7e-03 | 1.5e-03 | 1.8e-04 |
| 8 | SGLM (P = 8) / RC-SGLM (P = 4) | 0.67 ± 0.0006 | 0.932 ± 0.002 | 1.77 ± 0.007 | 3.58 ± 0.04 | 7.57 ± 0.2 | 14.5 ± 0.9 | 21.9 ± 3 |
| 16 | capping probability, RC-SGLM (P = 8) | 3.4e-02 | 9.6e-03 | 1.4e-03 | 9.0e-05 | 2.1e-06 | 3.2e-08 | 5.1e-10 |
| 16 | SGLM (P = 16) / RC-SGLM (P = 8) | 0.948 ± 0.002 | 2.37 ± 0.01 | 5.27 ± 0.1 | 8.41 ± 0.4 | 10.8 ± 0.9 | 12.2 ± 2 | 15.5 ± 4 |
