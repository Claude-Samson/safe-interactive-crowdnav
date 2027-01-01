# Wave 6 (Deepening D): Long-Horizon (N = 4..40) Sparse vs Full-Condensing OCP Scaling Report

Benchmark problem: Actively constrained 49t Articulated Heavy Truck 8D LTV-OCP (`nx=8, nu=2`, actuator/state box bounds + 4 stage linear safety inequalities per step).

- **Empirical Crossover (`Cpp-Sparse-Riccati-IPM` < `Cpp-FullCondensing-GI`)**: `N* = 40`
- **Empirical Crossover (`HPIPM-OCP` < `Cpp-FullCondensing-GI`)**: `N* = >40`

## Empirical Complexity Exponents (`t ~ N^beta`)

| Solver | Complexity Regime | Empirical Exponent `beta` |
|---|---|---:|
| Cpp-FullCondensing-GI | O(N^3) Dense Condensing + Dual Active-Set | **2.09** |
| Cpp-Sparse-Riccati-IPM | O(N) Stage-Wise Riccati Mehrotra-IPM (Native C++17) | **1.01** |
| HPIPM-OCP | O(N) BLASFEO/HPIPM Stage-Wise Riccati IPM | **0.93** |
| Sparse-OSQP | O(N) Sparse CSC LDL ADMM | **2.69** |
| Sparse-Clarabel | O(N) Sparse Interior-Point (Reference) | **1.10** |

## Head-to-Head Latency & Parity Across Horizons

| N | Vars | Solver | P50 (ms) | P95 (ms) | Mean Iters | Opt | `||u-u*||_inf` | RelObjErr | MaxPrimRes |
|---:|---:|---|---:|---:|---:|:---:|---:|---:|---:|
| 4 | 48 | Cpp-FullCondensing-GI | 0.010 | 0.014 | 4.7 | 10/10 | 3.84e-05 | 1.55e-10 | 7.11e-15 |
| 4 | 48 | Cpp-Sparse-Riccati-IPM | 0.077 | 0.083 | 12.5 | 10/10 | 6.12e-05 | 2.36e-10 | 7.11e-15 |
| 4 | 48 | HPIPM-OCP | 1.385 | 1.460 | 100.0 | 0/10 | 3.84e-05 | 1.55e-10 | 1.07e-14 |
| 4 | 48 | Sparse-OSQP | 0.132 | 0.140 | 50.0 | 10/10 | 3.84e-05 | 1.55e-10 | 7.11e-15 |
| 4 | 48 | Sparse-Clarabel | 0.230 | 0.281 | 10.4 | 10/10 | 0.00e+00 | 0.00e+00 | 1.25e-12 |
| 8 | 88 | Cpp-FullCondensing-GI | 0.028 | 0.036 | 9.2 | 10/10 | 1.09e-06 | 8.69e-11 | 1.42e-14 |
| 8 | 88 | Cpp-Sparse-Riccati-IPM | 0.147 | 0.165 | 13.1 | 10/10 | 4.21e-05 | 1.02e-09 | 7.11e-15 |
| 8 | 88 | HPIPM-OCP | 2.612 | 2.672 | 100.0 | 0/10 | 1.09e-06 | 8.69e-11 | 2.13e-14 |
| 8 | 88 | Sparse-OSQP | 0.292 | 0.301 | 75.0 | 10/10 | 1.09e-06 | 8.69e-11 | 1.42e-14 |
| 8 | 88 | Sparse-Clarabel | 0.450 | 0.469 | 10.0 | 10/10 | 0.00e+00 | 0.00e+00 | 3.80e-13 |
| 12 | 128 | Cpp-FullCondensing-GI | 0.056 | 0.083 | 10.5 | 10/10 | 2.35e-05 | 3.98e-10 | 2.84e-14 |
| 12 | 128 | Cpp-Sparse-Riccati-IPM | 0.186 | 0.196 | 11.1 | 10/10 | 2.24e-05 | 3.88e-10 | 2.84e-14 |
| 12 | 128 | HPIPM-OCP | 3.780 | 3.832 | 100.0 | 0/10 | 2.35e-05 | 3.98e-10 | 1.42e-14 |
| 12 | 128 | Sparse-OSQP | 0.611 | 0.705 | 130.0 | 10/10 | 2.35e-05 | 3.98e-10 | 2.84e-14 |
| 12 | 128 | Sparse-Clarabel | 0.697 | 0.792 | 10.2 | 10/10 | 0.00e+00 | 0.00e+00 | 2.89e-13 |
| 16 | 168 | Cpp-FullCondensing-GI | 0.098 | 0.112 | 11.6 | 10/10 | 9.60e-05 | 8.13e-11 | 2.84e-14 |
| 16 | 168 | Cpp-Sparse-Riccati-IPM | 0.268 | 0.298 | 12.4 | 10/10 | 9.19e-05 | 8.13e-11 | 2.84e-14 |
| 16 | 168 | HPIPM-OCP | 4.886 | 5.992 | 100.0 | 0/10 | 9.60e-05 | 8.13e-11 | 4.26e-14 |
| 16 | 168 | Sparse-OSQP | 2.059 | 2.369 | 365.0 | 10/10 | 9.60e-05 | 8.13e-11 | 5.68e-14 |
| 16 | 168 | Sparse-Clarabel | 0.957 | 1.003 | 11.0 | 10/10 | 0.00e+00 | 0.00e+00 | 1.16e-12 |
| 20 | 208 | Cpp-FullCondensing-GI | 0.163 | 0.174 | 12.1 | 10/10 | 8.40e-06 | 9.15e-11 | 2.84e-14 |
| 20 | 208 | Cpp-Sparse-Riccati-IPM | 0.351 | 0.388 | 13.2 | 10/10 | 8.38e-06 | 9.13e-11 | 2.84e-14 |
| 20 | 208 | HPIPM-OCP | 6.085 | 6.114 | 100.0 | 0/10 | 8.40e-06 | 9.14e-11 | 4.26e-14 |
| 20 | 208 | Sparse-OSQP | 1.937 | 2.387 | 292.5 | 10/10 | 8.40e-06 | 9.15e-11 | 4.26e-14 |
| 20 | 208 | Sparse-Clarabel | 1.201 | 1.251 | 11.1 | 10/10 | 0.00e+00 | 0.00e+00 | 1.38e-12 |
| 30 | 308 | Cpp-FullCondensing-GI | 0.512 | 0.521 | 22.0 | 10/10 | 1.25e-04 | 1.59e-10 | 8.53e-14 |
| 30 | 308 | Cpp-Sparse-Riccati-IPM | 0.573 | 0.635 | 14.5 | 10/10 | 1.25e-04 | 1.59e-10 | 3.96e-14 |
| 30 | 308 | HPIPM-OCP | 9.028 | 9.139 | 100.0 | 0/10 | 1.25e-04 | 1.58e-10 | 5.68e-14 |
| 30 | 308 | Sparse-OSQP | 27.209 | 28.078 | 2962.5 | 10/10 | 1.09e-03 | 4.24e-08 | 1.24e-04 |
| 30 | 308 | Sparse-Clarabel | 2.075 | 2.202 | 12.4 | 10/10 | 0.00e+00 | 0.00e+00 | 1.47e-12 |
| 40 | 408 | Cpp-FullCondensing-GI | 1.290 | 1.339 | 32.7 | 10/10 | 6.65e-05 | 8.20e-11 | 1.50e-13 |
| 40 | 408 | Cpp-Sparse-Riccati-IPM | 0.766 | 0.825 | 14.5 | 10/10 | 5.37e-05 | 8.16e-11 | 1.31e-11 |
| 40 | 408 | HPIPM-OCP | 11.896 | 12.086 | 100.0 | 0/10 | 6.64e-05 | 8.20e-11 | 8.53e-14 |
| 40 | 408 | Sparse-OSQP | 48.427 | 49.040 | 4000.0 | 10/10 | 1.08e-02 | 2.63e-07 | 5.32e-04 |
| 40 | 408 | Sparse-Clarabel | 2.819 | 3.178 | 12.5 | 10/10 | 0.00e+00 | 0.00e+00 | 1.42e-13 |
