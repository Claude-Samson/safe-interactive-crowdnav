# Phase 0–2 Interactive MPC Benchmark Report

## Per-Scenario Comparison

| Scenario | N | Method | Goal | Coll | MinClear(m) | NavT(s) | P50(ms) | P95(ms) | P99(ms) | MaxKKT | FB% | AuditPass% |
|---|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| head_on_1 | 1 | MPC-CVMM | YES | no | 0.072 | 6.75 | 2.34 | 4.53 | 5.19 | 0.00e+00 | 0.0% | 100.0% |
| head_on_1 | 1 | Bilevel-QP-SQP | YES | no | 0.080 | 6.50 | 9.02 | 16.81 | 19.11 | 4.75e-11 | 0.0% | 100.0% |
| head_on_1 | 1 | Bilevel-QP-RTI | YES | no | 0.080 | 6.50 | 5.02 | 5.47 | 5.55 | 4.77e-11 | 0.0% | 100.0% |
| head_on_1 | 1 | Bilevel-SOCP-SQP | YES | no | 0.080 | 6.50 | 9.69 | 17.62 | 20.41 | 1.16e-10 | 0.0% | 100.0% |
| head_on_1 | 1 | Cpp-Bilevel-QP-SQP | YES | no | 0.080 | 6.50 | 0.03 | 0.06 | 0.06 | 6.47e-16 | 0.0% | 100.0% |
| head_on_1 | 1 | Cpp-Bilevel-QP-RTI | YES | no | 0.080 | 6.50 | 0.02 | 0.03 | 0.03 | 6.62e-16 | 0.0% | 100.0% |
| crossing_2 | 2 | MPC-CVMM | YES | no | 0.593 | 6.75 | 1.31 | 3.51 | 3.55 | 0.00e+00 | 0.0% | 100.0% |
| crossing_2 | 2 | Bilevel-QP-SQP | YES | no | 0.593 | 6.75 | 11.42 | 23.17 | 23.27 | 6.24e-11 | 0.0% | 100.0% |
| crossing_2 | 2 | Bilevel-QP-RTI | YES | no | 0.593 | 6.75 | 9.48 | 9.84 | 9.91 | 6.24e-11 | 0.0% | 100.0% |
| crossing_2 | 2 | Bilevel-SOCP-SQP | YES | no | 0.593 | 6.75 | 15.91 | 32.20 | 32.55 | 8.56e-11 | 0.0% | 100.0% |
| crossing_2 | 2 | Cpp-Bilevel-QP-SQP | YES | no | 0.593 | 6.75 | 0.04 | 0.07 | 0.08 | 5.72e-16 | 0.0% | 100.0% |
| crossing_2 | 2 | Cpp-Bilevel-QP-RTI | YES | no | 0.593 | 6.75 | 0.04 | 0.04 | 0.04 | 5.72e-16 | 0.0% | 100.0% |
| narrow_corridor_3 | 3 | MPC-CVMM | YES | no | 0.069 | 7.25 | 3.80 | 6.67 | 7.49 | 0.00e+00 | 0.0% | 100.0% |
| narrow_corridor_3 | 3 | Bilevel-QP-SQP | YES | no | 0.080 | 7.25 | 63.84 | 100.61 | 124.93 | 6.30e-11 | 0.0% | 100.0% |
| narrow_corridor_3 | 3 | Bilevel-QP-RTI | YES | no | 0.080 | 7.25 | 30.06 | 30.58 | 31.05 | 6.30e-11 | 0.0% | 100.0% |
| narrow_corridor_3 | 3 | Bilevel-SOCP-SQP | YES | no | 0.080 | 7.25 | 71.03 | 145.31 | 178.75 | 3.29e-09 | 0.0% | 100.0% |
| narrow_corridor_3 | 3 | Cpp-Bilevel-QP-SQP | YES | no | 0.080 | 7.25 | 0.12 | 0.21 | 0.23 | 1.32e-15 | 0.0% | 100.0% |
| narrow_corridor_3 | 3 | Cpp-Bilevel-QP-RTI | YES | no | 0.080 | 7.25 | 0.10 | 0.23 | 2.33 | 1.37e-15 | 0.0% | 100.0% |
| circle_4 | 4 | MPC-CVMM | YES | no | 0.038 | 7.25 | 3.51 | 26.03 | 28.35 | 0.00e+00 | 0.0% | 100.0% |
| circle_4 | 4 | Bilevel-QP-SQP | YES | no | 0.080 | 7.25 | 38.94 | 229.81 | 350.15 | 5.58e-11 | 0.0% | 100.0% |
| circle_4 | 4 | Bilevel-QP-RTI | YES | no | 0.080 | 7.25 | 20.59 | 21.37 | 21.39 | 5.59e-11 | 0.0% | 100.0% |
| circle_4 | 4 | Bilevel-SOCP-SQP | YES | no | 0.080 | 7.25 | 43.33 | 254.22 | 278.27 | 1.88e-07 | 0.0% | 100.0% |
| circle_4 | 4 | Cpp-Bilevel-QP-SQP | YES | no | 0.080 | 7.25 | 0.12 | 0.57 | 0.61 | 5.33e-15 | 0.0% | 100.0% |
| circle_4 | 4 | Cpp-Bilevel-QP-RTI | YES | no | 0.080 | 7.25 | 0.06 | 0.07 | 0.08 | 9.77e-15 | 0.0% | 100.0% |
| circle_6 | 6 | MPC-CVMM | YES | no | 0.031 | 7.75 | 3.01 | 22.27 | 22.98 | 0.00e+00 | 0.0% | 96.8% |
| circle_6 | 6 | Bilevel-QP-SQP | YES | no | 0.080 | 7.25 | 66.11 | 183.75 | 254.92 | 5.42e-11 | 0.0% | 100.0% |
| circle_6 | 6 | Bilevel-QP-RTI | YES | no | 0.080 | 7.25 | 44.95 | 45.53 | 45.64 | 5.55e-11 | 0.0% | 100.0% |
| circle_6 | 6 | Bilevel-SOCP-SQP | YES | no | 0.080 | 7.25 | 100.68 | 235.48 | 376.40 | 1.02e-06 | 0.0% | 100.0% |
| circle_6 | 6 | Cpp-Bilevel-QP-SQP | YES | no | 0.080 | 7.25 | 0.24 | 0.54 | 3.12 | 6.66e-15 | 0.0% | 100.0% |
| circle_6 | 6 | Cpp-Bilevel-QP-RTI | YES | no | 0.080 | 7.25 | 0.13 | 0.15 | 0.15 | 5.11e-15 | 0.0% | 100.0% |

## Aggregate Summary by Method

| Method | Success | Collision | Mean P50(ms) | Max P95(ms) | Max P99(ms) | Worst KKT | Mean FB% |
|---|---:|---:|---:|---:|---:|---:|---:|
| MPC-CVMM | 5/5 | 0/5 | 2.79 | 26.03 | 28.35 | 0.00e+00 | 0.0% |
| Bilevel-QP-SQP | 5/5 | 0/5 | 37.87 | 229.81 | 350.15 | 6.30e-11 | 0.0% |
| Bilevel-QP-RTI | 5/5 | 0/5 | 22.02 | 45.53 | 45.64 | 6.30e-11 | 0.0% |
| Bilevel-SOCP-SQP | 5/5 | 0/5 | 48.13 | 254.22 | 376.40 | 1.02e-06 | 0.0% |
| Cpp-Bilevel-QP-SQP | 5/5 | 0/5 | 0.11 | 0.57 | 3.12 | 6.66e-15 | 0.0% |
| Cpp-Bilevel-QP-RTI | 5/5 | 0/5 | 0.07 | 0.23 | 2.33 | 9.77e-15 | 0.0% |
