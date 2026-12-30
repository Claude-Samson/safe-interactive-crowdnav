# Phase 0–2 Interactive MPC Benchmark Report

## Per-Scenario Comparison

| Scenario | N | Method | Goal | Coll | MinClear(m) | NavT(s) | P50(ms) | P95(ms) | P99(ms) | MaxKKT | FB% | AuditPass% |
|---|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| head_on_1 | 1 | MPC-CVMM | YES | no | 0.072 | 6.75 | 2.26 | 3.49 | 3.73 | 0.00e+00 | 0.0% | 100.0% |
| head_on_1 | 1 | Bilevel-QP-SQP | YES | no | 0.080 | 6.50 | 9.22 | 17.77 | 20.40 | 4.75e-11 | 0.0% | 100.0% |
| head_on_1 | 1 | Bilevel-QP-RTI | YES | no | 0.080 | 6.50 | 5.29 | 5.64 | 5.96 | 4.77e-11 | 0.0% | 100.0% |
| head_on_1 | 1 | Bilevel-SOCP-SQP | YES | no | 0.080 | 6.50 | 9.88 | 18.76 | 21.03 | 1.16e-10 | 0.0% | 100.0% |
| head_on_1 | 1 | Monolithic-KKT-IPOPT | YES | no | 0.080 | 7.75 | 79.31 | 109.98 | 144.31 | 8.84e-05 | 6.5% | 100.0% |
| crossing_2 | 2 | MPC-CVMM | YES | no | 0.593 | 6.75 | 1.30 | 3.64 | 3.80 | 0.00e+00 | 0.0% | 100.0% |
| crossing_2 | 2 | Bilevel-QP-SQP | YES | no | 0.593 | 6.75 | 11.84 | 23.75 | 23.79 | 6.24e-11 | 0.0% | 100.0% |
| crossing_2 | 2 | Bilevel-QP-RTI | YES | no | 0.593 | 6.75 | 9.81 | 10.40 | 10.63 | 6.24e-11 | 0.0% | 100.0% |
| crossing_2 | 2 | Bilevel-SOCP-SQP | YES | no | 0.593 | 6.75 | 12.60 | 25.04 | 25.21 | 8.56e-11 | 0.0% | 100.0% |
| crossing_2 | 2 | Monolithic-KKT-IPOPT | YES | no | 0.590 | 6.75 | 245.26 | 294.89 | 302.96 | 5.03e-05 | 0.0% | 100.0% |
| narrow_corridor_3 | 3 | MPC-CVMM | YES | no | 0.069 | 7.25 | 2.97 | 5.24 | 5.90 | 0.00e+00 | 0.0% | 100.0% |
| narrow_corridor_3 | 3 | Bilevel-QP-SQP | YES | no | 0.080 | 7.25 | 45.76 | 72.89 | 89.09 | 6.30e-11 | 0.0% | 100.0% |
| narrow_corridor_3 | 3 | Bilevel-QP-RTI | YES | no | 0.080 | 7.25 | 21.74 | 22.50 | 22.68 | 6.30e-11 | 0.0% | 100.0% |
| narrow_corridor_3 | 3 | Bilevel-SOCP-SQP | YES | no | 0.080 | 7.25 | 51.48 | 104.92 | 129.38 | 3.29e-09 | 0.0% | 100.0% |
| narrow_corridor_3 | 3 | Monolithic-KKT-IPOPT | YES | no | 0.052 | 18.25 | 808.86 | 908.19 | 1230.64 | 9.93e-05 | 50.7% | 100.0% |
| circle_4 | 4 | MPC-CVMM | YES | no | 0.038 | 7.25 | 2.77 | 19.33 | 21.52 | 0.00e+00 | 0.0% | 100.0% |
| circle_4 | 4 | Bilevel-QP-SQP | YES | no | 0.080 | 7.25 | 38.89 | 226.49 | 245.53 | 5.58e-11 | 0.0% | 100.0% |
| circle_4 | 4 | Bilevel-QP-RTI | YES | no | 0.080 | 7.25 | 20.73 | 21.64 | 21.71 | 5.59e-11 | 0.0% | 100.0% |
| circle_4 | 4 | Bilevel-SOCP-SQP | YES | no | 0.080 | 7.25 | 42.61 | 251.66 | 274.20 | 1.88e-07 | 0.0% | 100.0% |
| circle_6 | 6 | MPC-CVMM | YES | no | 0.031 | 7.75 | 3.04 | 22.75 | 23.18 | 0.00e+00 | 0.0% | 96.8% |
| circle_6 | 6 | Bilevel-QP-SQP | YES | no | 0.080 | 7.25 | 65.85 | 160.46 | 250.97 | 5.42e-11 | 0.0% | 100.0% |
| circle_6 | 6 | Bilevel-QP-RTI | YES | no | 0.080 | 7.25 | 34.82 | 35.52 | 35.88 | 5.55e-11 | 0.0% | 100.0% |
| circle_6 | 6 | Bilevel-SOCP-SQP | YES | no | 0.080 | 7.25 | 76.27 | 177.77 | 285.75 | 1.02e-06 | 0.0% | 100.0% |

## Aggregate Summary by Method

| Method | Success | Collision | Mean P50(ms) | Max P95(ms) | Max P99(ms) | Worst KKT | Mean FB% |
|---|---:|---:|---:|---:|---:|---:|---:|
| MPC-CVMM | 5/5 | 0/5 | 2.47 | 22.75 | 23.18 | 0.00e+00 | 0.0% |
| Bilevel-QP-SQP | 5/5 | 0/5 | 34.31 | 226.49 | 250.97 | 6.30e-11 | 0.0% |
| Bilevel-QP-RTI | 5/5 | 0/5 | 18.48 | 35.52 | 35.88 | 6.30e-11 | 0.0% |
| Bilevel-SOCP-SQP | 5/5 | 0/5 | 38.57 | 251.66 | 285.75 | 1.02e-06 | 0.0% |
| Monolithic-KKT-IPOPT | 3/3 | 0/3 | 377.81 | 908.19 | 1230.64 | 9.93e-05 | 19.0% |
