# 49t Heavy Truck Long-Horizon SQP-RTI Backend Integration Report (N = 8..56)

Closed-loop 60 km/h highway merge with 2 surrounding vehicles, 8-circle multi-body envelope, and continuous RSS safety filter.

- **End-to-End Scaling Exponent (`full_condensing`)**: `beta = 1.60`
- **End-to-End Scaling Exponent (`sparse_riccati`)**: `beta = 0.91`
- **Empirical End-to-End Crossover (`sparse_riccati` < `full_condensing`)**: `N* = 48` (auto-switch threshold calibrated to `N >= 45`)

| N | Horizon(s) | Config Backend | Active Kernel | Total P50 (ms) | Total P95 (ms) | QP P50 (ms) | Goal | Coll | MinVeh(m) | MinBnd(m) |
|---:|---:|---|---|---:|---:|---:|:---:|:---:|---:|---:|
| 8 | 2.0 | `full_condensing` | FullCondensing-GI | 0.116 | 0.179 | 0.006 | YES | no | 1.73 | 1.32 |
| 8 | 2.0 | `sparse_riccati` | Sparse-Riccati-IPM | 0.349 | 0.399 | 0.315 | YES | no | 1.73 | 1.32 |
| 8 | 2.0 | `auto` | FullCondensing-GI | 0.110 | 0.118 | 0.006 | YES | no | 1.73 | 1.32 |
| 16 | 4.0 | `full_condensing` | FullCondensing-GI | 0.255 | 0.269 | 0.020 | YES | no | 1.73 | 1.32 |
| 16 | 4.0 | `sparse_riccati` | Sparse-Riccati-IPM | 0.657 | 0.866 | 0.597 | YES | no | 1.73 | 1.32 |
| 16 | 4.0 | `auto` | FullCondensing-GI | 0.253 | 0.265 | 0.020 | YES | no | 1.73 | 1.32 |
| 24 | 6.0 | `full_condensing` | FullCondensing-GI | 0.463 | 0.506 | 0.049 | YES | no | 1.73 | 1.32 |
| 24 | 6.0 | `sparse_riccati` | Sparse-Riccati-IPM | 0.946 | 1.626 | 0.847 | YES | no | 1.73 | 1.32 |
| 24 | 6.0 | `auto` | FullCondensing-GI | 0.456 | 0.491 | 0.047 | YES | no | 1.73 | 1.32 |
| 32 | 8.0 | `full_condensing` | FullCondensing-GI | 0.911 | 0.978 | 0.145 | YES | no | 1.73 | 1.32 |
| 32 | 8.0 | `sparse_riccati` | Sparse-Riccati-IPM | 1.229 | 1.884 | 1.105 | YES | no | 1.73 | 1.32 |
| 32 | 8.0 | `auto` | FullCondensing-GI | 0.898 | 0.974 | 0.143 | YES | no | 1.73 | 1.32 |
| 40 | 10.0 | `full_condensing` | FullCondensing-GI | 1.294 | 1.440 | 0.243 | YES | no | 1.73 | 1.32 |
| 40 | 10.0 | `sparse_riccati` | Sparse-Riccati-IPM | 1.461 | 2.448 | 1.306 | YES | no | 1.73 | 1.32 |
| 40 | 10.0 | `auto` | FullCondensing-GI | 1.278 | 1.423 | 0.245 | YES | no | 1.73 | 1.32 |
| 48 | 12.0 | `full_condensing` | FullCondensing-GI | 1.760 | 1.980 | 0.385 | YES | no | 1.73 | 1.32 |
| 48 | 12.0 | `sparse_riccati` | Sparse-Riccati-IPM | 1.742 | 2.778 | 1.558 | YES | no | 1.73 | 1.32 |
| 48 | 12.0 | `auto` | Sparse-Riccati-IPM | 1.772 | 2.827 | 1.581 | YES | no | 1.73 | 1.32 |
| 56 | 14.0 | `full_condensing` | FullCondensing-GI | 2.442 | 2.729 | 0.568 | YES | no | 1.73 | 1.32 |
| 56 | 14.0 | `sparse_riccati` | Sparse-Riccati-IPM | 2.120 | 2.873 | 1.906 | YES | no | 1.73 | 1.32 |
| 56 | 14.0 | `auto` | Sparse-Riccati-IPM | 2.030 | 2.858 | 1.821 | YES | no | 1.73 | 1.32 |
