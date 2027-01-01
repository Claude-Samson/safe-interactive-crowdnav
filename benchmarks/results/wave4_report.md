# Wave 4 Benchmark Report (C++ RTI + Phase 3 Multi-Modal + Phase 4 Safety Filter)

| Scenario | Method | Goal | Coll | MinSweptClear(m) | NavT(s) | P50(ms) | P95(ms) | FilterMod | FB |
|---|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| head_on_1 | Cpp-Bilevel-RTI | YES | no | 0.047 | 6.50 | 0.03 | 0.03 | 0 (0.0%) | 0 |
| head_on_1 | MultiModal-Cpp-RTI | YES | no | 0.208 | 7.25 | 1.32 | 2.03 | 0 (0.0%) | 0 |
| head_on_1 | SafetyFiltered-MultiModal-RTI | YES | no | 0.208 | 7.25 | 1.28 | 1.35 | 0 (0.0%) | 0 |
| crossing_2 | Cpp-Bilevel-RTI | YES | no | 0.587 | 6.75 | 0.03 | 0.04 | 0 (0.0%) | 0 |
| crossing_2 | MultiModal-Cpp-RTI | YES | no | 0.587 | 6.75 | 2.18 | 2.27 | 0 (0.0%) | 0 |
| crossing_2 | SafetyFiltered-MultiModal-RTI | YES | no | 0.587 | 6.75 | 2.15 | 2.23 | 0 (0.0%) | 0 |
| narrow_corridor_3 | Cpp-Bilevel-RTI | YES | no | 0.036 | 7.25 | 0.05 | 0.06 | 0 (0.0%) | 0 |
| narrow_corridor_3 | MultiModal-Cpp-RTI | YES | no | 0.063 | 7.50 | 3.27 | 3.45 | 0 (0.0%) | 0 |
| narrow_corridor_3 | SafetyFiltered-MultiModal-RTI | YES | no | 0.074 | 7.75 | 3.28 | 3.37 | 2 (6.5%) | 0 |
| sudden_cross_2 | Cpp-Bilevel-RTI | YES | no | 0.740 | 6.25 | 0.03 | 0.04 | 0 (0.0%) | 0 |
| sudden_cross_2 | MultiModal-Cpp-RTI | YES | no | 0.737 | 6.25 | 2.15 | 2.24 | 0 (0.0%) | 0 |
| sudden_cross_2 | SafetyFiltered-MultiModal-RTI | YES | no | 0.737 | 6.25 | 2.16 | 2.27 | 0 (0.0%) | 0 |
| circle_6 | Cpp-Bilevel-RTI | YES | no | 0.059 | 7.25 | 0.10 | 0.11 | 0 (0.0%) | 0 |
| circle_6 | MultiModal-Cpp-RTI | YES | no | 0.038 | 9.25 | 5.86 | 6.29 | 0 (0.0%) | 0 |
| circle_6 | SafetyFiltered-MultiModal-RTI | YES | no | 0.061 | 9.00 | 5.80 | 6.00 | 3 (8.3%) | 0 |
