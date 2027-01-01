# Phase 5–7 L4 Road Traffic & 49t Heavy Truck Benchmark Report

## Per-Scenario Results (49t Articulated Tractor-Semitrailer, 20.5m Envelope)

| Scenario | Method | Goal | Coll | BndOK | MinAgClear(m) | MinBndClear(m) | MaxHitch(deg) | MaxAy(m/s²) | MaxOfftrack(m) | P50(ms) | P95(ms) | FiltMod |
|---|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| highway_merge_60kph | NonInteractive-CVMM-TruckMPC | YES | no | YES | 11.35 | 0.60 | 0.8 | 0.76 | 0.12 | 70.46 | 75.75 | 0 |
| highway_merge_60kph | Interactive-Bilevel-TruckMPC | YES | no | YES | 11.35 | 0.60 | 0.8 | 0.76 | 0.12 | 83.85 | 152.79 | 0 |
| highway_merge_60kph | SafetyFiltered-Interactive-TruckMPC | YES | no | YES | 11.35 | 0.60 | 0.8 | 0.76 | 0.12 | 81.95 | 124.90 | 0 |
| highway_merge_60kph | Cpp-Truck-Bilevel-SQP | YES | no | YES | 11.37 | 1.22 | 0.8 | 0.79 | 0.13 | 0.21 | 0.30 | 0 |
| highway_merge_60kph | Cpp-Truck-Bilevel-RTI | YES | no | YES | 11.37 | 1.22 | 0.8 | 0.79 | 0.13 | 0.11 | 0.18 | 0 |
| lead_brake_cutin_70kph | NonInteractive-CVMM-TruckMPC | YES | no | YES | 1.03 | 0.85 | 0.6 | 0.58 | 0.09 | 83.32 | 102.23 | 0 |
| lead_brake_cutin_70kph | Interactive-Bilevel-TruckMPC | YES | no | YES | 1.03 | 0.85 | 0.6 | 0.58 | 0.09 | 90.56 | 93.31 | 0 |
| lead_brake_cutin_70kph | SafetyFiltered-Interactive-TruckMPC | YES | no | YES | 1.03 | 0.85 | 0.6 | 0.58 | 0.09 | 90.99 | 94.97 | 0 |
| lead_brake_cutin_70kph | Cpp-Truck-Bilevel-SQP | YES | no | YES | 12.05 | 1.33 | 0.0 | 0.00 | 0.00 | 0.10 | 0.83 | 17 |
| lead_brake_cutin_70kph | Cpp-Truck-Bilevel-RTI | YES | no | YES | 12.05 | 1.33 | 0.0 | 0.00 | 0.00 | 0.09 | 0.10 | 17 |
| unprotected_intersection | NonInteractive-CVMM-TruckMPC | YES | no | YES | 6.48 | 3.13 | 0.4 | 0.22 | 0.07 | 32.09 | 33.10 | 0 |
| unprotected_intersection | Interactive-Bilevel-TruckMPC | YES | no | YES | 6.38 | 3.23 | 0.0 | 0.00 | 0.00 | 38.43 | 39.32 | 0 |
| unprotected_intersection | SafetyFiltered-Interactive-TruckMPC | YES | no | YES | 6.38 | 3.23 | 0.0 | 0.00 | 0.00 | 38.45 | 38.91 | 0 |
| unprotected_intersection | Cpp-Truck-Bilevel-SQP | YES | no | YES | 6.42 | 3.23 | 0.0 | 0.00 | 0.00 | 0.10 | 0.22 | 0 |
| unprotected_intersection | Cpp-Truck-Bilevel-RTI | YES | no | YES | 6.41 | 3.23 | 0.0 | 0.00 | 0.00 | 0.08 | 0.09 | 0 |
| truck_right_turn_vru | NonInteractive-CVMM-TruckMPC | YES | no | YES | 0.90 | 4.16 | 30.9 | 1.42 | 4.62 | 36.93 | 37.73 | 0 |
| truck_right_turn_vru | Interactive-Bilevel-TruckMPC | YES | no | YES | 0.90 | 4.16 | 30.9 | 1.42 | 4.62 | 47.09 | 48.00 | 0 |
| truck_right_turn_vru | SafetyFiltered-Interactive-TruckMPC | YES | no | YES | 0.90 | 4.16 | 30.9 | 1.42 | 4.62 | 47.93 | 48.83 | 0 |
| truck_right_turn_vru | Cpp-Truck-Bilevel-SQP | YES | no | YES | 1.01 | 4.46 | 31.8 | 1.55 | 4.75 | 0.93 | 1.62 | 0 |
| truck_right_turn_vru | Cpp-Truck-Bilevel-RTI | YES | no | YES | 1.02 | 4.49 | 33.1 | 1.65 | 4.92 | 0.15 | 0.16 | 0 |
| truck_curved_road_offtracking | NonInteractive-CVMM-TruckMPC | YES | no | YES | N/A | 1.17 | 3.9 | 1.09 | 0.61 | 33.26 | 123.23 | 0 |
| truck_curved_road_offtracking | Interactive-Bilevel-TruckMPC | YES | no | YES | N/A | 1.17 | 3.9 | 1.09 | 0.61 | 33.89 | 121.99 | 0 |
| truck_curved_road_offtracking | SafetyFiltered-Interactive-TruckMPC | YES | no | YES | N/A | 1.17 | 3.9 | 1.09 | 0.61 | 34.11 | 128.70 | 0 |
| truck_curved_road_offtracking | Cpp-Truck-Bilevel-SQP | YES | no | YES | N/A | 2.64 | 3.7 | 1.05 | 0.58 | 0.23 | 0.29 | 0 |
| truck_curved_road_offtracking | Cpp-Truck-Bilevel-RTI | YES | no | YES | N/A | 2.64 | 3.7 | 1.04 | 0.57 | 0.11 | 0.11 | 0 |
| mixed_urban_arterial | NonInteractive-CVMM-TruckMPC | YES | no | YES | 0.86 | 3.48 | 1.1 | 0.40 | 0.17 | 43.39 | 45.23 | 0 |
| mixed_urban_arterial | Interactive-Bilevel-TruckMPC | YES | no | YES | 1.02 | 3.47 | 0.7 | 0.22 | 0.11 | 55.72 | 58.42 | 0 |
| mixed_urban_arterial | SafetyFiltered-Interactive-TruckMPC | YES | no | YES | 1.02 | 3.47 | 0.7 | 0.22 | 0.11 | 55.59 | 59.82 | 0 |
| mixed_urban_arterial | Cpp-Truck-Bilevel-SQP | YES | no | YES | 1.75 | 3.59 | 1.7 | 0.52 | 0.27 | 0.34 | 1.33 | 3 |
| mixed_urban_arterial | Cpp-Truck-Bilevel-RTI | YES | no | YES | 1.75 | 3.59 | 1.7 | 0.53 | 0.27 | 0.12 | 0.15 | 3 |

## Interactive Competence (Counterfactual Response Verification)

- Adjacent vehicle accel when Ego truck merges into lane: `-5.148 m/s²` (yield prob `0.98`)
- Adjacent vehicle accel when Ego truck stays in own lane: `-0.416 m/s²`
- Counterfactual response delta: **`4.733 m/s²`**
