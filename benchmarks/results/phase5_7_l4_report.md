# Phase 5–7 L4 Road Traffic & 49t Heavy Truck Benchmark Report

## Per-Scenario Results (49t Articulated Tractor-Semitrailer, 20.5m Envelope)

| Scenario | Method | Goal | Coll | BndOK | MinAgClear(m) | MinBndClear(m) | MaxHitch(deg) | MaxAy(m/s²) | MaxOfftrack(m) | P50(ms) | P95(ms) | FiltMod |
|---|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| highway_merge_60kph | NonInteractive-CVMM-TruckMPC | YES | no | YES | 11.35 | 0.60 | 0.8 | 0.76 | 0.12 | 99.49 | 159.81 | 0 |
| highway_merge_60kph | Interactive-Bilevel-TruckMPC | YES | no | YES | 11.35 | 0.60 | 0.8 | 0.76 | 0.12 | 88.55 | 166.36 | 0 |
| highway_merge_60kph | SafetyFiltered-Interactive-TruckMPC | YES | no | YES | 11.35 | 0.60 | 0.8 | 0.76 | 0.12 | 164.92 | 248.43 | 0 |
| lead_brake_cutin_70kph | NonInteractive-CVMM-TruckMPC | YES | no | YES | 1.03 | 0.85 | 0.6 | 0.58 | 0.09 | 135.49 | 190.26 | 0 |
| lead_brake_cutin_70kph | Interactive-Bilevel-TruckMPC | YES | no | YES | 1.03 | 0.85 | 0.6 | 0.58 | 0.09 | 139.26 | 156.44 | 0 |
| lead_brake_cutin_70kph | SafetyFiltered-Interactive-TruckMPC | YES | no | YES | 1.03 | 0.85 | 0.6 | 0.58 | 0.09 | 148.02 | 164.06 | 0 |
| unprotected_intersection | NonInteractive-CVMM-TruckMPC | YES | no | YES | 6.48 | 3.13 | 0.4 | 0.22 | 0.07 | 49.60 | 51.07 | 0 |
| unprotected_intersection | Interactive-Bilevel-TruckMPC | YES | no | YES | 6.38 | 3.23 | 0.0 | 0.00 | 0.00 | 60.75 | 84.18 | 0 |
| unprotected_intersection | SafetyFiltered-Interactive-TruckMPC | YES | no | YES | 6.38 | 3.23 | 0.0 | 0.00 | 0.00 | 85.36 | 86.15 | 0 |
| truck_right_turn_vru | NonInteractive-CVMM-TruckMPC | YES | no | YES | 0.90 | 4.16 | 30.9 | 1.42 | 4.62 | 74.32 | 83.58 | 0 |
| truck_right_turn_vru | Interactive-Bilevel-TruckMPC | YES | no | YES | 0.90 | 4.16 | 30.9 | 1.42 | 4.62 | 52.87 | 77.43 | 0 |
| truck_right_turn_vru | SafetyFiltered-Interactive-TruckMPC | YES | no | YES | 0.90 | 4.16 | 30.9 | 1.42 | 4.62 | 53.73 | 74.34 | 0 |
| truck_curved_road_offtracking | NonInteractive-CVMM-TruckMPC | YES | no | YES | N/A | 1.17 | 3.9 | 1.09 | 0.61 | 47.63 | 206.28 | 0 |
| truck_curved_road_offtracking | Interactive-Bilevel-TruckMPC | YES | no | YES | N/A | 1.17 | 3.9 | 1.09 | 0.61 | 50.97 | 198.58 | 0 |
| truck_curved_road_offtracking | SafetyFiltered-Interactive-TruckMPC | YES | no | YES | N/A | 1.17 | 3.9 | 1.09 | 0.61 | 51.78 | 213.21 | 0 |
| mixed_urban_arterial | NonInteractive-CVMM-TruckMPC | YES | no | YES | 0.86 | 3.48 | 1.1 | 0.40 | 0.17 | 62.93 | 64.50 | 0 |
| mixed_urban_arterial | Interactive-Bilevel-TruckMPC | YES | no | YES | 1.02 | 3.47 | 0.7 | 0.22 | 0.11 | 82.27 | 85.84 | 0 |
| mixed_urban_arterial | SafetyFiltered-Interactive-TruckMPC | YES | no | YES | 1.02 | 3.47 | 0.7 | 0.22 | 0.11 | 85.36 | 90.30 | 0 |

## Interactive Competence (Counterfactual Response Verification)

- Adjacent vehicle accel when Ego truck merges into lane: `-5.148 m/s²` (yield prob `0.98`)
- Adjacent vehicle accel when Ego truck stays in own lane: `-0.416 m/s²`
- Counterfactual response delta: **`4.733 m/s²`**
