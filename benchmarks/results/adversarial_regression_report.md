# Wave 6 (Deepening C): 16-Scenario Adversarial Long-Tail Regression Report

**Overall Gate**: PASS (16/16)

| # | Scenario | Cat | Gate | Goal | Coll | BndOK | MinAg(m) | MinBnd(m) | MaxHitch(deg) | MaxAy(m/s²) | P50(ms) | P95(ms) | FiltMod |
|---:|---|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | vru_sudden_reversal | VRU | PASS | YES | no | YES | 0.08 | N/A | 0.0 | 0.00 | 0.03 | 0.03 | 1 |
| 2 | vru_hesitate_dart | VRU | PASS | YES | no | YES | 0.08 | N/A | 0.0 | 0.00 | 0.02 | 0.02 | 1 |
| 3 | vru_pincer_squeeze | VRU | PASS | YES | no | YES | 0.05 | 0.08 | 0.0 | 0.00 | 0.04 | 0.08 | 6 |
| 4 | vru_blind_corner_emerge | VRU | PASS | YES | no | YES | 1.02 | 0.55 | 0.0 | 0.00 | 0.02 | 0.02 | 0 |
| 5 | vru_dense_8_crowd | VRU | PASS | YES | no | YES | 0.01 | N/A | 0.0 | 0.00 | 0.16 | 0.27 | 8 |
| 6 | vru_noncooperative_cv | VRU | PASS | YES | no | YES | 0.07 | N/A | 0.0 | 0.00 | 0.02 | 0.02 | 2 |
| 7 | truck_lead_ebrake_60kph | TRUCK_49T | PASS | stop | no | YES | 1.08 | 1.73 | 0.0 | 0.00 | 0.08 | 0.10 | 22 |
| 8 | truck_lead_ebrake_75kph | TRUCK_49T | PASS | stop | no | YES | 1.69 | 1.73 | 0.0 | 0.00 | 0.08 | 0.09 | 25 |
| 9 | truck_aggressive_refuse_merge | TRUCK_49T | PASS | YES | no | YES | 1.04 | 0.26 | 1.2 | 1.53 | 0.11 | 0.17 | 0 |
| 10 | truck_sudden_cutin_close | TRUCK_49T | PASS | YES | no | YES | 11.71 | 1.73 | 0.0 | 0.00 | 0.08 | 0.08 | 16 |
| 11 | truck_intersection_runner | TRUCK_49T | PASS | YES | no | YES | 7.51 | 3.23 | 0.0 | 0.00 | 0.07 | 0.08 | 1 |
| 12 | truck_tight_turn_curb_vru | TRUCK_49T | PASS | YES | no | YES | 2.04 | 4.62 | 35.7 | 1.64 | 0.15 | 0.16 | 2 |
| 13 | truck_narrow_scurve_curb | TRUCK_49T | PASS | YES | no | YES | N/A | 1.99 | 3.0 | 0.76 | 0.10 | 0.11 | 0 |
| 14 | truck_highspeed_evasive_75 | TRUCK_49T | PASS | stop | no | YES | 2.38 | 1.73 | 0.0 | 0.00 | 0.09 | 0.11 | 15 |
| 15 | truck_double_crosswalk_vru | TRUCK_49T | PASS | YES | no | YES | 0.96 | 3.59 | 3.2 | 0.54 | 0.14 | 0.22 | 14 |
| 16 | truck_minco_nominal_track | TRUCK_49T | PASS | YES | no | YES | 8.93 | 1.36 | 0.3 | 0.28 | 0.09 | 0.10 | 0 |
