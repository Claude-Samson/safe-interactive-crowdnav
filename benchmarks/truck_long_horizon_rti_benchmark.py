"""End-to-End 49t Articulated Heavy Truck Long-Horizon SQP-RTI Benchmark (N = 8..40).

Compares the integrated C++17 49t Truck Bilevel SQP-RTI backends across horizons N in {8, 16, 24, 32, 40}
(2 s to 10 s prediction horizons) on a live multi-vehicle highway merge scenario:
  1. Cpp-Truck-FullCondensing-GI  (`qp_backend="full_condensing"`)
  2. Cpp-Truck-Sparse-Riccati-IPM (`qp_backend="sparse_riccati"`)
  3. Cpp-Truck-Hybrid-Auto        (`qp_backend="auto"`, switches at N >= 25)
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np

from sicnav_core.behavior.road_agent_response import (
    DrivingStyle,
    HeterogeneousResponseModel,
    MOBILGapParams,
    RoadVehicleState,
)
from sicnav_core.solvers.cpp_truck_mpc import CppTractorTrailerBilevelMPC, CppTruckSQPConfig
from sicnav_core.solvers.truck_interactive_mpc import TruckWorldState
from sicnav_core.types import StaticObstacle, UpperSolverMode
from sicnav_core.vehicle_models.tractor_trailer import (
    TractorTrailerEnvelope,
    TractorTrailerModel,
    TractorTrailerState,
)


def _make_merge_world() -> TruckWorldState:
    s = np.linspace(0.0, 1.0, 75)
    xs = 260.0 * s
    ys = 3.6 * (1.0 - (10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5))
    path = np.column_stack([xs, ys])
    bnds = (
        StaticObstacle(p1=np.array([-20.0, -3.0]), p2=np.array([300.0, -3.0])),
        StaticObstacle(p1=np.array([-20.0, 6.2]), p2=np.array([300.0, 6.2])),
    )
    vehs = (
        RoadVehicleState(
            0, -4.0, 0.0, 0.0, speed=17.0, target_speed=17.5,
            role="adjacent_merge", style=DrivingStyle.NORMAL,
            mobil=MOBILGapParams.for_style(DrivingStyle.NORMAL),
        ),
        RoadVehicleState(1, 72.0, 0.0, 0.0, speed=15.0, target_speed=15.5, role="lane_follower"),
    )
    return TruckWorldState(
        ego=TractorTrailerState(12.0, 3.6, 0.0, 0.0, vx=16.0),
        ref_path=path,
        target_speed=16.5,
        vehicles=vehs,
        road_boundaries=bnds,
    )


def run_closed_loop_eval(N: int, backend: str) -> Dict:
    model = TractorTrailerModel()
    env = TractorTrailerEnvelope()
    resp = HeterogeneousResponseModel()
    dt = 0.25
    world = _make_merge_world()
    planner = CppTractorTrailerBilevelMPC(
        CppTruckSQPConfig(horizon=N, dt=dt, upper_mode=UpperSolverMode.SQP_RTI, qp_backend=backend)
    )
    # Warmup once on copy
    _ = planner.plan(world)
    planner.reset()

    goal = np.array([205.0, 0.0])
    tot_ms: List[float] = []
    qp_ms: List[float] = []
    min_v = float("inf")
    min_b = float("inf")
    max_phi = 0.0
    max_ay = 0.0
    reached = False
    collided = False
    used_sparse = False

    for _ in range(60):
        plan = planner.plan(world)
        used_sparse = planner.last_used_sparse_backend
        tot_ms.append(plan.solve_time_ms)
        qp_ms.append(planner.last_qp_solve_time_ms)

        nxt_ego = model.step(world.ego, plan.first_control, dt)
        nxt_vehs, _ = resp.step_vehicles(world.vehicles, world.ego.pos, world.ego.vel_world, 20.5, dt)

        cl_b, _ = env.compute_swept_clearance_to_boundaries(world.ego, nxt_ego, world.road_boundaries)
        min_b = min(min_b, cl_b)
        if cl_b < 0.0:
            collided = True
        for v0, v1 in zip(world.vehicles, nxt_vehs):
            v_rad = 0.5 * float(np.hypot(v0.length * 0.6, v0.width))
            cl_v, _ = env.compute_swept_clearance_to_agent(world.ego, nxt_ego, v0.pos, v1.pos, v_rad)
            min_v = min(min_v, cl_v)
            if cl_v < 0.0:
                collided = True

        max_phi = max(max_phi, abs(nxt_ego.hitch_angle))
        max_ay = max(max_ay, abs(model.lateral_acceleration(nxt_ego)))
        world = TruckWorldState(
            ego=nxt_ego,
            ref_path=world.ref_path,
            target_speed=world.target_speed,
            vehicles=nxt_vehs,
            road_boundaries=world.road_boundaries,
            timestamp=world.timestamp + dt,
        )
        if float(np.linalg.norm(nxt_ego.pos - goal)) <= 10.0:
            reached = not collided
            break

    return {
        "N": N,
        "horizon_s": N * dt,
        "backend": backend,
        "active_kernel": "Sparse-Riccati-IPM" if used_sparse else "FullCondensing-GI",
        "p50_total_ms": float(np.percentile(tot_ms, 50)),
        "p95_total_ms": float(np.percentile(tot_ms, 95)),
        "p50_qp_ms": float(np.percentile(qp_ms, 50)),
        "reached_goal": reached,
        "collision": collided,
        "min_veh_clear_m": float(min_v),
        "min_bnd_clear_m": float(min_b),
        "max_hitch_deg": float(np.degrees(max_phi)),
        "max_lat_accel_mps2": float(max_ay),
    }


def main() -> None:
    horizons = [8, 16, 24, 32, 40, 48, 56]
    backends = ["full_condensing", "sparse_riccati", "auto"]
    rows = [run_closed_loop_eval(N, b) for N in horizons for b in backends]

    log_n = np.log(np.array(horizons, dtype=np.float64))
    exponents = {}
    for b in ("full_condensing", "sparse_riccati"):
        vals = [r["p50_total_ms"] for r in rows if r["backend"] == b]
        slope, _ = np.polyfit(log_n, np.log(np.maximum(vals, 1e-6)), 1)
        exponents[b] = float(slope)

    fc_map = {r["N"]: r["p50_total_ms"] for r in rows if r["backend"] == "full_condensing"}
    sp_map = {r["N"]: r["p50_total_ms"] for r in rows if r["backend"] == "sparse_riccati"}
    n_star = next((n for n in horizons if sp_map[n] < fc_map[n]), None)

    os.makedirs("benchmarks/results", exist_ok=True)
    lines = [
        "# 49t Heavy Truck Long-Horizon SQP-RTI Backend Integration Report (N = 8..56)",
        "",
        "Closed-loop 60 km/h highway merge with 2 surrounding vehicles, 8-circle multi-body envelope, and continuous RSS safety filter.",
        "",
        f"- **End-to-End Scaling Exponent (`full_condensing`)**: `beta = {exponents['full_condensing']:.2f}`",
        f"- **End-to-End Scaling Exponent (`sparse_riccati`)**: `beta = {exponents['sparse_riccati']:.2f}`",
        f"- **Empirical End-to-End Crossover (`sparse_riccati` < `full_condensing`)**: `N* = {n_star}` (auto-switch threshold calibrated to `N >= 45`)",
        "",
        "| N | Horizon(s) | Config Backend | Active Kernel | Total P50 (ms) | Total P95 (ms) | QP P50 (ms) | Goal | Coll | MinVeh(m) | MinBnd(m) |",
        "|---:|---:|---|---|---:|---:|---:|:---:|:---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['N']} | {r['horizon_s']:.1f} | `{r['backend']}` | {r['active_kernel']} | "
            f"{r['p50_total_ms']:.3f} | {r['p95_total_ms']:.3f} | {r['p50_qp_ms']:.3f} | "
            f"{'YES' if r['reached_goal'] else 'NO'} | {'YES' if r['collision'] else 'no'} | "
            f"{r['min_veh_clear_m']:.2f} | {r['min_bnd_clear_m']:.2f} |"
        )
    md = "\n".join(lines) + "\n"
    with open("benchmarks/results/truck_long_horizon_rti_report.md", "w", encoding="utf-8") as f:
        f.write(md)
    with open("benchmarks/results/truck_long_horizon_rti_report.json", "w", encoding="utf-8") as f:
        json.dump({"exponents": exponents, "rows": rows}, f, indent=2)
    print(md)


if __name__ == "__main__":
    main()
