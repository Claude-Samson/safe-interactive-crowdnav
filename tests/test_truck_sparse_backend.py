"""Tests for C++17 O(N) Sparse Riccati-IPM integrated into 49t Truck Bilevel SQP-RTI."""

from __future__ import annotations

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


def _make_highway_merge_world() -> TruckWorldState:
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


def test_truck_auto_routing_switches_at_long_horizon() -> None:
    """AUTO backend uses Full-Condensing GI for short N=8 and O(N) Sparse Riccati-IPM for N=48."""
    world = _make_highway_merge_world()

    p_short = CppTractorTrailerBilevelMPC(CppTruckSQPConfig(horizon=8, qp_backend="auto"))
    _ = p_short.plan(world)
    assert p_short.last_used_sparse_backend is False

    p_long = CppTractorTrailerBilevelMPC(CppTruckSQPConfig(horizon=48, qp_backend="auto"))
    _ = p_long.plan(world)
    assert p_long.last_used_sparse_backend is True

    p_force_sp = CppTractorTrailerBilevelMPC(CppTruckSQPConfig(horizon=8, qp_backend="sparse_riccati"))
    _ = p_force_sp.plan(world)
    assert p_force_sp.last_used_sparse_backend is True

    p_force_fc = CppTractorTrailerBilevelMPC(CppTruckSQPConfig(horizon=48, qp_backend="full_condensing"))
    _ = p_force_fc.plan(world)
    assert p_force_fc.last_used_sparse_backend is False


def test_truck_sparse_vs_full_condensing_control_parity_n8() -> None:
    """On identical non-interactive N=8 truck SQP-RTI subproblem, Sparse Riccati-IPM matches Full-Condensing GI."""
    world = _make_highway_merge_world()
    p_fc = CppTractorTrailerBilevelMPC(
        CppTruckSQPConfig(
            horizon=8,
            upper_mode=UpperSolverMode.SQP_RTI,
            interaction_mode="cvmm",
            qp_backend="full_condensing",
            enable_safety_filter=False,
        )
    )
    p_sp = CppTractorTrailerBilevelMPC(
        CppTruckSQPConfig(
            horizon=8,
            upper_mode=UpperSolverMode.SQP_RTI,
            interaction_mode="cvmm",
            qp_backend="sparse_riccati",
            enable_safety_filter=False,
        )
    )
    plan_fc = p_fc.plan(world)
    plan_sp = p_sp.plan(world)

    u_fc = np.array([c.as_array() for c in plan_fc.controls])
    u_sp = np.array([c.as_array() for c in plan_sp.controls])
    assert np.max(np.abs(u_fc - u_sp)) < 5e-3, f"Max control diff: {np.max(np.abs(u_fc - u_sp))}"


def test_truck_long_horizon_n32_closed_loop_merge_and_ebrake() -> None:
    """End-to-end closed-loop 49t truck planning at N=32 (8s horizon) with O(N) Sparse Riccati-IPM."""
    model = TractorTrailerModel()
    env = TractorTrailerEnvelope()
    resp = HeterogeneousResponseModel()
    dt = 0.25

    # 1. Closed-loop 60 km/h highway merge at N=32
    world = _make_highway_merge_world()
    planner = CppTractorTrailerBilevelMPC(
        CppTruckSQPConfig(horizon=32, dt=dt, upper_mode=UpperSolverMode.SQP_RTI, qp_backend="sparse_riccati")
    )
    goal = np.array([205.0, 0.0])
    reached = False
    times = []
    for _ in range(60):
        plan = planner.plan(world)
        assert planner.last_used_sparse_backend is True
        times.append(plan.solve_time_ms)
        nxt_ego = model.step(world.ego, plan.first_control, dt)
        nxt_vehs, _ = resp.step_vehicles(world.vehicles, world.ego.pos, world.ego.vel_world, 20.5, dt)

        cl_b, _ = env.compute_swept_clearance_to_boundaries(world.ego, nxt_ego, world.road_boundaries)
        assert cl_b >= 0.0, f"Curb intrusion at N=32: {cl_b}"
        for v0, v1 in zip(world.vehicles, nxt_vehs):
            v_rad = 0.5 * float(np.hypot(v0.length * 0.6, v0.width))
            cl_v, _ = env.compute_swept_clearance_to_agent(world.ego, nxt_ego, v0.pos, v1.pos, v_rad)
            assert cl_v >= 0.0, f"Vehicle collision at N=32: {cl_v}"

        assert abs(nxt_ego.hitch_angle) <= 0.80
        assert abs(model.lateral_acceleration(nxt_ego)) <= 2.7
        world = TruckWorldState(
            ego=nxt_ego,
            ref_path=world.ref_path,
            target_speed=world.target_speed,
            vehicles=nxt_vehs,
            road_boundaries=world.road_boundaries,
            timestamp=world.timestamp + dt,
        )
        if float(np.linalg.norm(nxt_ego.pos - goal)) <= 10.0:
            reached = True
            break

    assert reached, "49t truck failed to complete N=32 highway merge"
    assert float(np.percentile(times, 50)) < 3.0

    # 2. Closed-loop 75 km/h sudden -5.5 m/s^2 lead emergency brake at N=32
    xs = np.linspace(0.0, 300.0, 61)
    w_eb = TruckWorldState(
        ego=TractorTrailerState(10.0, 0.0, 0.0, 0.0, vx=20.8),
        ref_path=np.column_stack([xs, np.zeros_like(xs)]),
        target_speed=20.8,
        vehicles=(RoadVehicleState(0, 68.0, 0.0, 0.0, speed=20.8, target_speed=20.8),),
        road_boundaries=world.road_boundaries,
    )
    planner.reset()
    for k in range(34):
        plan = planner.plan(w_eb)
        nxt_ego = model.step(w_eb.ego, plan.first_control, dt)
        lv = w_eb.vehicles[0]
        a_l = -5.5 if k >= 2 else 0.0
        vn = max(0.0, lv.speed + a_l * dt)
        nxt_lv = lv.with_step(lv.x + 0.5 * (lv.speed + vn) * dt, lv.y, lv.yaw, vn)
        v_rad = 0.5 * float(np.hypot(lv.length * 0.6, lv.width))
        cl_v, _ = env.compute_swept_clearance_to_agent(w_eb.ego, nxt_ego, lv.pos, nxt_lv.pos, v_rad)
        assert cl_v >= 0.0, f"Rear-end collision in N=32 e-brake at k={k}: {cl_v}"
        w_eb = TruckWorldState(
            ego=nxt_ego,
            ref_path=w_eb.ref_path,
            target_speed=w_eb.target_speed,
            vehicles=(nxt_lv,),
            road_boundaries=w_eb.road_boundaries,
            timestamp=w_eb.timestamp + dt,
        )


def test_truck_long_horizon_n56_sparse_faster_than_full_condensing() -> None:
    """At N=56 (14s highway horizon, 560+ sparse vars), integrated O(N) Sparse Riccati-IPM beats O(N^3) Full-Condensing."""
    world = _make_highway_merge_world()
    p_fc = CppTractorTrailerBilevelMPC(
        CppTruckSQPConfig(horizon=56, upper_mode=UpperSolverMode.SQP_RTI, qp_backend="full_condensing")
    )
    p_sp = CppTractorTrailerBilevelMPC(
        CppTruckSQPConfig(horizon=56, upper_mode=UpperSolverMode.SQP_RTI, qp_backend="sparse_riccati")
    )
    # Warmup
    _ = p_fc.plan(world)
    _ = p_sp.plan(world)

    t_fc, t_sp = [], []
    for _ in range(5):
        p_fc.reset()
        p_sp.reset()
        t_fc.append(p_fc.plan(world).solve_time_ms)
        t_sp.append(p_sp.plan(world).solve_time_ms)

    assert float(np.median(t_sp)) < float(np.median(t_fc)), (
        f"Expected Sparse Riccati-IPM ({np.median(t_sp):.3f}ms) < Full-Condensing ({np.median(t_fc):.3f}ms) at N=56"
    )
