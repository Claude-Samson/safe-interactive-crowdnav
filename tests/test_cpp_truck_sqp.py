"""Parity, latency, and adversarial stress tests for C++17 49t Tractor-Trailer Bilevel SQP/RTI."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.phase5_7_l4_benchmark import build_l4_scenarios, run_l4_episode
from sicnav_core.behavior.road_agent_response import DrivingStyle, RoadVehicleState
from sicnav_core.solvers.cpp_truck_mpc import (
    CppTractorTrailerBilevelMPC,
    CppTruckSQPConfig,
    cpp_truck_step_rk4,
)
from sicnav_core.solvers.truck_interactive_mpc import TruckWorldState
from sicnav_core.types import StaticObstacle, UpperSolverMode
from sicnav_core.vehicle_models.tractor_trailer import (
    TractorTrailerControl,
    TractorTrailerEnvelope,
    TractorTrailerModel,
    TractorTrailerState,
)


def test_cpp_truck_rk4_exact_parity_with_python() -> None:
    """Verify C++17 8D articulated 49t truck RK4 matches Python to machine precision (< 1e-10)."""
    py_model = TractorTrailerModel()
    states = [
        TractorTrailerState(x1=0.0, y1=0.0, psi1=0.0, psi2=0.0, vx=2.0, delta=0.25),   # low-speed kinematic regime
        TractorTrailerState(x1=10.0, y1=2.0, psi1=0.3, psi2=0.15, vx=18.5, vy1=0.2, r1=0.08, delta=-0.06),  # highway dynamic regime
    ]
    ctrls = [
        TractorTrailerControl(ax=0.8, d_delta=-0.15),
        TractorTrailerControl(ax=-2.5, d_delta=0.10),
    ]
    for st, u in zip(states, ctrls):
        py_nxt = py_model.step(st, u, dt=0.25, substeps=4)
        cpp_nxt = cpp_truck_step_rk4(st, u, dt=0.25, substeps=4)
        np.testing.assert_allclose(cpp_nxt.as_array(), py_nxt.as_array(), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("upper_mode", [UpperSolverMode.SQP_RTI, UpperSolverMode.SQP])
def test_cpp_truck_bilevel_sqp_all_6_l4_scenarios_fast_and_safe(upper_mode: UpperSolverMode) -> None:
    """Verify C++17 49t truck SQP/RTI achieves 6/6 goal, 0 collisions, 0 curb intrusions in < 5ms."""
    scens = build_l4_scenarios()
    for name, scen in scens.items():
        planner = CppTractorTrailerBilevelMPC(
            CppTruckSQPConfig(
                horizon=8,
                dt=scen.dt,
                upper_mode=upper_mode,
                interaction_mode="interactive",
                enable_safety_filter=True,
            )
        )
        m = run_l4_episode(f"Cpp-Truck-{upper_mode.value}", planner, scen)
        assert not m.collision, f"C++ {upper_mode.value} collided on {name} (min_ag={m.min_agent_clearance_m:.2f}m)"
        assert not m.boundary_intrusion, f"C++ {upper_mode.value} intruded curb on {name} (min_bnd={m.min_boundary_clearance_m:.2f}m)"
        assert m.reached_goal, f"C++ {upper_mode.value} failed goal on {name}"
        assert m.max_hitch_deg <= 45.5, f"Jackknife limit exceeded on {name}: {m.max_hitch_deg:.1f}deg"
        if upper_mode == UpperSolverMode.SQP_RTI:
            assert m.p50_ms < 5.0, f"Expected < 5ms C++ Truck RTI on {name}, got p50={m.p50_ms:.2f}ms"


def test_cpp_truck_adversarial_sudden_lead_emergency_brake() -> None:
    """Adversarial stress test: lead car slams brakes (-5 m/s^2) ahead of 49t truck at 60 km/h."""
    xs = np.linspace(0.0, 260.0, 53)
    ref_path = np.column_stack([xs, np.zeros_like(xs)])
    boundaries = (
        StaticObstacle(p1=np.array([-20.0, -3.0]), p2=np.array([280.0, -3.0])),
        StaticObstacle(p1=np.array([-20.0, 3.0]), p2=np.array([280.0, 3.0])),
    )
    lead = RoadVehicleState(
        agent_id=0, x=48.0, y=0.0, yaw=0.0, speed=16.0, target_speed=16.0,
        role="lane_follower", style=DrivingStyle.NORMAL,
    )
    world = TruckWorldState(
        ego=TractorTrailerState(x1=10.0, y1=0.0, psi1=0.0, psi2=0.0, vx=16.0),
        ref_path=ref_path,
        target_speed=16.5,
        vehicles=(lead,),
        road_boundaries=boundaries,
    )
    planner = CppTractorTrailerBilevelMPC(
        CppTruckSQPConfig(horizon=8, dt=0.25, upper_mode=UpperSolverMode.SQP_RTI, enable_safety_filter=True)
    )
    model = TractorTrailerModel()
    env = TractorTrailerEnvelope()

    min_cl = float("inf")
    for step in range(28):
        plan = planner.plan(world)
        nxt_ego = model.step(world.ego, plan.first_control, 0.25)
        # Adversarial lead vehicle slams brakes at -5.0 m/s^2 from step 2 onward!
        lv = world.vehicles[0]
        a_lead = -5.0 if step >= 2 else 0.0
        v_next = max(0.0, lv.speed + a_lead * 0.25)
        ds = 0.5 * (lv.speed + v_next) * 0.25
        nxt_lead = lv.with_step(lv.x + ds, lv.y, lv.yaw, v_next)

        cl_v, _ = env.compute_swept_clearance_to_agent(world.ego, nxt_ego, lv.pos, nxt_lead.pos, 1.6)
        min_cl = min(min_cl, cl_v)
        assert cl_v >= 0.0, f"49t truck rear-ended hard-braking lead car at step {step}: cl={cl_v:.3f}m"
        world = TruckWorldState(
            ego=nxt_ego,
            ref_path=world.ref_path,
            target_speed=world.target_speed,
            vehicles=(nxt_lead,),
            road_boundaries=world.road_boundaries,
            timestamp=world.timestamp + 0.25,
        )
    # Truck must have decelerated substantially to avoid collision
    assert world.ego.vx < 3.0
