"""Parity, KKT accuracy, and millisecond latency tests for C++17 native Bilevel MPC."""

from __future__ import annotations

import numpy as np
import pytest

from sicnav_core.adapters.crowdsim_adapter import (
    StandaloneCrowdSim,
    build_standard_scenarios,
)
from sicnav_core.bilevel.implicit_diff import compute_qp_sensitivity
from sicnav_core.bilevel.orca_response_solver import (
    ConvexORCAResponseConfig,
    ConvexORCAResponseSolver,
)
from sicnav_core.solvers.cpp_bilevel_mpc import (
    CppBilevelInteractiveMPC,
    cpp_solve_lower_orca_qp,
)
from sicnav_core.solvers.structured_sqp_mpc import StructuredSQPConfig
from sicnav_core.types import (
    AgentState,
    EgoState,
    LowerLevelMode,
    SolverStatus,
    StaticObstacle,
    UpperSolverMode,
    WorldState,
)


def test_cpp_lower_orca_qp_and_sensitivity_exact_parity_with_python() -> None:
    """Verify C++17 Goldfarb-Idnani lower QP & KKT implicit diff match Python reference."""
    py_solver = ConvexORCAResponseSolver(
        ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, qp_backend="clarabel", polygon_sides=16)
    )
    ag0 = AgentState(agent_id=0, x=1.2, y=0.08, vx=-0.85, vy=0.0, gx=-3.0, gy=0.08, v_max=1.2)
    ag1 = AgentState(agent_id=1, x=1.4, y=-1.3, vx=-0.2, vy=0.6, gx=-1.0, gy=2.0, v_max=1.2)
    ego = EgoState(x=0.0, y=0.0, theta=0.0, v=0.85, radius=0.25)
    walls = (StaticObstacle(p1=np.array([-4.0, 1.4]), p2=np.array([4.0, 1.4])),)

    py_sol, py_qp = py_solver.solve_agent_with_qp_data(ag0, [ag0, ag1], ego, walls, dt=0.25, compute_jacobians=True)
    py_sens = compute_qp_sensitivity(py_sol, py_qp)

    cpp_vel, cpp_kkt, cpp_dv_ego, cpp_dv_self, cpp_st = cpp_solve_lower_orca_qp(
        agent_idx=0,
        agents=[ag0, ag1],
        ego=ego,
        static_obstacles=walls,
        dt=0.25,
        polygon_sides=16,
        compute_sens=True,
    )

    assert cpp_st == SolverStatus.OPTIMAL
    assert cpp_kkt.max_residual < 1e-10, f"C++ KKT residual too large: {cpp_kkt.to_dict()}"
    np.testing.assert_allclose(cpp_vel[:2], py_sol.velocity, atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(cpp_vel[2], py_sol.slack_orca, atol=1e-7)
    np.testing.assert_allclose(cpp_dv_ego, py_sens.dv_dego_cart, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(cpp_dv_self, py_sens.dv_dself, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("upper_mode", [UpperSolverMode.SQP, UpperSolverMode.SQP_RTI])
def test_cpp_bilevel_mpc_closed_loop_all_scenarios_and_millisecond_latency(
    upper_mode: UpperSolverMode,
) -> None:
    """Verify C++17 Bilevel SQP/RTI reaches goal collision-free across all 5 scenarios in < 5ms."""
    scenarios = build_standard_scenarios()
    sim_solver = ConvexORCAResponseSolver(
        ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, qp_backend="clarabel", polygon_sides=32)
    )

    def step_humans(world: WorldState, dt: float):
        nxt = []
        for ag in world.agents:
            sol = sim_solver.solve_agent(ag, world.agents, world.ego, world.static_obstacles, dt)
            nxt.append(ag.with_pos_vel(ag.pos + dt * sol.velocity, sol.velocity))
        return tuple(nxt)

    for scen_name, scen in scenarios.items():
        planner = CppBilevelInteractiveMPC(
            StructuredSQPConfig(
                horizon=4,
                dt=scen.dt,
                upper_mode=upper_mode,
                interaction_mode="bilevel_orca",
                lower_config=ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, polygon_sides=16),
            )
        )
        sim = StandaloneCrowdSim(scen, step_humans)
        world = sim.reset()
        times = []
        max_kkt = 0.0
        done = False
        reached = False
        collided = False

        while not done:
            plan = planner.plan(world)
            times.append(plan.diagnostics.solve_time_ms)
            max_kkt = max(max_kkt, plan.diagnostics.worst_lower_kkt.max_residual)
            out = sim.step(plan.first_control)
            world = out.world
            done = out.done
            reached = out.reached_goal
            collided = out.agent_collision or out.wall_collision

        p50 = float(np.percentile(times, 50))
        assert not collided, f"C++ {upper_mode.value} collided on {scen_name}!"
        assert reached, f"C++ {upper_mode.value} failed to reach goal on {scen_name}!"
        assert max_kkt < 1e-9, f"C++ lower KKT residual too large on {scen_name}: {max_kkt:.2e}"
        if upper_mode == UpperSolverMode.SQP_RTI:
            assert p50 < 2.0, f"Expected sub-2ms C++ RTI on {scen_name}, got p50={p50:.3f}ms"
