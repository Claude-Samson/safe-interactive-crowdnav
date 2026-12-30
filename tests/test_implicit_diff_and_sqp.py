"""Tests for KKT implicit differentiation, safety audit, and Structured SQP / RTI MPC."""

from __future__ import annotations

import numpy as np
import pytest

from sicnav_core.adapters.crowdsim_adapter import (
    StandaloneCrowdSim,
    build_standard_scenarios,
)
from sicnav_core.audit.kkt_safety_audit import HardSafetyAuditor, audit_acados_residuals
from sicnav_core.bilevel.implicit_diff import (
    compute_qp_sensitivity,
    rollout_coupled_responses_with_sensitivity,
)
from sicnav_core.bilevel.orca_response_solver import (
    ConvexORCAResponseConfig,
    ConvexORCAResponseSolver,
)
from sicnav_core.solvers.structured_sqp_mpc import (
    StructuredSQPConfig,
    StructuredSQPInteractiveMPC,
    ego_unicycle_jacobians,
    ego_unicycle_step,
)
from sicnav_core.types import (
    AgentState,
    EgoState,
    LowerLevelMode,
    SolverStatus,
    StaticObstacle,
    UpperSolverMode,
    WorldState,
)


def test_kkt_implicit_diff_matches_finite_difference() -> None:
    """Verify exact KKT implicit diff dv*/d(s_ego, s_i, s_j) against central FD (< 1e-5)."""
    solver = ConvexORCAResponseSolver(
        ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, qp_backend="clarabel", polygon_sides=16)
    )
    # Place ego directly ahead of agent so the ego ORCA half-plane is strictly active!
    ag0 = AgentState(agent_id=0, x=1.2, y=0.08, vx=-0.85, vy=0.0, gx=-3.0, gy=0.08, v_max=1.2)
    ag1 = AgentState(agent_id=1, x=1.4, y=-1.3, vx=-0.2, vy=0.6, gx=-1.0, gy=2.0, v_max=1.2)
    ego = EgoState(x=0.0, y=0.0, theta=0.0, v=0.85, radius=0.25)

    sol, qp_data = solver.solve_agent_with_qp_data(ag0, [ag0, ag1], ego, (), dt=0.25, compute_jacobians=True)
    assert sol.status == SolverStatus.OPTIMAL
    assert sol.kkt.max_residual < 1e-7
    # Ensure ego ORCA constraint is actually active so we test nontrivial KKT sensitivity!
    ego_row = [r for (r, oid, _) in qp_data.pairwise_rows if oid == -1][0]
    assert sol.dual[ego_row] > 1e-3, "Expected active ego ORCA constraint in head-on setup"

    sens = compute_qp_sensitivity(sol, qp_data)
    assert np.linalg.norm(sens.dv_dego_cart) > 1e-2, "Expected nonzero sensitivity to Ego state"

    eps = 1e-5
    # 1. Check dv*/d(s_ego_cart)
    dv_dego_fd = np.zeros((2, 4))
    ego_cart = np.array([ego.x, ego.y, ego.vel[0], ego.vel[1]], dtype=np.float64)
    for idx in range(4):
        c_p, c_m = ego_cart.copy(), ego_cart.copy()
        c_p[idx] += eps
        c_m[idx] -= eps
        ego_p = EgoState(x=c_p[0], y=c_p[1], theta=float(np.arctan2(c_p[3], c_p[2])), v=float(np.hypot(c_p[2], c_p[3])), radius=ego.radius)
        ego_m = EgoState(x=c_m[0], y=c_m[1], theta=float(np.arctan2(c_m[3], c_m[2])), v=float(np.hypot(c_m[2], c_m[3])), radius=ego.radius)
        vp = solver.solve_agent(ag0, [ag0, ag1], ego_p, (), dt=0.25).velocity
        vm = solver.solve_agent(ag0, [ag0, ag1], ego_m, (), dt=0.25).velocity
        dv_dego_fd[:, idx] = (vp - vm) / (2 * eps)

    np.testing.assert_allclose(sens.dv_dego_cart, dv_dego_fd, atol=1e-5, rtol=1e-4)

    # 2. Check dv*/d(s_self)
    dv_dself_fd = np.zeros((2, 4))
    ag_vec = np.array([ag0.x, ag0.y, ag0.vx, ag0.vy], dtype=np.float64)
    for idx in range(4):
        a_p, a_m = ag_vec.copy(), ag_vec.copy()
        a_p[idx] += eps
        a_m[idx] -= eps
        ag0_p = ag0.with_pos_vel(a_p[:2], a_p[2:])
        ag0_m = ag0.with_pos_vel(a_m[:2], a_m[2:])
        vp = solver.solve_agent(ag0_p, [ag0_p, ag1], ego, (), dt=0.25).velocity
        vm = solver.solve_agent(ag0_m, [ag0_m, ag1], ego, (), dt=0.25).velocity
        dv_dself_fd[:, idx] = (vp - vm) / (2 * eps)

    np.testing.assert_allclose(sens.dv_dself, dv_dself_fd, atol=1e-5, rtol=1e-4)


def test_multistep_coupled_sensitivity_propagation() -> None:
    """Verify propagated multi-step d(p_human_k)/d(x_ego_t) against central FD."""
    solver = ConvexORCAResponseSolver(
        ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, qp_backend="clarabel", polygon_sides=16)
    )
    world = WorldState(
        ego=EgoState(x=0.0, y=0.0, theta=0.0, v=0.85, radius=0.25),
        ego_goal=np.array([4.0, 0.0]),
        agents=(
            AgentState(agent_id=0, x=1.5, y=0.08, vx=-0.85, vy=0.0, gx=-3.0, gy=0.08, v_max=1.2),
            AgentState(agent_id=1, x=2.0, y=-0.35, vx=-0.7, vy=0.1, gx=-3.0, gy=-0.2, v_max=1.2),
        ),
    )
    N, dt = 3, 0.25
    ego_traj = np.zeros((N + 1, 4))
    ego_traj[0] = world.ego.as_array()
    for k in range(N):
        ego_traj[k + 1] = ego_unicycle_step(ego_traj[k], np.array([0.85, 0.05]), dt)

    _, d_agents, _ = rollout_coupled_responses_with_sensitivity(
        world, ego_traj, solver, dt, compute_sensitivity=True, interaction_mode="bilevel_orca"
    )
    assert d_agents is not None

    eps = 1e-5
    # Verify final stage k=N sensitivity w.r.t. ego at t=0 and t=1
    for t in (0, 1):
        fd_mat = np.zeros((4 * world.num_agents, 4))
        for col in range(4):
            ep, em = ego_traj.copy(), ego_traj.copy()
            ep[t, col] += eps
            em[t, col] -= eps
            ap, _, _ = rollout_coupled_responses_with_sensitivity(
                world, ep, solver, dt, compute_sensitivity=False
            )
            am, _, _ = rollout_coupled_responses_with_sensitivity(
                world, em, solver, dt, compute_sensitivity=False
            )
            fd_mat[:, col] = (ap[:, N, :].reshape(-1) - am[:, N, :].reshape(-1)) / (2 * eps)
        np.testing.assert_allclose(d_agents[N, :, t, :], fd_mat, atol=5e-4, rtol=1e-3)


def test_ego_unicycle_jacobians_match_fd() -> None:
    x = np.array([1.0, -0.5, 0.4, 0.7])
    u = np.array([0.8, -0.6])
    dt = 0.25
    Fx, Fu = ego_unicycle_jacobians(x, u, dt)
    eps = 1e-6
    Fx_fd = np.zeros((4, 4))
    Fu_fd = np.zeros((4, 2))
    for i in range(4):
        dx = np.zeros(4)
        dx[i] = eps
        Fx_fd[:, i] = (ego_unicycle_step(x + dx, u, dt) - ego_unicycle_step(x - dx, u, dt)) / (2 * eps)
    for i in range(2):
        du = np.zeros(2)
        du[i] = eps
        Fu_fd[:, i] = (ego_unicycle_step(x, u + du, dt) - ego_unicycle_step(x, u - du, dt)) / (2 * eps)
    np.testing.assert_allclose(Fx, Fx_fd, atol=1e-6)
    np.testing.assert_allclose(Fu, Fu_fd, atol=1e-6)


def test_independent_safety_auditor_and_acados_residual_check() -> None:
    # Verify Acados 4-residual audit catches high stationarity/complementarity missed by residuals[1:3]
    audit_bad = audit_acados_residuals([0.5, 1e-4, 1e-4, 0.2])
    assert not audit_bad["passed"]
    assert len(audit_bad["failed_checks"]) == 2

    audit_ok = audit_acados_residuals([1e-4, 1e-5, 1e-5, 1e-4])
    assert audit_ok["passed"]

    # Verify HardSafetyAuditor flags collision even if solver claimed optimal
    auditor = HardSafetyAuditor()
    world = WorldState(
        ego=EgoState(x=0.0, y=0.0, theta=0.0, v=0.5, radius=0.25),
        ego_goal=np.array([3.0, 0.0]),
        agents=(AgentState(agent_id=0, x=0.4, y=0.0, vx=0.0, vy=0.0, gx=0.4, gy=0.0, radius=0.30),),
    )
    ego_traj = np.array([[0.0, 0.0, 0.0, 0.5], [0.25, 0.0, 0.0, 0.5]])
    controls = np.array([[0.5, 0.0]])
    ag_traj = np.array([[[0.4, 0.0, 0.0, 0.0], [0.4, 0.0, 0.0, 0.0]]])
    res = auditor.audit(ego_traj, controls, ag_traj, world, dt=0.25, slack_used_max=0.3)
    assert not res.passed
    assert res.min_agent_clearance < 0.0
    assert res.slack_used_max == pytest.approx(0.3)


@pytest.mark.parametrize(
    "upper_mode,lower_mode",
    [
        (UpperSolverMode.SQP, LowerLevelMode.QP_POLYGON),
        (UpperSolverMode.SQP_RTI, LowerLevelMode.QP_POLYGON),
        (UpperSolverMode.SQP, LowerLevelMode.SOCP_EXACT),
    ],
)
def test_closed_loop_head_on_and_corridor_collision_free(
    upper_mode: UpperSolverMode,
    lower_mode: LowerLevelMode,
) -> None:
    """Closed-loop test verifying collision-free navigation and goal reaching."""
    scenarios = build_standard_scenarios()
    sim_orca = ConvexORCAResponseSolver(ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON))

    def step_humans(world: WorldState, dt: float):
        next_ags = []
        for ag in world.agents:
            sol = sim_orca.solve_agent(ag, world.agents, world.ego, world.static_obstacles, dt)
            next_ags.append(ag.with_pos_vel(ag.pos + dt * sol.velocity, sol.velocity))
        return tuple(next_ags)

    for scen_name in ("head_on_1", "narrow_corridor_3"):
        scen = scenarios[scen_name]
        planner = StructuredSQPInteractiveMPC(
            StructuredSQPConfig(
                horizon=4,
                dt=scen.dt,
                upper_mode=upper_mode,
                interaction_mode="bilevel_orca",
                lower_config=ConvexORCAResponseConfig(mode=lower_mode, qp_backend="clarabel"),
            )
        )
        sim = StandaloneCrowdSim(scen, step_humans)
        world = sim.reset()
        done = False
        reached = False
        collided = False
        max_kkt = 0.0
        while not done:
            plan = planner.plan(world)
            max_kkt = max(max_kkt, plan.diagnostics.worst_lower_kkt.max_residual)
            out = sim.step(plan.first_control)
            world = out.world
            done = out.done
            reached = out.reached_goal
            collided = out.agent_collision or out.wall_collision

        assert not collided, f"{scen_name} ({upper_mode.value}/{lower_mode.value}) collided!"
        assert reached, f"{scen_name} ({upper_mode.value}/{lower_mode.value}) failed to reach goal!"
        assert max_kkt < 1e-4, f"Lower-level KKT residual too high: {max_kkt:.3e}"


def test_monolithic_kkt_ipopt_single_step_smoke() -> None:
    """Verify Phase 0 Monolithic KKT-IPOPT reference baseline solves and audits KKT residuals."""
    from sicnav_core.solvers.monolithic_kkt_ipopt import (
        MonolithicKKTIPOPTBaseline,
        MonolithicKKTIPOPTConfig,
    )

    scen = build_standard_scenarios()["head_on_1"]
    baseline = MonolithicKKTIPOPTBaseline(MonolithicKKTIPOPTConfig(horizon=4, dt=scen.dt))
    plan = baseline.plan(scen.initial_world)
    assert plan.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.ACCEPTABLE)
    assert not plan.diagnostics.fallback_triggered
    assert plan.diagnostics.worst_lower_kkt.primal_inf < 1e-3
    assert plan.diagnostics.worst_lower_kkt.stationarity_inf < 1e-3

