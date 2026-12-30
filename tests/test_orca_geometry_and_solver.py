"""Unit tests for ORCA geometry, analytical Jacobians, and convex QP/SOCP response solver."""

from __future__ import annotations

import numpy as np
import pytest

from sicnav_core.behavior.orca_geometry import (
    compute_pairwise_orca_with_jacobian,
    compute_preferred_velocity_with_jacobian,
    compute_static_orca_halfplane,
)
from sicnav_core.bilevel.orca_response_solver import (
    ConvexORCAResponseConfig,
    ConvexORCAResponseSolver,
)
from sicnav_core.types import AgentState, EgoState, LowerLevelMode, SolverStatus, StaticObstacle


@pytest.mark.parametrize(
    "case_name,pA,vA,pB,vB,expected_branch",
    [
        # Head-on far away -> leg branch
        ("left_leg", [0.0, 0.0], [1.0, 0.1], [2.5, 0.0], [-1.0, 0.0], "left_leg"),
        ("right_leg", [0.0, 0.0], [1.0, -0.15], [2.5, 0.0], [-1.0, 0.0], "right_leg"),
        # Slow / diverging relative motion -> cutoff circle branch
        ("cutoff_circle", [0.0, 0.0], [0.05, 0.0], [2.0, 0.0], [0.0, 0.0], "cutoff_circle"),
        # Overlapping radii -> current collision branch
        ("current_collision", [0.0, 0.0], [0.5, 0.1], [0.35, 0.05], [-0.4, 0.0], "current_collision"),
    ],
)
def test_pairwise_orca_analytical_jacobians_match_finite_diff(
    case_name: str,
    pA,
    vA,
    pB,
    vB,
    expected_branch: str,
) -> None:
    pA = np.array(pA, dtype=np.float64)
    vA = np.array(vA, dtype=np.float64)
    pB = np.array(pB, dtype=np.float64)
    vB = np.array(vB, dtype=np.float64)
    rA, rB = 0.30, 0.30

    hp = compute_pairwise_orca_with_jacobian(pA, vA, rA, pB, vB, rB, compute_jacobians=True)
    assert hp.branch == expected_branch, f"{case_name}: got branch {hp.branch}"
    assert np.isclose(np.linalg.norm(hp.normal), 1.0, atol=1e-10)
    assert not hp.invalidated

    eps = 1e-6
    stateA = np.concatenate([pA, vA])
    stateB = np.concatenate([pB, vB])

    dn_dA_fd = np.zeros((2, 4))
    dc_dA_fd = np.zeros(4)
    dn_dB_fd = np.zeros((2, 4))
    dc_dB_fd = np.zeros(4)

    for idx in range(4):
        sA_p, sA_m = stateA.copy(), stateA.copy()
        sA_p[idx] += eps
        sA_m[idx] -= eps
        hp_p = compute_pairwise_orca_with_jacobian(sA_p[:2], sA_p[2:], rA, pB, vB, rB, compute_jacobians=False)
        hp_m = compute_pairwise_orca_with_jacobian(sA_m[:2], sA_m[2:], rA, pB, vB, rB, compute_jacobians=False)
        dn_dA_fd[:, idx] = (hp_p.normal - hp_m.normal) / (2 * eps)
        dc_dA_fd[idx] = (hp_p.scalar - hp_m.scalar) / (2 * eps)

        sB_p, sB_m = stateB.copy(), stateB.copy()
        sB_p[idx] += eps
        sB_m[idx] -= eps
        hp_p = compute_pairwise_orca_with_jacobian(pA, vA, rA, sB_p[:2], sB_p[2:], rB, compute_jacobians=False)
        hp_m = compute_pairwise_orca_with_jacobian(pA, vA, rA, sB_m[:2], sB_m[2:], rB, compute_jacobians=False)
        dn_dB_fd[:, idx] = (hp_p.normal - hp_m.normal) / (2 * eps)
        dc_dB_fd[idx] = (hp_p.scalar - hp_m.scalar) / (2 * eps)

    np.testing.assert_allclose(hp.dn_dstateA, dn_dA_fd, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(hp.dc_dstateA, dc_dA_fd, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(hp.dn_dstateB, dn_dB_fd, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(hp.dc_dstateB, dc_dB_fd, atol=1e-5, rtol=1e-5)


def test_preferred_velocity_jacobian_matches_finite_diff() -> None:
    for pos in ([0.0, 0.0], [2.9, 0.05]):
        pos_arr = np.array(pos, dtype=np.float64)
        goal = np.array([3.0, 0.0], dtype=np.float64)
        _, J = compute_preferred_velocity_with_jacobian(pos_arr, goal, v_max=1.2, dt=0.25)

        eps = 1e-6
        J_fd = np.zeros((2, 2))
        for i in range(2):
            dp = np.zeros(2)
            dp[i] = eps
            vp, _ = compute_preferred_velocity_with_jacobian(pos_arr + dp, goal, v_max=1.2, dt=0.25)
            vm, _ = compute_preferred_velocity_with_jacobian(pos_arr - dp, goal, v_max=1.2, dt=0.25)
            J_fd[:, i] = (vp - vm) / (2 * eps)
        np.testing.assert_allclose(J, J_fd, atol=1e-6, rtol=1e-6)


def test_static_orca_pushes_agent_away_from_wall() -> None:
    # Wall along y = 1.0, agent at y = 0.4 moving toward wall (+y)
    hp = compute_static_orca_halfplane(
        pos=np.array([0.0, 0.4]),
        vel=np.array([0.0, 0.8]),
        rad=0.30,
        p1_raw=np.array([-3.0, 1.0]),
        p2_raw=np.array([3.0, 1.0]),
        compute_jacobians=True,
    )
    assert np.isclose(np.linalg.norm(hp.normal), 1.0, atol=1e-8)
    # Moving toward wall at 0.8 m/s should violate half-plane: -n^T v + c > 0
    assert (-np.dot(hp.normal, np.array([0.0, 0.8])) + hp.scalar) > 0.0
    # Moving away from wall at -0.5 m/s should be feasible
    assert (-np.dot(hp.normal, np.array([0.0, -0.5])) + hp.scalar) <= 1e-6


@pytest.mark.parametrize("backend", ["clarabel", "osqp"])
def test_convex_qp_response_solver_kkt_residuals(backend: str) -> None:
    solver = ConvexORCAResponseSolver(
        ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, qp_backend=backend, polygon_sides=16)
    )
    agent = AgentState(agent_id=0, x=1.5, y=0.05, vx=-0.9, vy=0.0, gx=-3.0, gy=0.05, v_max=1.2)
    other = AgentState(agent_id=1, x=1.2, y=-0.9, vx=0.0, vy=0.8, gx=1.2, gy=2.0, v_max=1.2)
    ego = EgoState(x=0.0, y=0.0, theta=0.0, v=0.9, radius=0.25)
    walls = (StaticObstacle(p1=np.array([-4.0, 1.4]), p2=np.array([4.0, 1.4])),)

    sol = solver.solve_agent(agent, [agent, other], ego, walls, dt=0.25)
    assert sol.status in (SolverStatus.OPTIMAL, SolverStatus.ACCEPTABLE)
    assert sol.kkt.max_residual < 1e-5, f"KKT residuals too large ({backend}): {sol.kkt.to_dict()}"
    assert np.linalg.norm(sol.velocity) <= agent.v_max + 1e-6


def test_qp_polygon_vs_socp_exact_consistency() -> None:
    """Compare polygonized QP (M=16, M=32) against exact SOCP speed-circle solution."""
    agent = AgentState(agent_id=0, x=1.2, y=0.1, vx=-0.8, vy=0.0, gx=-3.0, gy=0.1, v_max=1.2)
    ego = EgoState(x=0.0, y=0.0, theta=0.0, v=0.9, radius=0.25)

    socp_solver = ConvexORCAResponseSolver(ConvexORCAResponseConfig(mode=LowerLevelMode.SOCP_EXACT))
    qp16_solver = ConvexORCAResponseSolver(
        ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, polygon_sides=16)
    )
    qp32_solver = ConvexORCAResponseSolver(
        ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, polygon_sides=32)
    )

    sol_socp = socp_solver.solve_agent(agent, [agent], ego, (), dt=0.25)
    sol_qp16 = qp16_solver.solve_agent(agent, [agent], ego, (), dt=0.25)
    sol_qp32 = qp32_solver.solve_agent(agent, [agent], ego, (), dt=0.25)

    assert sol_socp.status == SolverStatus.OPTIMAL
    assert sol_socp.kkt.max_residual < 1e-5, f"SOCP KKT: {sol_socp.kkt.to_dict()}"
    assert sol_qp16.kkt.max_residual < 1e-7
    assert sol_qp32.kkt.max_residual < 1e-7

    err16 = float(np.linalg.norm(sol_qp16.velocity - sol_socp.velocity))
    err32 = float(np.linalg.norm(sol_qp32.velocity - sol_socp.velocity))
    # Polygon refinement reduces approximation error toward exact SOCP circle
    assert err16 < 0.05
    assert err32 <= err16 + 1e-5


def test_pairwise_orca_matches_casadi_symbolic_reference() -> None:
    """Numerical parity check between pure-NumPy ORCA and CasADi symbolic upstream formula."""
    import casadi as cs
    from sicnav_core.solvers.monolithic_kkt_ipopt import _cs_pairwise_orca

    cases = [
        ([0.0, 0.0], [1.0, 0.1], [2.5, 0.0], [-1.0, 0.0]),
        ([0.0, 0.0], [1.0, -0.15], [2.5, 0.0], [-1.0, 0.0]),
        ([0.0, 0.0], [0.05, 0.0], [2.0, 0.0], [0.0, 0.0]),
        ([0.0, 0.0], [0.5, 0.1], [0.35, 0.05], [-0.4, 0.0]),
    ]
    for pA, vA, pB, vB in cases:
        hp = compute_pairwise_orca_with_jacobian(
            np.array(pA), np.array(vA), 0.30, np.array(pB), np.array(vB), 0.30, compute_jacobians=False
        )
        n_cs, c_cs = _cs_pairwise_orca(
            cs.DM(pA), cs.DM(vA), 0.30, cs.DM(pB), cs.DM(vB), 0.30, tau=2.5, dt=0.25
        )
        np.testing.assert_allclose(hp.normal, np.asarray(n_cs).reshape(2), atol=1e-6)
        np.testing.assert_allclose(hp.scalar, float(c_cs), atol=1e-6)

