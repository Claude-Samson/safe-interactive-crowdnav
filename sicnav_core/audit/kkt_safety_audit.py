"""Independent KKT optimality and hard safety constraint auditing (Phase 0 & Phase 1).

Key principle:
- Solver status == 'success' is NEVER treated as a safety proof.
- All four KKT residuals (primal, dual, stationarity, complementarity) are audited explicitly.
- Soft-constraint slack usage is reported explicitly and never hides hard constraint violations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from sicnav_core.types import KKTResiduals, SafetyAuditResult, StaticObstacle, WorldState


def point_to_segment_distance(
    point: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
) -> float:
    """Exact Euclidean distance from 2D point to line segment [p1, p2]."""
    seg = p2 - p1
    seg_sq = float(np.dot(seg, seg))
    if seg_sq <= 1e-16:
        return float(np.linalg.norm(point - p1))
    t = float(np.dot(point - p1, seg) / seg_sq)
    t = min(1.0, max(0.0, t))
    proj = p1 + t * seg
    return float(np.linalg.norm(point - proj))


def compute_qp_kkt_residuals(
    H: np.ndarray,
    q: np.ndarray,
    G: np.ndarray,
    h: np.ndarray,
    z: np.ndarray,
    lam: np.ndarray,
) -> KKTResiduals:
    """Audit all 4 KKT residuals for min 0.5 z^T H z + q^T z  s.t.  G z <= h.

    Args:
        H: (d, d) symmetric positive (semi-)definite Hessian.
        q: (d,) linear cost vector.
        G: (m, d) inequality constraint matrix.
        h: (m,) inequality RHS vector.
        z: (d,) primal candidate.
        lam: (m,) dual multipliers (>= 0).
    """
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    lam = np.asarray(lam, dtype=np.float64).reshape(-1)
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    H = np.asarray(H, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64).reshape(-1)

    if G.shape[0] == 0:
        stat = float(np.max(np.abs(H @ z + q))) if z.size > 0 else 0.0
        return KKTResiduals(
            primal_inf=0.0,
            dual_inf=0.0,
            stationarity_inf=stat,
            complementarity_inf=0.0,
        )

    g_val = G @ z - h  # should be <= 0
    grad_L = H @ z + q + G.T @ lam
    primal_inf = float(np.max(np.maximum(0.0, g_val)))
    dual_inf = float(np.max(np.maximum(0.0, -lam)))
    stationarity_inf = float(np.max(np.abs(grad_L)))
    complementarity_inf = float(np.max(np.abs(lam * g_val)))
    return KKTResiduals(
        primal_inf=primal_inf,
        dual_inf=dual_inf,
        stationarity_inf=stationarity_inf,
        complementarity_inf=complementarity_inf,
    )


def compute_general_kkt_residuals(
    grad_f: np.ndarray,
    g_val: np.ndarray,
    jac_g: np.ndarray,
    lam: np.ndarray,
) -> KKTResiduals:
    """Audit all 4 KKT residuals for general convex/NLP problem:
    min f(z)  s.t.  g(z) <= 0,  with multipliers lam >= 0.
    Works for QP, QCQP/SOCP, and upstream CasADi/IPOPT solutions.
    """
    grad_f = np.asarray(grad_f, dtype=np.float64).reshape(-1)
    g_val = np.asarray(g_val, dtype=np.float64).reshape(-1)
    jac_g = np.asarray(jac_g, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64).reshape(-1)

    if g_val.size == 0:
        stat = float(np.max(np.abs(grad_f))) if grad_f.size > 0 else 0.0
        return KKTResiduals(0.0, 0.0, stat, 0.0)

    grad_L = grad_f + jac_g.T @ lam
    primal_inf = float(np.max(np.maximum(0.0, g_val)))
    dual_inf = float(np.max(np.maximum(0.0, -lam)))
    stationarity_inf = float(np.max(np.abs(grad_L)))
    complementarity_inf = float(np.max(np.abs(lam * g_val)))
    return KKTResiduals(
        primal_inf=primal_inf,
        dual_inf=dual_inf,
        stationarity_inf=stationarity_inf,
        complementarity_inf=complementarity_inf,
    )


def audit_acados_residuals(
    residuals: Sequence[float],
    tol_stat: float = 1e-2,
    tol_eq: float = 1e-3,
    tol_ineq: float = 1e-3,
    tol_comp: float = 1e-2,
) -> Dict[str, object]:
    """Audit all 4 standard Acados SQP residuals [stat, eq, ineq, comp].

    Addresses Roadmap Section 4.2 finding: upstream `sicnav_acados.py` only checked
    `residuals[1:3] < 5e-2`, omitting stationarity (index 0) and complementarity (index 3).
    """
    res = [float(x) for x in residuals]
    if len(res) != 4:
        raise ValueError(f"Expected 4 Acados residuals [stat, eq, ineq, comp], got {len(res)}")
    stat, eq, ineq, comp = res
    failed = []
    if stat > tol_stat:
        failed.append(f"stationarity={stat:.3e}>{tol_stat:.1e}")
    if eq > tol_eq:
        failed.append(f"equality={eq:.3e}>{tol_eq:.1e}")
    if ineq > tol_ineq:
        failed.append(f"inequality={ineq:.3e}>{tol_ineq:.1e}")
    if comp > tol_comp:
        failed.append(f"complementarity={comp:.3e}>{tol_comp:.1e}")
    return {
        "passed": len(failed) == 0,
        "stationarity": stat,
        "equality": eq,
        "inequality": ineq,
        "complementarity": comp,
        "failed_checks": failed,
    }


def audit_trajectory_safety(
    ego_trajectory: np.ndarray,
    ego_controls: np.ndarray,
    agent_trajectories: np.ndarray,
    agent_radii: Sequence[float],
    ego_radius: float,
    static_obstacles: Sequence[StaticObstacle],
    dt: float,
    v_max: float = 0.95,
    v_min: float = -0.95,
    omega_max: float = np.pi / 3.0 / 0.25,
    max_acc: float = 0.5,
    max_dcc: float = -1.5,
    clearance_buffer: float = 0.0,
    slack_used_max: float = 0.0,
    tol: float = 1e-4,
) -> SafetyAuditResult:
    """Independently verify hard collision & kinodynamic constraints over horizon.

    Args:
        ego_trajectory: (N+1, 4) array of [x, y, theta, v].
        ego_controls: (N, 2) array of [v_cmd, omega_cmd].
        agent_trajectories: (M, N+1, 4) array of [x, y, vx, vy].
        agent_radii: length-M sequence of agent physical radii.
        ego_radius: ego physical radius.
        static_obstacles: line-segment obstacles.
        dt: discrete step size (s).
        clearance_buffer: additional required separation beyond physical radii (m).
        slack_used_max: max optimizer slack reported by upstream/upper solver.
        tol: numerical tolerance for hard inequality pass/fail.
    """
    ego_traj = np.asarray(ego_trajectory, dtype=np.float64)
    ego_ctrl = np.asarray(ego_controls, dtype=np.float64)
    ag_traj = np.asarray(agent_trajectories, dtype=np.float64)

    n_stages = ego_traj.shape[0]
    n_agents = len(agent_radii)
    violated: List[str] = []

    min_agent_clearance = float("inf")
    # Check k = 1..N (post-action predicted states; k=0 is current measured state)
    start_k = 1 if n_stages > 1 else 0
    for k in range(start_k, n_stages):
        ego_pos = ego_traj[k, :2]
        for j in range(n_agents):
            ag_pos = ag_traj[j, k, :2]
            dist = float(np.linalg.norm(ego_pos - ag_pos))
            clearance = dist - (ego_radius + float(agent_radii[j]) + clearance_buffer)
            if clearance < min_agent_clearance:
                min_agent_clearance = clearance
            if clearance < -tol:
                violated.append(f"agent_collision(k={k},agent={j},clearance={clearance:.4f}m)")

    min_obstacle_clearance = float("inf")
    for k in range(start_k, n_stages):
        ego_pos = ego_traj[k, :2]
        for s_idx, obs in enumerate(static_obstacles):
            dist = point_to_segment_distance(ego_pos, obs.p1, obs.p2)
            clearance = dist - (ego_radius + clearance_buffer)
            if clearance < min_obstacle_clearance:
                min_obstacle_clearance = clearance
            if clearance < -tol:
                violated.append(f"obstacle_collision(k={k},obs={s_idx},clearance={clearance:.4f}m)")

    max_speed_viol = 0.0
    max_omega_viol = 0.0
    max_accel_viol = 0.0

    for k in range(ego_ctrl.shape[0]):
        v_cmd = float(ego_ctrl[k, 0])
        om_cmd = float(ego_ctrl[k, 1])
        v_prev = float(ego_traj[k, 3])
        acc = (v_cmd - v_prev) / dt

        sv = max(0.0, v_cmd - v_max, v_min - v_cmd)
        ov = max(0.0, abs(om_cmd) - omega_max)
        av = max(0.0, acc - max_acc, max_dcc - acc)

        max_speed_viol = max(max_speed_viol, sv)
        max_omega_viol = max(max_omega_viol, ov)
        max_accel_viol = max(max_accel_viol, av)

    if max_speed_viol > tol:
        violated.append(f"speed_limit_viol={max_speed_viol:.4f}")
    if max_omega_viol > tol:
        violated.append(f"omega_limit_viol={max_omega_viol:.4f}")
    if max_accel_viol > tol:
        violated.append(f"accel_limit_viol={max_accel_viol:.4f}")

    return SafetyAuditResult(
        passed=len(violated) == 0,
        min_agent_clearance=min_agent_clearance,
        min_obstacle_clearance=min_obstacle_clearance,
        max_speed_violation=max_speed_viol,
        max_omega_violation=max_omega_viol,
        max_accel_violation=max_accel_viol,
        slack_used_max=float(slack_used_max),
        violated_items=tuple(violated),
    )


@dataclass(frozen=True)
class HardSafetyAuditor:
    """Configurable SafetyAuditor implementing the SafetyAuditor protocol."""

    v_max: float = 0.95
    v_min: float = -0.95
    omega_max: float = (60.0 * np.pi / 180.0) / 0.25
    max_acc: float = 0.5
    max_dcc: float = -1.5
    clearance_buffer: float = 0.0
    tol: float = 1e-4

    def audit(
        self,
        ego_trajectory: np.ndarray,
        ego_controls: np.ndarray,
        agent_trajectories: np.ndarray,
        world: WorldState,
        dt: float,
        slack_used_max: float = 0.0,
    ) -> SafetyAuditResult:
        return audit_trajectory_safety(
            ego_trajectory=ego_trajectory,
            ego_controls=ego_controls,
            agent_trajectories=agent_trajectories,
            agent_radii=[a.radius for a in world.agents],
            ego_radius=world.ego.radius,
            static_obstacles=world.static_obstacles,
            dt=dt,
            v_max=self.v_max,
            v_min=self.v_min,
            omega_max=self.omega_max,
            max_acc=self.max_acc,
            max_dcc=self.max_dcc,
            clearance_buffer=self.clearance_buffer,
            slack_used_max=slack_used_max,
            tol=self.tol,
        )
