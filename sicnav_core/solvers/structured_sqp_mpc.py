"""Structured Bilevel SQP / SQP-RTI Interactive MPC (Phase 2).

Key architectural upgrade over monolithic KKT-NLP (IPOPT / Acados KKT):
- Upper-level decision variables contain ONLY Ego trajectory (x_ego, u_ego), so QP
  dimension stays compact and independent of the number of agents M.
- Lower-level agent responses are solved by a strictly convex QP/SOCP solver with full
  4-way KKT residual auditing.
- Interactive coupling enters the upper-level SQP subproblem via exact KKT implicit
  differentiation sensitivities d(p_human_k) / d(x_ego_t).
- Supports both multi-iteration SQP (with L1 merit-function line search & Levenberg-
  Marquardt damping) and single-iteration SQP-RTI (real-time iteration with warm-start
  trajectory shift).
- Hard collision and kinodynamic safety are audited independently after every solve;
  soft slacks inside the SQP subproblem NEVER mask safety violations.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from sicnav_core.audit.kkt_safety_audit import (
    HardSafetyAuditor,
    point_to_segment_distance,
)
from sicnav_core.bilevel.implicit_diff import rollout_coupled_responses_with_sensitivity
from sicnav_core.bilevel.orca_response_solver import (
    ConvexORCAResponseConfig,
    ConvexORCAResponseSolver,
)
from sicnav_core.types import (
    EgoControl,
    KKTResiduals,
    LowerLevelMode,
    MPCPlan,
    SafetyAuditResult,
    SolverDiagnostics,
    SolverStatus,
    StaticObstacle,
    UpperSolverMode,
    WorldState,
)


def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def ego_unicycle_step(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """Discrete unicycle dynamics matching upstream `MPCEnv.gen_kin_model`."""
    px, py, th, _ = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    v_cmd, om_cmd = float(u[0]), float(u[1])
    th_next = th + dt * om_cmd
    return np.array(
        [
            px + dt * v_cmd * np.cos(th_next),
            py + dt * v_cmd * np.sin(th_next),
            th_next,
            v_cmd,
        ],
        dtype=np.float64,
    )


def ego_unicycle_jacobians(
    x: np.ndarray,
    u: np.ndarray,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact analytical Jacobians (Fx, Fu) of `ego_unicycle_step`."""
    th = float(x[2])
    v_cmd, om_cmd = float(u[0]), float(u[1])
    th_next = th + dt * om_cmd
    c = np.cos(th_next)
    s = np.sin(th_next)

    Fx = np.array(
        [
            [1.0, 0.0, -dt * v_cmd * s, 0.0],
            [0.0, 1.0, dt * v_cmd * c, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    Fu = np.array(
        [
            [dt * c, -(dt * dt) * v_cmd * s],
            [dt * s, (dt * dt) * v_cmd * c],
            [0.0, dt],
            [1.0, 0.0],
        ],
        dtype=np.float64,
    )
    return Fx, Fu


def _closest_point_on_segment(point: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    seg = p2 - p1
    seg_sq = float(np.dot(seg, seg))
    if seg_sq <= 1e-16:
        return p1.copy()
    t = min(1.0, max(0.0, float(np.dot(point - p1, seg) / seg_sq)))
    return p1 + t * seg


@dataclass(frozen=True)
class StructuredSQPConfig:
    """Configuration for the structured bilevel SQP / SQP-RTI planner."""

    horizon: int = 4
    dt: float = 0.25
    upper_mode: UpperSolverMode = UpperSolverMode.SQP
    interaction_mode: str = "bilevel_orca"  # 'bilevel_orca' | 'cvmm'
    lower_config: ConvexORCAResponseConfig = ConvexORCAResponseConfig()
    qp_backend: str = "clarabel"  # 'clarabel' | 'osqp'

    # Ego physical limits (aligned with sicnav/configs/policy.config)
    pref_speed: float = 0.90
    v_max: float = 0.95
    v_min: float = -0.30
    omega_max: float = (60.0 * np.pi / 180.0) / 0.25
    max_acc: float = 0.50
    max_dcc: float = -1.50
    collision_buffer: float = 0.08
    static_obs_buffer: float = 0.08

    # Cost weights
    q_pos: float = 2.0
    q_theta: float = 0.10
    q_v: float = 0.50
    r_v: float = 0.20
    r_omega: float = 0.60
    w_dv: float = 0.50
    w_domega: float = 0.10
    term_q_pos: float = 25.0
    term_q_theta: float = 0.50

    # SQP & globalization parameters
    max_sqp_iters: int = 12
    step_tol: float = 1e-3
    reg_init: float = 1e-2
    reg_min: float = 1e-5
    reg_max: float = 1e3
    trust_step_v: float = 0.45
    trust_step_omega: float = 1.50
    slack_l1_weight: float = 2000.0
    slack_l2_weight: float = 20000.0
    merit_weight: float = 2500.0
    line_search_max_steps: int = 6

    # Safety & fallback
    enable_safety_fallback: bool = True
    fallback_immediate_margin: float = 0.0


class StructuredSQPInteractiveMPC:
    """Upper-level bilevel interactive MPC using convex lower-level + KKT implicit diff."""

    def __init__(self, config: Optional[StructuredSQPConfig] = None) -> None:
        self.config = config or StructuredSQPConfig()
        self.response_solver = ConvexORCAResponseSolver(self.config.lower_config)
        self.safety_auditor = HardSafetyAuditor(
            v_max=self.config.v_max,
            v_min=self.config.v_min,
            omega_max=self.config.omega_max,
            max_acc=self.config.max_acc,
            max_dcc=self.config.max_dcc,
            clearance_buffer=0.0,
        )
        self._prev_controls: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_controls = None

    def _build_reference(self, world: WorldState) -> Tuple[np.ndarray, np.ndarray]:
        """Build smooth carrot reference trajectory toward ego_goal."""
        N = self.config.horizon
        dt = self.config.dt
        ego = world.ego
        goal = world.ego_goal

        diff = goal - ego.pos
        dist = float(np.linalg.norm(diff))
        x_ref = np.zeros((N + 1, 4), dtype=np.float64)
        u_ref = np.zeros((N, 2), dtype=np.float64)

        if dist < 1e-4:
            x_ref[:, 0] = goal[0]
            x_ref[:, 1] = goal[1]
            x_ref[:, 2] = ego.theta
            x_ref[:, 3] = 0.0
            return x_ref, u_ref

        dir_goal = diff / dist
        goal_heading = float(np.arctan2(diff[1], diff[0]))
        # Unwrap heading relative to current ego.theta to avoid +/- pi discontinuities
        target_theta = ego.theta + _wrap_angle(goal_heading - ego.theta)
        v_des = min(self.config.pref_speed, dist / (N * dt))

        for k in range(N + 1):
            step_dist = min(dist, k * dt * self.config.pref_speed)
            p_k = ego.pos + step_dist * dir_goal
            x_ref[k, 0:2] = p_k
            x_ref[k, 2] = target_theta
            x_ref[k, 3] = v_des if step_dist < dist - 1e-3 else 0.0
        u_ref[:, 0] = v_des
        u_ref[:, 1] = 0.0
        return x_ref, u_ref

    def _initial_controls(self, world: WorldState) -> np.ndarray:
        """Warm-start by shifting previous optimal control sequence, else kinematic carrot."""
        N = self.config.horizon
        dt = self.config.dt
        ego = world.ego

        if self._prev_controls is not None and self._prev_controls.shape == (N, 2):
            u_init = np.vstack([self._prev_controls[1:], self._prev_controls[-1:]])
        else:
            u_init = np.zeros((N, 2), dtype=np.float64)
            x_cur = ego.as_array()
            for k in range(N):
                diff = world.ego_goal - x_cur[:2]
                dist = float(np.linalg.norm(diff))
                if dist < 0.05:
                    v_cmd, om_cmd = 0.0, 0.0
                else:
                    ang_err = _wrap_angle(float(np.arctan2(diff[1], diff[0])) - x_cur[2])
                    om_cmd = float(np.clip(ang_err / dt, -self.config.omega_max, self.config.omega_max))
                    v_target = min(self.config.pref_speed, dist / dt) * max(0.0, np.cos(ang_err))
                    v_cmd = float(
                        np.clip(
                            v_target,
                            max(self.config.v_min, x_cur[3] + self.config.max_dcc * dt),
                            min(self.config.v_max, x_cur[3] + self.config.max_acc * dt),
                        )
                    )
                u_init[k] = [v_cmd, om_cmd]
                x_cur = ego_unicycle_step(x_cur, u_init[k], dt)

        # Enforce stage-0 acceleration feasibility against actual current ego.v
        v_prev = ego.v
        for k in range(N):
            v_lo = max(self.config.v_min, v_prev + self.config.max_dcc * dt)
            v_hi = min(self.config.v_max, v_prev + self.config.max_acc * dt)
            u_init[k, 0] = float(np.clip(u_init[k, 0], v_lo, v_hi))
            u_init[k, 1] = float(np.clip(u_init[k, 1], -self.config.omega_max, self.config.omega_max))
            v_prev = u_init[k, 0]
        return u_init

    def _rollout_ego(self, ego_x0: np.ndarray, controls: np.ndarray) -> np.ndarray:
        N = controls.shape[0]
        traj = np.zeros((N + 1, 4), dtype=np.float64)
        traj[0] = ego_x0
        for k in range(N):
            traj[k + 1] = ego_unicycle_step(traj[k], controls[k], self.config.dt)
        return traj

    def _evaluate_objective_and_violation(
        self,
        ego_traj: np.ndarray,
        controls: np.ndarray,
        agent_trajs: np.ndarray,
        world: WorldState,
        x_ref: np.ndarray,
        u_ref: np.ndarray,
    ) -> Tuple[float, float]:
        """Compute exact nonlinear tracking cost and L1 constraint violation."""
        cfg = self.config
        N = cfg.horizon
        cost = 0.0
        for k in range(N):
            dx = ego_traj[k] - x_ref[k]
            dx[2] = _wrap_angle(dx[2])
            du = controls[k] - u_ref[k]
            cost += 0.5 * (
                cfg.q_pos * (dx[0] ** 2 + dx[1] ** 2)
                + cfg.q_theta * (dx[2] ** 2)
                + cfg.q_v * (dx[3] ** 2)
                + cfg.r_v * (du[0] ** 2)
                + cfg.r_omega * (du[1] ** 2)
            )
            dv = controls[k, 0] - ego_traj[k, 3]
            cost += 0.5 * cfg.w_dv * (dv ** 2)
            if k > 0:
                dom = controls[k, 1] - controls[k - 1, 1]
                cost += 0.5 * cfg.w_domega * (dom ** 2)

        dx_N = ego_traj[N] - x_ref[N]
        dx_N[2] = _wrap_angle(dx_N[2])
        cost += 0.5 * (
            cfg.term_q_pos * (dx_N[0] ** 2 + dx_N[1] ** 2)
            + cfg.term_q_theta * (dx_N[2] ** 2)
        )

        # L1 violation of collision + static obstacle constraints
        viol = 0.0
        for k in range(1, N + 1):
            p_e = ego_traj[k, :2]
            for j, ag in enumerate(world.agents):
                req = world.ego.radius + ag.radius + cfg.collision_buffer
                dist = float(np.linalg.norm(p_e - agent_trajs[j, k, :2]))
                viol += max(0.0, req - dist)
            for obs in world.static_obstacles:
                req = world.ego.radius + cfg.static_obs_buffer
                dist = point_to_segment_distance(p_e, obs.p1, obs.p2)
                viol += max(0.0, req - dist)
        return float(cost), float(viol)

    def _solve_sqp_subproblem(
        self,
        ego_traj: np.ndarray,
        controls: np.ndarray,
        agent_trajs: np.ndarray,
        d_agents_dego: np.ndarray,
        world: WorldState,
        x_ref: np.ndarray,
        u_ref: np.ndarray,
        reg: float,
    ) -> Tuple[np.ndarray, np.ndarray, float, float, float, int, SolverStatus]:
        """Build and solve one sparse convex QP step over (dx_0..N, du_0..N-1, slacks)."""
        cfg = self.config
        N = cfg.horizon
        M = world.num_agents
        S = len(world.static_obstacles)
        dt = cfg.dt

        nx_tot = 4 * (N + 1)
        nu_tot = 2 * N
        n_slacks = N * (M + S)
        n_vars = nx_tot + nu_tot + n_slacks

        def ix(k: int) -> int:
            return 4 * k

        def iu(k: int) -> int:
            return nx_tot + 2 * k

        def islack(k: int, idx: int) -> int:
            return nx_tot + nu_tot + (k - 1) * (M + S) + idx

        # Quadratic objective: 0.5 y^T P y + q^T y
        H_rows: List[int] = []
        H_cols: List[int] = []
        H_vals: List[float] = []
        q_vec = np.zeros(n_vars, dtype=np.float64)

        def add_quad(i: int, j: int, val: float) -> None:
            H_rows.append(i)
            H_cols.append(j)
            H_vals.append(val)

        for k in range(N):
            o_x = ix(k)
            o_u = iu(k)
            dx = ego_traj[k] - x_ref[k]
            dx[2] = _wrap_angle(dx[2])
            du = controls[k] - u_ref[k]

            w_x = [cfg.q_pos, cfg.q_pos, cfg.q_theta, cfg.q_v]
            for c_i in range(4):
                add_quad(o_x + c_i, o_x + c_i, w_x[c_i] + reg)
                q_vec[o_x + c_i] += w_x[c_i] * dx[c_i]

            w_u = [cfg.r_v, cfg.r_omega]
            for c_i in range(2):
                add_quad(o_u + c_i, o_u + c_i, w_u[c_i] + reg)
                q_vec[o_u + c_i] += w_u[c_i] * du[c_i]

            # Velocity smoothness: 0.5 * w_dv * ((v_k + dv_k) - (v_prev + dv_prev))^2
            dv_cur = controls[k, 0] - ego_traj[k, 3]
            add_quad(o_u, o_u, cfg.w_dv)
            add_quad(o_x + 3, o_x + 3, cfg.w_dv)
            add_quad(o_u, o_x + 3, -cfg.w_dv)
            add_quad(o_x + 3, o_u, -cfg.w_dv)
            q_vec[o_u] += cfg.w_dv * dv_cur
            q_vec[o_x + 3] -= cfg.w_dv * dv_cur

            if k > 0:
                o_u_prev = iu(k - 1)
                dom_cur = controls[k, 1] - controls[k - 1, 1]
                add_quad(o_u + 1, o_u + 1, cfg.w_domega)
                add_quad(o_u_prev + 1, o_u_prev + 1, cfg.w_domega)
                add_quad(o_u + 1, o_u_prev + 1, -cfg.w_domega)
                add_quad(o_u_prev + 1, o_u + 1, -cfg.w_domega)
                q_vec[o_u + 1] += cfg.w_domega * dom_cur
                q_vec[o_u_prev + 1] -= cfg.w_domega * dom_cur

        # Terminal cost at k = N
        o_xN = ix(N)
        dxN = ego_traj[N] - x_ref[N]
        dxN[2] = _wrap_angle(dxN[2])
        w_xN = [cfg.term_q_pos, cfg.term_q_pos, cfg.term_q_theta, reg]
        for c_i in range(4):
            add_quad(o_xN + c_i, o_xN + c_i, w_xN[c_i] + reg)
            q_vec[o_xN + c_i] += (w_xN[c_i] if c_i < 3 else 0.0) * dxN[c_i]

        # Elastic slack penalties
        for s_i in range(n_slacks):
            idx = nx_tot + nu_tot + s_i
            add_quad(idx, idx, cfg.slack_l2_weight)
            q_vec[idx] += cfg.slack_l1_weight

        P_full = sp.coo_matrix((H_vals, (H_rows, H_cols)), shape=(n_vars, n_vars)).tocsc()
        P_full = 0.5 * (P_full + P_full.T)

        # Equality constraints: A_eq y = b_eq
        eq_rows: List[int] = []
        eq_cols: List[int] = []
        eq_vals: List[float] = []
        b_eq: List[float] = []
        r_eq = 0

        # dx_0 = 0
        for c_i in range(4):
            eq_rows.append(r_eq)
            eq_cols.append(c_i)
            eq_vals.append(1.0)
            b_eq.append(0.0)
            r_eq += 1

        # Linearized Ego dynamics: dx_{k+1} - Fx_k dx_k - Fu_k du_k = 0 (since ego_traj is exact rollout)
        for k in range(N):
            Fx, Fu = ego_unicycle_jacobians(ego_traj[k], controls[k], dt)
            o_xk = ix(k)
            o_xk1 = ix(k + 1)
            o_uk = iu(k)
            for row_i in range(4):
                eq_rows.append(r_eq)
                eq_cols.append(o_xk1 + row_i)
                eq_vals.append(1.0)
                for col_j in range(4):
                    if abs(Fx[row_i, col_j]) > 1e-15:
                        eq_rows.append(r_eq)
                        eq_cols.append(o_xk + col_j)
                        eq_vals.append(-Fx[row_i, col_j])
                for col_j in range(2):
                    if abs(Fu[row_i, col_j]) > 1e-15:
                        eq_rows.append(r_eq)
                        eq_cols.append(o_uk + col_j)
                        eq_vals.append(-Fu[row_i, col_j])
                b_eq.append(0.0)
                r_eq += 1

        # Inequality constraints: G_in y <= h_in
        in_rows: List[int] = []
        in_cols: List[int] = []
        in_vals: List[float] = []
        h_in: List[float] = []
        r_in = 0

        def add_ineq(col_val_pairs: List[Tuple[int, float]], rhs: float) -> None:
            nonlocal r_in
            for col_idx, v in col_val_pairs:
                if abs(v) > 1e-15:
                    in_rows.append(r_in)
                    in_cols.append(col_idx)
                    in_vals.append(v)
            h_in.append(float(rhs))
            r_in += 1

        # Control bounds, trust-region bounds, and acceleration bounds
        for k in range(N):
            o_u = iu(k)
            o_x = ix(k)
            v_k = float(controls[k, 0])
            om_k = float(controls[k, 1])

            dv_lo = max(cfg.v_min - v_k, -cfg.trust_step_v)
            dv_hi = min(cfg.v_max - v_k, cfg.trust_step_v)
            dom_lo = max(-cfg.omega_max - om_k, -cfg.trust_step_omega)
            dom_hi = min(cfg.omega_max - om_k, cfg.trust_step_omega)

            add_ineq([(o_u, 1.0)], dv_hi)
            add_ineq([(o_u, -1.0)], -dv_lo)
            add_ineq([(o_u + 1, 1.0)], dom_hi)
            add_ineq([(o_u + 1, -1.0)], -dom_lo)

            # Acceleration: max_dcc * dt <= (v_k + dv_k) - (v_prev + dv_prev) <= max_acc * dt
            v_prev = float(ego_traj[k, 3])
            add_ineq([(o_u, 1.0), (o_x + 3, -1.0)], cfg.max_acc * dt - (v_k - v_prev))
            add_ineq([(o_u, -1.0), (o_x + 3, 1.0)], -cfg.max_dcc * dt + (v_k - v_prev))

        # Linearized collision avoidance constraints with Bilevel Sensitivity!
        for k in range(1, N + 1):
            p_e = ego_traj[k, :2]
            o_xk = ix(k)

            # 1. Robot-Human constraints
            for j, ag in enumerate(world.agents):
                p_h = agent_trajs[j, k, :2]
                diff = p_e - p_h
                dist = float(np.linalg.norm(diff))
                if dist > 1e-6:
                    normal = diff / dist
                else:
                    normal = np.array([1.0, 0.0], dtype=np.float64)
                req = world.ego.radius + ag.radius + cfg.collision_buffer
                s_idx = islack(k, j)

                # Linearized constraint:
                #   dist + normal^T dp_e_k - sum_{t=0..k-1} (normal^T dp_h_{j,k}/dx_t) dx_t + s >= req
                # <=> -normal^T dp_e_k + sum_t (normal^T dp_h/dx_t) dx_t - s <= dist - req
                pairs: List[Tuple[int, float]] = [
                    (o_xk, -normal[0]),
                    (o_xk + 1, -normal[1]),
                    (s_idx, -1.0),
                ]
                if cfg.interaction_mode == "bilevel_orca" and d_agents_dego is not None:
                    h_row = 4 * j
                    for t in range(k):
                        dp_h_dx_t = d_agents_dego[k, h_row : h_row + 2, t, :]  # (2, 4)
                        coeff = normal @ dp_h_dx_t  # (4,)
                        o_xt = ix(t)
                        for c_i in range(4):
                            if abs(coeff[c_i]) > 1e-12:
                                pairs.append((o_xt + c_i, float(coeff[c_i])))

                add_ineq(pairs, dist - req)
                add_ineq([(s_idx, -1.0)], 0.0)  # s >= 0

            # 2. Robot-Static obstacle constraints
            for obs_i, obs in enumerate(world.static_obstacles):
                closest = _closest_point_on_segment(p_e, obs.p1, obs.p2)
                diff = p_e - closest
                dist = float(np.linalg.norm(diff))
                if dist > 1e-6:
                    normal = diff / dist
                else:
                    seg = obs.p2 - obs.p1
                    seg_len = max(float(np.linalg.norm(seg)), 1e-6)
                    normal = np.array([-seg[1] / seg_len, seg[0] / seg_len], dtype=np.float64)
                req = world.ego.radius + cfg.static_obs_buffer
                s_idx = islack(k, M + obs_i)
                add_ineq(
                    [(o_xk, -normal[0]), (o_xk + 1, -normal[1]), (s_idx, -1.0)],
                    dist - req,
                )
                add_ineq([(s_idx, -1.0)], 0.0)

        A_eq = sp.coo_matrix((eq_vals, (eq_rows, eq_cols)), shape=(r_eq, n_vars)).tocsc()
        b_eq_arr = np.array(b_eq, dtype=np.float64)
        G_in = sp.coo_matrix((in_vals, (in_rows, in_cols)), shape=(r_in, n_vars)).tocsc()
        h_in_arr = np.array(h_in, dtype=np.float64)

        y_sol, qp_iters, primal_res, dual_res, status = self._call_upper_qp_solver(
            P_full, q_vec, A_eq, b_eq_arr, G_in, h_in_arr
        )

        dx_sol = y_sol[:nx_tot].reshape(N + 1, 4)
        du_sol = y_sol[nx_tot : nx_tot + nu_tot].reshape(N, 2)
        slack_max = float(np.max(y_sol[nx_tot + nu_tot :])) if n_slacks > 0 else 0.0
        return dx_sol, du_sol, max(0.0, slack_max), primal_res, dual_res, qp_iters, status

    def _call_upper_qp_solver(
        self,
        P: sp.csc_matrix,
        q: np.ndarray,
        A_eq: sp.csc_matrix,
        b_eq: np.ndarray,
        G_in: sp.csc_matrix,
        h_in: np.ndarray,
    ) -> Tuple[np.ndarray, int, float, float, SolverStatus]:
        backend = self.config.qp_backend.lower()
        if backend == "clarabel":
            import clarabel

            A_stack = sp.vstack([A_eq, G_in], format="csc")
            b_stack = np.concatenate([b_eq, h_in])
            cones = [
                clarabel.ZeroConeT(A_eq.shape[0]),
                clarabel.NonnegativeConeT(G_in.shape[0]),
            ]
            settings = clarabel.DefaultSettings()
            settings.verbose = False
            settings.tol_gap_abs = 1e-8
            settings.tol_gap_rel = 1e-8
            settings.tol_feas = 1e-8
            solver = clarabel.DefaultSolver(sp.triu(P, format="csc"), q, A_stack, b_stack, cones, settings)
            res = solver.solve()
            y = np.asarray(res.x, dtype=np.float64) if res.x is not None else np.zeros(q.size)
            st_name = str(res.status)
            if "Solved" in st_name and "Almost" not in st_name:
                status = SolverStatus.OPTIMAL
            elif "AlmostSolved" in st_name:
                status = SolverStatus.ACCEPTABLE
            elif "Infeasible" in st_name:
                status = SolverStatus.INFEASIBLE
            else:
                status = SolverStatus.NUMERICAL_ERROR
            eq_res = float(np.max(np.abs(A_eq @ y - b_eq))) if A_eq.shape[0] > 0 else 0.0
            in_res = float(np.max(np.maximum(0.0, G_in @ y - h_in))) if G_in.shape[0] > 0 else 0.0
            primal_res = max(eq_res, in_res)
            dual_res = float(getattr(res, "r_dual", 0.0))
            iters = int(getattr(res, "iterations", 0))
            return y, iters, primal_res, dual_res, status

        elif backend == "osqp":
            import osqp

            A_stack = sp.vstack([A_eq, G_in], format="csc")
            l_stack = np.concatenate([b_eq, np.full(G_in.shape[0], -np.inf)])
            u_stack = np.concatenate([b_eq, h_in])
            prob = osqp.OSQP()
            prob.setup(
                P=sp.triu(P, format="csc"),
                q=q,
                A=A_stack,
                l=l_stack,
                u=u_stack,
                verbose=False,
                eps_abs=1e-7,
                eps_rel=1e-7,
                polishing=True,
                max_iter=4000,
            )
            res = prob.solve()
            y = np.asarray(res.x, dtype=np.float64) if res.x is not None else np.zeros(q.size)
            st = res.info.status_val
            if st == 1:
                status = SolverStatus.OPTIMAL
            elif st == 2:
                status = SolverStatus.ACCEPTABLE
            elif st in (-3, -4):
                status = SolverStatus.INFEASIBLE
            else:
                status = SolverStatus.NUMERICAL_ERROR
            primal_res = float(res.info.prim_res)
            dual_res = float(res.info.dual_res)
            return y, int(res.info.iter), primal_res, dual_res, status

        raise ValueError(f"Unsupported qp_backend: {self.config.qp_backend}")

    def _safe_braking_fallback(
        self,
        world: WorldState,
        reason: str,
        diagnostics: SolverDiagnostics,
    ) -> MPCPlan:
        """Dynamics-valid braking fallback when SQP fails or immediate collision is unsafe."""
        cfg = self.config
        dt = cfg.dt
        N = cfg.horizon
        ego_x0 = world.ego.as_array()

        controls = np.zeros((N, 2), dtype=np.float64)
        v_cur = float(ego_x0[3])
        for k in range(N):
            if v_cur > 0.0:
                v_next = max(0.0, v_cur + cfg.max_dcc * dt)
            else:
                v_next = min(0.0, v_cur + cfg.max_acc * dt)
            controls[k] = [v_next, 0.0]
            v_cur = v_next

        ego_traj = self._rollout_ego(ego_x0, controls)
        agent_trajs, _, _ = rollout_coupled_responses_with_sensitivity(
            world=world,
            ego_trajectory=ego_traj,
            response_solver=self.response_solver,
            dt=dt,
            compute_sensitivity=False,
            interaction_mode=cfg.interaction_mode,
        )
        safety = self.safety_auditor.audit(ego_traj, controls, agent_trajs, world, dt, slack_used_max=0.0)
        fb_diag = SolverDiagnostics(
            status=SolverStatus.FALLBACK,
            solve_time_ms=diagnostics.solve_time_ms,
            sqp_iters=diagnostics.sqp_iters,
            qp_iters_total=diagnostics.qp_iters_total,
            lower_solve_time_ms=diagnostics.lower_solve_time_ms,
            sensitivity_time_ms=diagnostics.sensitivity_time_ms,
            upper_qp_time_ms=diagnostics.upper_qp_time_ms,
            upper_primal_res=diagnostics.upper_primal_res,
            upper_dual_res=diagnostics.upper_dual_res,
            worst_lower_kkt=diagnostics.worst_lower_kkt,
            fallback_triggered=True,
            fallback_reason=reason,
        )
        self._prev_controls = controls.copy()
        return MPCPlan(
            ego_controls=controls,
            ego_trajectory=ego_traj,
            agent_trajectories=agent_trajs,
            first_control=EgoControl(v=float(controls[0, 0]), omega=float(controls[0, 1])),
            diagnostics=fb_diag,
            safety_audit=safety,
        )

    def plan(self, world: WorldState) -> MPCPlan:
        """Solve one receding-horizon interactive MPC cycle."""
        t_start = time.perf_counter()
        cfg = self.config
        dt = cfg.dt
        ego_x0 = world.ego.as_array()

        x_ref, u_ref = self._build_reference(world)
        controls = self._initial_controls(world)
        ego_traj = self._rollout_ego(ego_x0, controls)

        max_iters = 1 if cfg.upper_mode == UpperSolverMode.SQP_RTI else cfg.max_sqp_iters
        reg = cfg.reg_init

        lower_time_ms = 0.0
        sens_time_ms = 0.0
        upper_qp_time_ms = 0.0
        qp_iters_total = 0
        upper_primal_res = 0.0
        upper_dual_res = 0.0
        slack_used_max = 0.0
        worst_lower_kkt = KKTResiduals.zero()
        final_status = SolverStatus.OPTIMAL
        sqp_iters = 0

        # Initial coupled rollout
        t_low0 = time.perf_counter()
        need_sens = cfg.interaction_mode == "bilevel_orca"
        agent_trajs, d_agents_dego, stage_sols = rollout_coupled_responses_with_sensitivity(
            world=world,
            ego_trajectory=ego_traj,
            response_solver=self.response_solver,
            dt=dt,
            compute_sensitivity=need_sens,
            interaction_mode=cfg.interaction_mode,
        )
        t_low1 = time.perf_counter()
        rollout_ms = (t_low1 - t_low0) * 1000.0
        # Split time attribution between lower solve and sensitivity via recorded solve_time_ms
        recorded_lower_ms = sum(s.solve_time_ms for st in stage_sols for s in st)
        lower_time_ms += recorded_lower_ms
        sens_time_ms += max(0.0, rollout_ms - recorded_lower_ms)
        all_kkts = tuple(s.kkt for st in stage_sols for s in st)
        if all_kkts:
            worst_lower_kkt = KKTResiduals.componentwise_max((worst_lower_kkt, *all_kkts))

        cur_cost, cur_viol = self._evaluate_objective_and_violation(
            ego_traj, controls, agent_trajs, world, x_ref, u_ref
        )
        cur_merit = cur_cost + cfg.merit_weight * cur_viol

        for it in range(max_iters):
            sqp_iters = it + 1

            t_qp0 = time.perf_counter()
            _, du_step, slack_max, p_res, d_res, qp_it, qp_status = self._solve_sqp_subproblem(
                ego_traj=ego_traj,
                controls=controls,
                agent_trajs=agent_trajs,
                d_agents_dego=d_agents_dego,
                world=world,
                x_ref=x_ref,
                u_ref=u_ref,
                reg=reg,
            )
            upper_qp_time_ms += (time.perf_counter() - t_qp0) * 1000.0
            qp_iters_total += qp_it
            upper_primal_res = p_res
            upper_dual_res = d_res
            slack_used_max = slack_max

            if qp_status in (SolverStatus.INFEASIBLE, SolverStatus.NUMERICAL_ERROR):
                final_status = qp_status
                break

            step_norm = float(np.max(np.abs(du_step)))

            # RTI mode: accept single full step directly (classic SQP-RTI)
            if cfg.upper_mode == UpperSolverMode.SQP_RTI:
                controls = controls + du_step
                # Project controls to exact box & accel bounds after step
                v_prev = float(ego_x0[3])
                for k in range(cfg.horizon):
                    controls[k, 0] = float(
                        np.clip(
                            controls[k, 0],
                            max(cfg.v_min, v_prev + cfg.max_dcc * dt),
                            min(cfg.v_max, v_prev + cfg.max_acc * dt),
                        )
                    )
                    controls[k, 1] = float(np.clip(controls[k, 1], -cfg.omega_max, cfg.omega_max))
                    v_prev = controls[k, 0]
                ego_traj = self._rollout_ego(ego_x0, controls)
                t_r0 = time.perf_counter()
                agent_trajs, _, stage_sols = rollout_coupled_responses_with_sensitivity(
                    world=world,
                    ego_trajectory=ego_traj,
                    response_solver=self.response_solver,
                    dt=dt,
                    compute_sensitivity=False,
                    interaction_mode=cfg.interaction_mode,
                )
                lower_time_ms += (time.perf_counter() - t_r0) * 1000.0
                all_kkts = tuple(s.kkt for st in stage_sols for s in st)
                if all_kkts:
                    worst_lower_kkt = KKTResiduals.componentwise_max((worst_lower_kkt, *all_kkts))
                final_status = qp_status
                break

            # Full SQP mode: backtracking line search on exact L1 merit function
            accepted = False
            alpha = 1.0
            for _ in range(cfg.line_search_max_steps):
                cand_u = controls + alpha * du_step
                v_prev = float(ego_x0[3])
                for k in range(cfg.horizon):
                    cand_u[k, 0] = float(
                        np.clip(
                            cand_u[k, 0],
                            max(cfg.v_min, v_prev + cfg.max_dcc * dt),
                            min(cfg.v_max, v_prev + cfg.max_acc * dt),
                        )
                    )
                    cand_u[k, 1] = float(np.clip(cand_u[k, 1], -cfg.omega_max, cfg.omega_max))
                    v_prev = cand_u[k, 0]
                cand_x = self._rollout_ego(ego_x0, cand_u)

                t_r0 = time.perf_counter()
                cand_agents, cand_sens, cand_sols = rollout_coupled_responses_with_sensitivity(
                    world=world,
                    ego_trajectory=cand_x,
                    response_solver=self.response_solver,
                    dt=dt,
                    compute_sensitivity=need_sens,
                    interaction_mode=cfg.interaction_mode,
                )
                r_ms = (time.perf_counter() - t_r0) * 1000.0
                rec_ms = sum(s.solve_time_ms for st in cand_sols for s in st)
                lower_time_ms += rec_ms
                sens_time_ms += max(0.0, r_ms - rec_ms)
                cand_kkts = tuple(s.kkt for st in cand_sols for s in st)
                if cand_kkts:
                    worst_lower_kkt = KKTResiduals.componentwise_max((worst_lower_kkt, *cand_kkts))

                cand_cost, cand_viol = self._evaluate_objective_and_violation(
                    cand_x, cand_u, cand_agents, world, x_ref, u_ref
                )
                cand_merit = cand_cost + cfg.merit_weight * cand_viol

                if cand_merit <= cur_merit + 1e-6:
                    controls = cand_u
                    ego_traj = cand_x
                    agent_trajs = cand_agents
                    d_agents_dego = cand_sens
                    cur_cost, cur_viol, cur_merit = cand_cost, cand_viol, cand_merit
                    reg = max(cfg.reg_min, reg * 0.5)
                    accepted = True
                    break
                alpha *= 0.5

            if not accepted:
                reg = min(cfg.reg_max, reg * 5.0)
                if reg >= cfg.reg_max:
                    final_status = SolverStatus.ACCEPTABLE
                    break
            elif step_norm < cfg.step_tol:
                final_status = SolverStatus.OPTIMAL
                break
            elif it == max_iters - 1:
                final_status = SolverStatus.MAX_ITER

        total_ms = (time.perf_counter() - t_start) * 1000.0
        diagnostics = SolverDiagnostics(
            status=final_status,
            solve_time_ms=total_ms,
            sqp_iters=sqp_iters,
            qp_iters_total=qp_iters_total,
            lower_solve_time_ms=lower_time_ms,
            sensitivity_time_ms=sens_time_ms,
            upper_qp_time_ms=upper_qp_time_ms,
            upper_primal_res=upper_primal_res,
            upper_dual_res=upper_dual_res,
            worst_lower_kkt=worst_lower_kkt,
            fallback_triggered=False,
            fallback_reason="",
        )

        # Independent hard safety audit (decoupled from solver status!)
        safety_audit = self.safety_auditor.audit(
            ego_trajectory=ego_traj,
            ego_controls=controls,
            agent_trajectories=agent_trajs,
            world=world,
            dt=dt,
            slack_used_max=slack_used_max,
        )

        # Trigger verified braking fallback if solver failed or immediate next step is unsafe
        if cfg.enable_safety_fallback:
            immediate_unsafe = False
            if ego_traj.shape[0] > 1:
                p_e1 = ego_traj[1, :2]
                for j, ag in enumerate(world.agents):
                    if np.linalg.norm(p_e1 - agent_trajs[j, 1, :2]) < (
                        world.ego.radius + ag.radius + cfg.fallback_immediate_margin
                    ):
                        immediate_unsafe = True
                        break
                if not immediate_unsafe:
                    for obs in world.static_obstacles:
                        if point_to_segment_distance(p_e1, obs.p1, obs.p2) < (
                            world.ego.radius + cfg.fallback_immediate_margin
                        ):
                            immediate_unsafe = True
                            break

            if final_status in (SolverStatus.INFEASIBLE, SolverStatus.NUMERICAL_ERROR):
                return self._safe_braking_fallback(world, f"solver_{final_status.value}", diagnostics)
            if immediate_unsafe:
                return self._safe_braking_fallback(world, "immediate_hard_collision_risk", diagnostics)

        self._prev_controls = controls.copy()
        return MPCPlan(
            ego_controls=controls,
            ego_trajectory=ego_traj,
            agent_trajectories=agent_trajs,
            first_control=EgoControl(v=float(controls[0, 0]), omega=float(controls[0, 1])),
            diagnostics=diagnostics,
            safety_audit=safety_audit,
        )
