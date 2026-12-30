"""Convex lower-level ORCA response solver (Phase 2).

Replaces monolithic KKT-NLP embedding with an explicit, auditable convex solver:
- Mode `QP_POLYGON` (default): inscribes the speed (and optional accel) circle into an
  M-sided regular polygon (inner-safe approximation), forming a strictly convex QP solved
  by Clarabel (default, ~1e-10 KKT accuracy) or OSQP.
- Mode `SOCP_EXACT` (comparison switch): exact Euclidean speed disk (and optional accel
  disk) solved as a Second-Order Cone Program via Clarabel.

Every solve returns primal variables, dual multipliers, active-set mask, degeneracy flag,
and all four independently audited KKT residuals (primal, dual, stationarity, complementarity).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from sicnav_core.audit.kkt_safety_audit import (
    compute_general_kkt_residuals,
    compute_qp_kkt_residuals,
)
from sicnav_core.behavior.orca_geometry import (
    ORCAHalfPlane,
    compute_pairwise_orca_with_jacobian,
    compute_preferred_velocity_with_jacobian,
    compute_static_orca_halfplane,
)
from sicnav_core.types import (
    AgentState,
    EgoState,
    KKTResiduals,
    LowerLevelMode,
    ResponseSolution,
    SolverStatus,
    StaticObstacle,
)


@dataclass(frozen=True)
class ConvexORCAResponseConfig:
    """Configuration for the lower-level convex ORCA response problem."""

    mode: LowerLevelMode = LowerLevelMode.QP_POLYGON
    qp_backend: str = "clarabel"  # 'clarabel' | 'osqp'
    polygon_sides: int = 16  # M-gon inner approximation for speed/accel circle
    rho_orca_slack: float = 100.0  # matches upstream orca_casadi.py (100 * xi^2)
    enable_accel_constraint: bool = False
    rho_accel_slack: float = 50.0  # matches upstream orca_casadi_new.py (50 * xi_a^2)
    time_horizon: float = 2.5
    time_horizon_obst: float = 1.5
    responsibility: float = 0.5
    divide_v_pref_by_dt: bool = True
    active_tol_dual: float = 1e-6
    active_tol_primal: float = 1e-6
    static_obs_fallback_slack_weight: float = 1000.0
    extra_radius_padding: float = 0.01  # matches upstream `agent_radii + 0.01 + safety_space`


@dataclass(frozen=True)
class LowerLevelQPData:
    """Full parameterized QP representation and geometric Jacobians for implicit diff."""

    H: np.ndarray  # (d, d)
    q: np.ndarray  # (d,)
    G: np.ndarray  # (m, d)
    h: np.ndarray  # (m,)
    constraint_names: Tuple[str, ...]
    # Metadata mapping inequality rows back to geometric sources for analytical differentiation
    pairwise_rows: Tuple[Tuple[int, int, ORCAHalfPlane], ...]  # (row_idx, other_agent_idx_or_-1_ego, hp)
    static_rows: Tuple[Tuple[int, ORCAHalfPlane], ...]  # (row_idx, hp)
    dv_pref_dposA: np.ndarray  # (2, 2)
    accel_row_indices: Tuple[int, ...] = ()
    polygon_normals: Optional[np.ndarray] = None  # (M, 2)


def _polygon_halfspaces(num_sides: int) -> Tuple[np.ndarray, float]:
    """Return unit outward normals (M, 2) and inner-safe radius scale cos(pi / M).

    For all m: normals[m] @ v <= v_max * cos(pi / M) implies ||v||_2 <= v_max strictly.
    """
    angles = np.linspace(0.0, 2.0 * np.pi, num_sides, endpoint=False)
    normals = np.column_stack([np.cos(angles), np.sin(angles)])
    inner_scale = float(np.cos(np.pi / num_sides))
    return normals, inner_scale


class ConvexORCAResponseSolver:
    """Standalone auditable convex ORCA response solver (QP polygon + SOCP exact)."""

    def __init__(self, config: Optional[ConvexORCAResponseConfig] = None) -> None:
        self.config = config or ConvexORCAResponseConfig()
        self._poly_normals, self._poly_scale = _polygon_halfspaces(self.config.polygon_sides)

    def build_qp_data(
        self,
        agent: AgentState,
        other_agents: Sequence[AgentState],
        ego: EgoState,
        static_obstacles: Sequence[StaticObstacle],
        dt: float,
        compute_jacobians: bool = True,
        slack_static_obs: bool = False,
    ) -> LowerLevelQPData:
        """Assemble the strictly convex QP: min 0.5 z^T H z + q^T z  s.t.  G z <= h."""
        cfg = self.config
        use_acc = cfg.enable_accel_constraint
        d = 4 if use_acc else 3  # [vx, vy, xi_orca (, xi_acc)]

        v_pref, dv_pref_dpos = compute_preferred_velocity_with_jacobian(
            pos=agent.pos,
            goal=agent.goal,
            v_max=agent.v_max,
            dt=dt,
            divide_by_dt=cfg.divide_v_pref_by_dt,
        )

        # Objective: ||v - v_pref||^2 + rho_xi * xi^2 (+ rho_acc * xi_acc^2)
        # In 0.5 z^T H z + q^T z form:
        diag_H = [2.0, 2.0, 2.0 * cfg.rho_orca_slack]
        q_list = [-2.0 * float(v_pref[0]), -2.0 * float(v_pref[1]), 0.0]
        if use_acc:
            diag_H.append(2.0 * cfg.rho_accel_slack)
            q_list.append(0.0)
        H = np.diag(np.array(diag_H, dtype=np.float64))
        q = np.array(q_list, dtype=np.float64)

        G_rows: List[np.ndarray] = []
        h_vals: List[float] = []
        names: List[str] = []
        pairwise_rows: List[Tuple[int, int, ORCAHalfPlane]] = []
        static_rows: List[Tuple[int, ORCAHalfPlane]] = []

        rad_A = agent.effective_radius + cfg.extra_radius_padding

        # 1. Pairwise ORCA against other agents
        for other in other_agents:
            if other.agent_id == agent.agent_id:
                continue
            rad_B = other.effective_radius + cfg.extra_radius_padding
            hp = compute_pairwise_orca_with_jacobian(
                pos_A=agent.pos,
                vel_A=agent.vel,
                rad_A=rad_A,
                pos_B=other.pos,
                vel_B=other.vel,
                rad_B=rad_B,
                time_horizon=cfg.time_horizon,
                dt=dt,
                responsibility=cfg.responsibility,
                compute_jacobians=compute_jacobians,
            )
            row = np.zeros(d, dtype=np.float64)
            row[0:2] = -hp.normal
            row[2] = -1.0  # -n^T v - xi <= -c
            row_idx = len(G_rows)
            G_rows.append(row)
            h_vals.append(-hp.scalar)
            names.append(f"orca_agent_{other.agent_id}")
            pairwise_rows.append((row_idx, other.agent_id, hp))

        # 2. Pairwise ORCA against Ego (other_id = -1)
        rad_ego = ego.radius + agent.safety_space + cfg.extra_radius_padding
        hp_ego = compute_pairwise_orca_with_jacobian(
            pos_A=agent.pos,
            vel_A=agent.vel,
            rad_A=rad_A,
            pos_B=ego.pos,
            vel_B=ego.vel,
            rad_B=rad_ego,
            time_horizon=cfg.time_horizon,
            dt=dt,
            responsibility=cfg.responsibility,
            compute_jacobians=compute_jacobians,
        )
        row_ego = np.zeros(d, dtype=np.float64)
        row_ego[0:2] = -hp_ego.normal
        row_ego[2] = -1.0
        row_idx = len(G_rows)
        G_rows.append(row_ego)
        h_vals.append(-hp_ego.scalar)
        names.append("orca_ego")
        pairwise_rows.append((row_idx, -1, hp_ego))

        # 3. Static obstacle ORCA half-planes
        for s_idx, obs in enumerate(static_obstacles):
            hp_s = compute_static_orca_halfplane(
                pos=agent.pos,
                vel=agent.vel,
                rad=rad_A,
                p1_raw=obs.p1,
                p2_raw=obs.p2,
                time_horizon_obst=cfg.time_horizon_obst,
                compute_jacobians=compute_jacobians,
            )
            row_s = np.zeros(d, dtype=np.float64)
            row_s[0:2] = -hp_s.normal
            if slack_static_obs:
                row_s[2] = -1.0
            row_idx = len(G_rows)
            G_rows.append(row_s)
            h_vals.append(-hp_s.scalar)
            names.append(f"orca_static_{s_idx}")
            static_rows.append((row_idx, hp_s))

        # 4. Speed polygon constraints (inner-safe inscribed M-gon)
        v_poly_rhs = agent.v_max * self._poly_scale
        for m in range(self._poly_normals.shape[0]):
            row_v = np.zeros(d, dtype=np.float64)
            row_v[0:2] = self._poly_normals[m]
            G_rows.append(row_v)
            h_vals.append(v_poly_rhs)
            names.append(f"vmax_poly_{m}")

        # 5. Optional acceleration polygon constraints
        accel_rows: List[int] = []
        if use_acc:
            dv_max_poly = agent.max_acc * dt * self._poly_scale
            v_cur = agent.vel
            for m in range(self._poly_normals.shape[0]):
                nm = self._poly_normals[m]
                row_a = np.zeros(d, dtype=np.float64)
                row_a[0:2] = nm
                row_a[3] = -1.0  # nm^T (v - v_cur) - xi_a <= dv_max_poly
                accel_rows.append(len(G_rows))
                G_rows.append(row_a)
                h_vals.append(dv_max_poly + float(np.dot(nm, v_cur)))
                names.append(f"amax_poly_{m}")

        # 6. Slack non-negativity: -xi <= 0 (, -xi_a <= 0)
        row_xi = np.zeros(d, dtype=np.float64)
        row_xi[2] = -1.0
        G_rows.append(row_xi)
        h_vals.append(0.0)
        names.append("slack_orca_nonneg")

        if use_acc:
            row_xia = np.zeros(d, dtype=np.float64)
            row_xia[3] = -1.0
            G_rows.append(row_xia)
            h_vals.append(0.0)
            names.append("slack_acc_nonneg")

        G = np.vstack(G_rows) if G_rows else np.zeros((0, d), dtype=np.float64)
        h = np.array(h_vals, dtype=np.float64)

        return LowerLevelQPData(
            H=H,
            q=q,
            G=G,
            h=h,
            constraint_names=tuple(names),
            pairwise_rows=tuple(pairwise_rows),
            static_rows=tuple(static_rows),
            dv_pref_dposA=dv_pref_dpos,
            accel_row_indices=tuple(accel_rows),
            polygon_normals=self._poly_normals,
        )

    def solve_agent_with_qp_data(
        self,
        agent: AgentState,
        other_agents: Sequence[AgentState],
        ego: EgoState,
        static_obstacles: Sequence[StaticObstacle],
        dt: float,
        compute_jacobians: bool = True,
    ) -> Tuple[ResponseSolution, LowerLevelQPData]:
        """Solve lower-level response and also return parameterized QP data for implicit diff."""
        if self.config.mode == LowerLevelMode.SOCP_EXACT:
            # Build QP data too only if Jacobians needed for comparison; solve exact SOCP
            sol = self._solve_socp_exact(agent, other_agents, ego, static_obstacles, dt)
            qp_data = self.build_qp_data(
                agent, other_agents, ego, static_obstacles, dt, compute_jacobians=compute_jacobians
            )
            return sol, qp_data

        t0 = time.perf_counter()
        qp_data = self.build_qp_data(
            agent, other_agents, ego, static_obstacles, dt, compute_jacobians=compute_jacobians
        )
        z, lam, status = self._solve_qp_backend(qp_data.H, qp_data.q, qp_data.G, qp_data.h)
        degenerate = False

        # Fallback if unslacked static obstacle ORCA creates infeasibility in tight corners
        if status in (SolverStatus.INFEASIBLE, SolverStatus.NUMERICAL_ERROR) and len(static_obstacles) > 0:
            degenerate = True
            qp_data = self.build_qp_data(
                agent,
                other_agents,
                ego,
                static_obstacles,
                dt,
                compute_jacobians=compute_jacobians,
                slack_static_obs=True,
            )
            z, lam, status = self._solve_qp_backend(qp_data.H, qp_data.q, qp_data.G, qp_data.h)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        g_val = qp_data.G @ z - qp_data.h
        kkt = compute_qp_kkt_residuals(qp_data.H, qp_data.q, qp_data.G, qp_data.h, z, lam)

        active_mask = (lam > self.config.active_tol_dual) | (g_val > -self.config.active_tol_primal)
        slack_orca = float(z[2])
        slack_acc = float(z[3]) if z.size > 3 else 0.0
        if slack_orca > 1e-4 or slack_acc > 1e-4:
            degenerate = True

        sol = ResponseSolution(
            agent_id=agent.agent_id,
            velocity=z[:2].copy(),
            slack_orca=slack_orca,
            slack_acc=slack_acc,
            primal=z,
            dual=lam,
            constraints_val=g_val,
            constraint_names=qp_data.constraint_names,
            active_mask=active_mask,
            kkt=kkt,
            status=status,
            solve_time_ms=elapsed_ms,
            degenerate=degenerate,
        )
        return sol, qp_data

    def solve_agent(
        self,
        agent: AgentState,
        other_agents: Sequence[AgentState],
        ego: EgoState,
        static_obstacles: Sequence[StaticObstacle],
        dt: float,
    ) -> ResponseSolution:
        """Implement ResponseSolver protocol."""
        sol, _ = self.solve_agent_with_qp_data(
            agent, other_agents, ego, static_obstacles, dt, compute_jacobians=False
        )
        return sol

    def _solve_qp_backend(
        self,
        H: np.ndarray,
        q: np.ndarray,
        G: np.ndarray,
        h: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, SolverStatus]:
        """Solve strictly convex QP: min 0.5 z^T H z + q^T z  s.t.  G z <= h."""
        backend = self.config.qp_backend.lower()
        if backend == "clarabel":
            return self._solve_qp_clarabel(H, q, G, h)
        elif backend == "osqp":
            return self._solve_qp_osqp(H, q, G, h)
        raise ValueError(f"Unsupported qp_backend: {self.config.qp_backend}")

    def _solve_qp_clarabel(
        self,
        H: np.ndarray,
        q: np.ndarray,
        G: np.ndarray,
        h: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, SolverStatus]:
        import clarabel

        P_csc = sp.csc_matrix(sp.triu(H))
        A_csc = sp.csc_matrix(G)
        b_vec = np.asarray(h, dtype=np.float64)
        cones = [clarabel.NonnegativeConeT(G.shape[0])]

        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.tol_gap_abs = 1e-10
        settings.tol_gap_rel = 1e-10
        settings.tol_feas = 1e-10

        solver = clarabel.DefaultSolver(P_csc, q, A_csc, b_vec, cones, settings)
        res = solver.solve()

        st_name = str(res.status)
        if "Solved" in st_name and "Almost" not in st_name:
            status = SolverStatus.OPTIMAL
        elif "AlmostSolved" in st_name:
            status = SolverStatus.ACCEPTABLE
        elif "Infeasible" in st_name:
            status = SolverStatus.INFEASIBLE
        elif "MaxIterations" in st_name:
            status = SolverStatus.MAX_ITER
        else:
            status = SolverStatus.NUMERICAL_ERROR

        z = np.asarray(res.x, dtype=np.float64) if res.x is not None else np.zeros(H.shape[0])
        lam = np.asarray(res.z, dtype=np.float64) if res.z is not None else np.zeros(G.shape[0])
        lam = np.maximum(0.0, lam)
        return z, lam, status

    def _solve_qp_osqp(
        self,
        H: np.ndarray,
        q: np.ndarray,
        G: np.ndarray,
        h: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, SolverStatus]:
        import osqp

        P_csc = sp.csc_matrix(sp.triu(H))
        A_csc = sp.csc_matrix(G)
        l_vec = np.full(G.shape[0], -np.inf, dtype=np.float64)
        u_vec = np.asarray(h, dtype=np.float64)

        prob = osqp.OSQP()
        prob.setup(
            P=P_csc,
            q=q,
            A=A_csc,
            l=l_vec,
            u=u_vec,
            verbose=False,
            eps_abs=1e-9,
            eps_rel=1e-9,
            polishing=True,
            max_iter=4000,
        )
        res = prob.solve()
        st = res.info.status_val
        if st == 1:
            status = SolverStatus.OPTIMAL
        elif st == 2:
            status = SolverStatus.ACCEPTABLE
        elif st in (-3, -4):
            status = SolverStatus.INFEASIBLE
        elif st == -2:
            status = SolverStatus.MAX_ITER
        else:
            status = SolverStatus.NUMERICAL_ERROR

        z = np.asarray(res.x, dtype=np.float64) if res.x is not None else np.zeros(H.shape[0])
        lam = np.asarray(res.y, dtype=np.float64) if res.y is not None else np.zeros(G.shape[0])
        lam = np.maximum(0.0, lam)
        return z, lam, status

    def _solve_socp_exact(
        self,
        agent: AgentState,
        other_agents: Sequence[AgentState],
        ego: EgoState,
        static_obstacles: Sequence[StaticObstacle],
        dt: float,
    ) -> ResponseSolution:
        """Exact Euclidean disk speed constraint (and optional accel disk) via Clarabel SOCP.

        Formulation:
            min_{v, xi}  ||v - v_pref||^2 + rho_xi * xi^2
            s.t.  -n_j^T v - xi <= -c_j       (pairwise ORCA)
                  -n_s^T v      <= -c_s       (static ORCA)
                  -xi           <= 0
                  ||v||_2       <= v_max      <=>  (v_max, v_x, v_y) in SOC(3)
        """
        import clarabel

        t0 = time.perf_counter()
        cfg = self.config
        d = 3  # [vx, vy, xi] (SOCP exact reference focuses on speed circle exactness)

        v_pref, _ = compute_preferred_velocity_with_jacobian(
            pos=agent.pos,
            goal=agent.goal,
            v_max=agent.v_max,
            dt=dt,
            divide_by_dt=cfg.divide_v_pref_by_dt,
        )

        H = np.diag(np.array([2.0, 2.0, 2.0 * cfg.rho_orca_slack], dtype=np.float64))
        q = np.array([-2.0 * float(v_pref[0]), -2.0 * float(v_pref[1]), 0.0], dtype=np.float64)

        G_lin: List[np.ndarray] = []
        h_lin: List[float] = []
        names: List[str] = []
        rad_A = agent.effective_radius + cfg.extra_radius_padding

        for other in other_agents:
            if other.agent_id == agent.agent_id:
                continue
            rad_B = other.effective_radius + cfg.extra_radius_padding
            hp = compute_pairwise_orca_with_jacobian(
                pos_A=agent.pos,
                vel_A=agent.vel,
                rad_A=rad_A,
                pos_B=other.pos,
                vel_B=other.vel,
                rad_B=rad_B,
                time_horizon=cfg.time_horizon,
                dt=dt,
                responsibility=cfg.responsibility,
                compute_jacobians=False,
            )
            G_lin.append(np.array([-hp.normal[0], -hp.normal[1], -1.0], dtype=np.float64))
            h_lin.append(-hp.scalar)
            names.append(f"orca_agent_{other.agent_id}")

        rad_ego = ego.radius + agent.safety_space + cfg.extra_radius_padding
        hp_ego = compute_pairwise_orca_with_jacobian(
            pos_A=agent.pos,
            vel_A=agent.vel,
            rad_A=rad_A,
            pos_B=ego.pos,
            vel_B=ego.vel,
            rad_B=rad_ego,
            time_horizon=cfg.time_horizon,
            dt=dt,
            responsibility=cfg.responsibility,
            compute_jacobians=False,
        )
        G_lin.append(np.array([-hp_ego.normal[0], -hp_ego.normal[1], -1.0], dtype=np.float64))
        h_lin.append(-hp_ego.scalar)
        names.append("orca_ego")

        for s_idx, obs in enumerate(static_obstacles):
            hp_s = compute_static_orca_halfplane(
                pos=agent.pos,
                vel=agent.vel,
                rad=rad_A,
                p1_raw=obs.p1,
                p2_raw=obs.p2,
                time_horizon_obst=cfg.time_horizon_obst,
                compute_jacobians=False,
            )
            G_lin.append(np.array([-hp_s.normal[0], -hp_s.normal[1], 0.0], dtype=np.float64))
            h_lin.append(-hp_s.scalar)
            names.append(f"orca_static_{s_idx}")

        # -xi <= 0
        G_lin.append(np.array([0.0, 0.0, -1.0], dtype=np.float64))
        h_lin.append(0.0)
        names.append("slack_orca_nonneg")

        n_lin = len(G_lin)
        G_lin_mat = np.vstack(G_lin)
        h_lin_vec = np.array(h_lin, dtype=np.float64)

        # Clarabel cone constraint: A z + s = b, s in K
        # For NonnegativeCone: G_lin z + s = h_lin, s >= 0  <=>  G_lin z <= h_lin
        # For SOC(3): s_soc = [v_max, vx, vy] in SOC(3)  <=>  A_soc z + s_soc = b_soc
        #   with A_soc = [[0, 0, 0], [-1, 0, 0], [0, -1, 0]], b_soc = [v_max, 0, 0]
        A_soc = np.array(
            [[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
            dtype=np.float64,
        )
        b_soc = np.array([agent.v_max, 0.0, 0.0], dtype=np.float64)

        A_full = sp.csc_matrix(np.vstack([G_lin_mat, A_soc]))
        b_full = np.concatenate([h_lin_vec, b_soc])
        P_csc = sp.csc_matrix(sp.triu(H))
        cones = [clarabel.NonnegativeConeT(n_lin), clarabel.SecondOrderConeT(3)]

        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.tol_gap_abs = 1e-10
        settings.tol_gap_rel = 1e-10
        settings.tol_feas = 1e-10

        solver = clarabel.DefaultSolver(P_csc, q, A_full, b_full, cones, settings)
        res = solver.solve()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        st_name = str(res.status)
        if "Solved" in st_name and "Almost" not in st_name:
            status = SolverStatus.OPTIMAL
        elif "AlmostSolved" in st_name:
            status = SolverStatus.ACCEPTABLE
        elif "Infeasible" in st_name:
            status = SolverStatus.INFEASIBLE
        else:
            status = SolverStatus.NUMERICAL_ERROR

        z = np.asarray(res.x, dtype=np.float64) if res.x is not None else np.zeros(d)
        dual_all = np.asarray(res.z, dtype=np.float64) if res.z is not None else np.zeros(n_lin + 3)
        lam_lin = np.maximum(0.0, dual_all[:n_lin])
        mu_soc = dual_all[n_lin:]  # (3,) dual in SOC(3): [mu_0, mu_x, mu_y]

        # Convert exact SOC dual to equivalent QCQP constraint g_v(z) = v^T v - v_max^2 <= 0
        # Stationarity of SOCP: grad_f(z) + G_lin^T lam_lin + A_soc^T mu_soc = 0
        # Note A_soc^T mu_soc = [-mu_x, -mu_y, 0]^T.
        # At boundary ||v|| = v_max, complementary slackness gives [-mu_x, -mu_y] = (mu_0 / v_max) * v
        # Since grad(v^T v - v_max^2) = [2 vx, 2 vy, 0], equivalent lam_quad = mu_0 / (2 * v_max).
        lam_quad = max(0.0, float(mu_soc[0]) / max(2.0 * agent.v_max, 1e-12))

        g_lin_val = G_lin_mat @ z - h_lin_vec
        g_quad_val = float(np.dot(z[:2], z[:2]) - agent.v_max * agent.v_max)
        g_all = np.append(g_lin_val, g_quad_val)
        lam_all = np.append(lam_lin, lam_quad)
        jac_g = np.vstack([G_lin_mat, np.array([[2.0 * z[0], 2.0 * z[1], 0.0]], dtype=np.float64)])
        grad_f = H @ z + q

        kkt = compute_general_kkt_residuals(grad_f, g_all, jac_g, lam_all)
        names.append("vmax_exact_circle")
        active_mask = (lam_all > cfg.active_tol_dual) | (g_all > -cfg.active_tol_primal)

        return ResponseSolution(
            agent_id=agent.agent_id,
            velocity=z[:2].copy(),
            slack_orca=float(z[2]),
            slack_acc=0.0,
            primal=z,
            dual=lam_all,
            constraints_val=g_all,
            constraint_names=tuple(names),
            active_mask=active_mask,
            kkt=kkt,
            status=status,
            solve_time_ms=elapsed_ms,
            degenerate=float(z[2]) > 1e-4,
        )
