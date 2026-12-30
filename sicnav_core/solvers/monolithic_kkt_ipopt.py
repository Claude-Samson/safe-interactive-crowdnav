"""Monolithic KKT-NLP IPOPT reference solver (Phase 0 baseline aligned with SICNav T-RO 2024).

Embeds the lower-level ORCA KKT conditions (primal feasibility, dual feasibility,
stationarity, complementarity) directly as constraints inside a single CasADi + IPOPT
NLP, mirroring `sicnav/policy/campc.py` and `sicnav/utils/mpc_utils/mpc_env.py`, so
Phase 0 monolithic KKT-NLP can be benchmarked apples-to-apples against Phase 2
Structured Bilevel SQP / SQP-RTI on identical WorldState scenarios.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import List, Optional, Tuple

import casadi as cs
import numpy as np

from sicnav_core.audit.kkt_safety_audit import HardSafetyAuditor, point_to_segment_distance
from sicnav_core.bilevel.orca_response_solver import ConvexORCAResponseSolver
from sicnav_core.types import (
    EgoControl,
    KKTResiduals,
    MPCPlan,
    SolverDiagnostics,
    SolverStatus,
    WorldState,
)


def _cs_det(v1: cs.MX, v2: cs.MX) -> cs.MX:
    return v1[0] * v2[1] - v1[1] * v2[0]


def _cs_safe_div(num: cs.MX, den: cs.MX) -> cs.MX:
    return num * den / (den * den + 1e-12)


def _cs_pairwise_orca(
    pA: cs.MX,
    vA: cs.MX,
    rA: float,
    pB: cs.MX,
    vB: cs.MX,
    rB: float,
    tau: float = 2.5,
    dt: float = 0.25,
) -> Tuple[cs.MX, cs.MX]:
    """CasADi symbolic pairwise ORCA half-plane matching upstream `orca_casadi.py`."""
    rel_pos = pB - pA
    rel_vel = vA - vB
    dist_sq = cs.dot(rel_pos, rel_pos)
    comb_rad = rA + rB
    comb_rad_sq = comb_rad * comb_rad

    inv_tau = 1.0 / tau
    w = rel_vel - inv_tau * rel_pos
    w_len_sq = cs.dot(w, w)
    w_len = cs.sqrt(w_len_sq + 1e-12)
    dp1 = cs.dot(w, rel_pos)

    # Cutoff circle branch
    unit_w = _cs_safe_div(w, w_len)
    dir_cut = cs.vertcat(unit_w[1], -unit_w[0])
    u_cut = (comb_rad * inv_tau - w_len) * unit_w

    # Leg branch
    leg = cs.sqrt(cs.fabs(dist_sq - comb_rad_sq) + 1e-12)
    dir_left = _cs_safe_div(
        cs.vertcat(rel_pos[0] * leg - rel_pos[1] * comb_rad, rel_pos[0] * comb_rad + rel_pos[1] * leg),
        dist_sq,
    )
    dir_right = _cs_safe_div(
        -cs.vertcat(rel_pos[0] * leg + rel_pos[1] * comb_rad, -rel_pos[0] * comb_rad + rel_pos[1] * leg),
        dist_sq,
    )
    dir_leg = cs.if_else(_cs_det(rel_pos, w) > 0.0, dir_left, dir_right)
    u_leg = cs.dot(rel_vel, dir_leg) * dir_leg - rel_vel

    cond_cut = cs.logic_and(dp1 < 0.0, dp1 * dp1 > comb_rad_sq * w_len_sq)
    dir_nocoll = cs.if_else(cond_cut, dir_cut, dir_leg)
    u_nocoll = cs.if_else(cond_cut, u_cut, u_leg)

    # Current collision branch
    dist = cs.sqrt(dist_sq + 1e-12)
    unit_p = _cs_safe_div(rel_pos, dist)
    protrusion = comb_rad - dist
    n_coll = -unit_p
    dir_coll = cs.vertcat(n_coll[1], -n_coll[0])
    cut_pt = (1.0 / dt) * (protrusion * protrusion) * n_coll
    u_coll = cut_pt + cs.dot(rel_vel - cut_pt, dir_coll) * dir_coll - rel_vel

    cond_nocoll = dist_sq > comb_rad_sq
    line_dir = cs.if_else(cond_nocoll, dir_nocoll, dir_coll)
    u = cs.if_else(cond_nocoll, u_nocoll, u_coll)

    line_pt = vA + 0.5 * u
    line_norm = cs.vertcat(-line_dir[1], line_dir[0])
    line_scalar = cs.dot(line_norm, line_pt)
    return line_norm, line_scalar


@dataclass(frozen=True)
class MonolithicKKTIPOPTConfig:
    horizon: int = 4
    dt: float = 0.25
    pref_speed: float = 0.90
    v_max: float = 0.95
    v_min: float = -0.30
    omega_max: float = (60.0 * np.pi / 180.0) / 0.25
    max_acc: float = 0.50
    max_dcc: float = -1.50
    collision_buffer: float = 0.08
    static_obs_buffer: float = 0.08
    rho_orca_slack: float = 100.0
    comp_relax_eps: float = 1e-4
    ipopt_max_iter: int = 120
    q_pos: float = 2.0
    q_theta: float = 0.10
    q_v: float = 0.50
    r_v: float = 0.20
    r_omega: float = 0.60
    term_q_pos: float = 25.0
    slack_penalty: float = 5000.0


class MonolithicKKTIPOPTBaseline:
    """CasADi Opti + IPOPT monolithic KKT-NLP reference baseline (T-RO 2024 style)."""

    def __init__(self, config: Optional[MonolithicKKTIPOPTConfig] = None) -> None:
        self.config = config or MonolithicKKTIPOPTConfig()
        self.response_solver = ConvexORCAResponseSolver()
        self.safety_auditor = HardSafetyAuditor(
            v_max=self.config.v_max,
            v_min=self.config.v_min,
            omega_max=self.config.omega_max,
            max_acc=self.config.max_acc,
            max_dcc=self.config.max_dcc,
        )
        self._prev_controls: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_controls = None

    def plan(self, world: WorldState) -> MPCPlan:
        t0 = time.perf_counter()
        cfg = self.config
        N = cfg.horizon
        M = world.num_agents
        dt = cfg.dt
        ego = world.ego
        goal = world.ego_goal

        opti = cs.Opti()
        X_e = opti.variable(4, N + 1)
        U_e = opti.variable(2, N)

        # Human states: (4, N+1) per human -> [px, py, vx, vy]
        X_h = [opti.variable(4, N + 1) for _ in range(M)]
        # Human lower-level variables per stage: [vx, vy, xi]
        Z_h = [opti.variable(3, N) for _ in range(M)]
        # Dual multipliers per human per stage: M pairwise (M-1 other + 1 ego) + vmax + xi_nonneg = M + 2
        n_lam = M + 2
        Lam_h = [opti.variable(n_lam, N) for _ in range(M)]

        # Soft collision slacks (matching upstream soft_constraints=true)
        S_coll = opti.variable(max(1, M + len(world.static_obstacles)), N)
        opti.subject_to(cs.vec(S_coll) >= 0)

        # Initial conditions
        opti.subject_to(X_e[:, 0] == ego.as_array())
        for i, ag in enumerate(world.agents):
            opti.subject_to(X_h[i][:, 0] == np.array([ag.x, ag.y, ag.vx, ag.vy]))

        # Reference carrot
        diff_g = goal - ego.pos
        dist_g = float(np.linalg.norm(diff_g))
        dir_g = diff_g / max(dist_g, 1e-6)
        v_des = min(cfg.pref_speed, dist_g / (N * dt))

        cost = 0
        kkt_exprs = []
        for k in range(N):
            # Ego dynamics
            th_next = X_e[2, k] + dt * U_e[1, k]
            opti.subject_to(X_e[0, k + 1] == X_e[0, k] + dt * U_e[0, k] * cs.cos(th_next))
            opti.subject_to(X_e[1, k + 1] == X_e[1, k] + dt * U_e[0, k] * cs.sin(th_next))
            opti.subject_to(X_e[2, k + 1] == th_next)
            opti.subject_to(X_e[3, k + 1] == U_e[0, k])

            # Ego bounds & accel
            opti.subject_to(opti.bounded(cfg.v_min, U_e[0, k], cfg.v_max))
            opti.subject_to(opti.bounded(-cfg.omega_max, U_e[1, k], cfg.omega_max))
            opti.subject_to(
                opti.bounded(cfg.max_dcc * dt, U_e[0, k] - X_e[3, k], cfg.max_acc * dt)
            )

            # Stage cost
            step_d = min(dist_g, k * dt * cfg.pref_speed)
            p_ref = ego.pos + step_d * dir_g
            cost += 0.5 * (
                cfg.q_pos * ((X_e[0, k] - p_ref[0]) ** 2 + (X_e[1, k] - p_ref[1]) ** 2)
                + cfg.q_v * (X_e[3, k] - v_des) ** 2
                + cfg.r_v * (U_e[0, k] - v_des) ** 2
                + cfg.r_omega * (U_e[1, k] ** 2)
            )

            # Human KKT conditions embedded in monolithic NLP
            p_ego_k = X_e[0:2, k]
            v_ego_k = cs.vertcat(X_e[3, k] * cs.cos(X_e[2, k]), X_e[3, k] * cs.sin(X_e[2, k]))

            for i, ag in enumerate(world.agents):
                v_var = Z_h[i][0:2, k]
                xi_var = Z_h[i][2, k]
                lam_var = Lam_h[i][:, k]

                # Human state transition
                opti.subject_to(X_h[i][0:2, k + 1] == X_h[i][0:2, k] + dt * v_var)
                opti.subject_to(X_h[i][2:4, k + 1] == v_var)

                # Preferred velocity
                raw_vp = (ag.goal - X_h[i][0:2, k]) / dt
                mag_vp = cs.sqrt(cs.dot(raw_vp, raw_vp) + 1e-6)
                v_pref = cs.if_else(mag_vp >= ag.v_max, raw_vp / mag_vp * (ag.v_max - 1e-3), raw_vp)

                # Lower-level constraints g(z) <= 0
                g_list = []
                n_pair_list = []
                rad_A = ag.effective_radius + 0.01
                for j, other in enumerate(world.agents):
                    if j == i:
                        continue
                    n_ij, c_ij = _cs_pairwise_orca(
                        X_h[i][0:2, k],
                        X_h[i][2:4, k],
                        rad_A,
                        X_h[j][0:2, k],
                        X_h[j][2:4, k],
                        other.effective_radius + 0.01,
                        dt=dt,
                    )
                    n_pair_list.append(n_ij)
                    g_list.append(-cs.dot(n_ij, v_var) + c_ij - xi_var)

                n_ie, c_ie = _cs_pairwise_orca(
                    X_h[i][0:2, k],
                    X_h[i][2:4, k],
                    rad_A,
                    p_ego_k,
                    v_ego_k,
                    ego.radius + ag.safety_space + 0.01,
                    dt=dt,
                )
                n_pair_list.append(n_ie)
                g_list.append(-cs.dot(n_ie, v_var) + c_ie - xi_var)
                g_list.append(cs.dot(v_var, v_var) - ag.v_max ** 2)
                g_list.append(-xi_var)

                g_vec = cs.vertcat(*g_list)
                # Explicit analytical Lagrangian gradient w.r.t. z = [vx, vy, xi]
                # (avoids cs.gradient error on Opti variable slices and is exact)
                grad_v = 2.0 * (v_var - v_pref)
                grad_xi = 2.0 * cfg.rho_orca_slack * xi_var
                for p_idx, n_p in enumerate(n_pair_list):
                    grad_v = grad_v - lam_var[p_idx] * n_p
                    grad_xi = grad_xi - lam_var[p_idx]
                n_pair = len(n_pair_list)
                grad_v = grad_v + lam_var[n_pair] * (2.0 * v_var)
                grad_xi = grad_xi - lam_var[n_pair + 1]
                grad_L = cs.vertcat(grad_v, grad_xi)

                kkt_exprs.append((g_vec, lam_var, grad_L))

                # Embed KKT conditions (with relaxed complementarity as in MPCC)
                opti.subject_to(g_vec <= 0)
                opti.subject_to(lam_var >= 0)
                opti.subject_to(grad_L == 0)
                opti.subject_to(lam_var * (-g_vec) <= cfg.comp_relax_eps)

            # Soft collision avoidance at stage k+1
            for j, ag in enumerate(world.agents):
                req = ego.radius + ag.radius + cfg.collision_buffer
                d_sq = cs.sumsqr(X_e[0:2, k + 1] - X_h[j][0:2, k + 1])
                opti.subject_to(d_sq + S_coll[j, k] >= req ** 2)
                cost += cfg.slack_penalty * (S_coll[j, k] + 10.0 * S_coll[j, k] ** 2)

            for s_i, obs in enumerate(world.static_obstacles):
                p1 = cs.DM(obs.p1)
                p2 = cs.DM(obs.p2)
                seg = p2 - p1
                t_proj = cs.fmax(0.0, cs.fmin(1.0, cs.dot(X_e[0:2, k + 1] - p1, seg) / (cs.dot(seg, seg) + 1e-12)))
                closest = p1 + t_proj * seg
                req = ego.radius + cfg.static_obs_buffer
                d_sq = cs.sumsqr(X_e[0:2, k + 1] - closest)
                opti.subject_to(d_sq + S_coll[M + s_i, k] >= req ** 2)
                cost += cfg.slack_penalty * (S_coll[M + s_i, k] + 10.0 * S_coll[M + s_i, k] ** 2)

        # Terminal cost
        p_ref_N = ego.pos + min(dist_g, N * dt * cfg.pref_speed) * dir_g
        cost += 0.5 * cfg.term_q_pos * ((X_e[0, N] - p_ref_N[0]) ** 2 + (X_e[1, N] - p_ref_N[1]) ** 2)
        opti.minimize(cost)

        # Warm-start initialization
        u_ws = np.zeros((2, N), dtype=np.float64)
        if self._prev_controls is not None:
            u_ws = np.vstack([self._prev_controls[1:], self._prev_controls[-1:]]).T
        else:
            u_ws[0, :] = v_des
        opti.set_initial(U_e, u_ws)
        x_ws = np.zeros((4, N + 1), dtype=np.float64)
        x_ws[:, 0] = ego.as_array()
        for k in range(N):
            th_n = x_ws[2, k] + dt * u_ws[1, k]
            x_ws[:, k + 1] = [
                x_ws[0, k] + dt * u_ws[0, k] * np.cos(th_n),
                x_ws[1, k] + dt * u_ws[0, k] * np.sin(th_n),
                th_n,
                u_ws[0, k],
            ]
        opti.set_initial(X_e, x_ws)
        for i, ag in enumerate(world.agents):
            xh_ws = np.zeros((4, N + 1), dtype=np.float64)
            xh_ws[:, 0] = [ag.x, ag.y, ag.vx, ag.vy]
            for k in range(N):
                xh_ws[:, k + 1] = [xh_ws[0, k] + dt * ag.vx, xh_ws[1, k] + dt * ag.vy, ag.vx, ag.vy]
            opti.set_initial(X_h[i], xh_ws)
            zh_ws = np.zeros((3, N), dtype=np.float64)
            zh_ws[0, :] = ag.vx
            zh_ws[1, :] = ag.vy
            opti.set_initial(Z_h[i], zh_ws)
            opti.set_initial(Lam_h[i], np.full((n_lam, N), 0.01))

        opts = {
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": cfg.ipopt_max_iter,
            "ipopt.tol": 1e-4,
        }
        opti.solver("ipopt", opts)

        fallback_triggered = False
        fallback_reason = ""
        slack_max = 0.0
        kkt_list: List[KKTResiduals] = []
        ipopt_iters = 0

        try:
            sol = opti.solve()
            ego_traj = np.asarray(sol.value(X_e), dtype=np.float64).T
            controls = np.asarray(sol.value(U_e), dtype=np.float64).T
            agent_trajs = np.zeros((M, N + 1, 4), dtype=np.float64)
            for i in range(M):
                agent_trajs[i] = np.asarray(sol.value(X_h[i]), dtype=np.float64).T
            slack_max = float(np.max(sol.value(S_coll)))
            stats = sol.stats()
            ipopt_iters = int(stats.get("iter_count", 0))
            ret_stat = str(stats.get("return_status", ""))
            status = SolverStatus.OPTIMAL if "Succeeded" in ret_stat else SolverStatus.ACCEPTABLE

            # Independently audit embedded lower-level KKT residuals
            for g_expr, lam_expr, grad_expr in kkt_exprs:
                g_val = np.asarray(sol.value(g_expr), dtype=np.float64).reshape(-1)
                lam_val = np.asarray(sol.value(lam_expr), dtype=np.float64).reshape(-1)
                grad_val = np.asarray(sol.value(grad_expr), dtype=np.float64).reshape(-1)
                kkt_list.append(
                    KKTResiduals(
                        primal_inf=float(np.max(np.maximum(0.0, g_val))),
                        dual_inf=float(np.max(np.maximum(0.0, -lam_val))),
                        stationarity_inf=float(np.max(np.abs(grad_val))),
                        complementarity_inf=float(np.max(np.abs(lam_val * g_val))),
                    )
                )
        except Exception as exc:
            fallback_triggered = True
            fallback_reason = f"ipopt_failed:{type(exc).__name__}"
            status = SolverStatus.FALLBACK
            controls = np.zeros((N, 2), dtype=np.float64)
            v_cur = ego.v
            for k in range(N):
                v_next = max(0.0, v_cur + cfg.max_dcc * dt) if v_cur > 0 else min(0.0, v_cur + cfg.max_acc * dt)
                controls[k] = [v_next, 0.0]
                v_cur = v_next
            ego_traj = np.zeros((N + 1, 4), dtype=np.float64)
            ego_traj[0] = ego.as_array()
            for k in range(N):
                th_n = ego_traj[k, 2] + dt * controls[k, 1]
                ego_traj[k + 1] = [
                    ego_traj[k, 0] + dt * controls[k, 0] * np.cos(th_n),
                    ego_traj[k, 1] + dt * controls[k, 0] * np.sin(th_n),
                    th_n,
                    controls[k, 0],
                ]
            agent_trajs = np.zeros((M, N + 1, 4), dtype=np.float64)
            for i, ag in enumerate(world.agents):
                agent_trajs[i, 0] = [ag.x, ag.y, ag.vx, ag.vy]
                for k in range(N):
                    agent_trajs[i, k + 1] = [
                        agent_trajs[i, k, 0] + dt * ag.vx,
                        agent_trajs[i, k, 1] + dt * ag.vy,
                        ag.vx,
                        ag.vy,
                    ]

        total_ms = (time.perf_counter() - t0) * 1000.0
        safety = self.safety_auditor.audit(ego_traj, controls, agent_trajs, world, dt, slack_used_max=slack_max)
        worst_kkt = KKTResiduals.componentwise_max(tuple(kkt_list)) if kkt_list else KKTResiduals.zero()
        diag = SolverDiagnostics(
            status=status,
            solve_time_ms=total_ms,
            sqp_iters=ipopt_iters,
            qp_iters_total=ipopt_iters,
            lower_solve_time_ms=0.0,
            sensitivity_time_ms=0.0,
            upper_qp_time_ms=total_ms,
            upper_primal_res=0.0,
            upper_dual_res=0.0,
            worst_lower_kkt=worst_kkt,
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
        )
        self._prev_controls = controls.copy()
        return MPCPlan(
            ego_controls=controls,
            ego_trajectory=ego_traj,
            agent_trajectories=agent_trajs,
            first_control=EgoControl(v=float(controls[0, 0]), omega=float(controls[0, 1])),
            diagnostics=diag,
            safety_audit=safety,
        )
