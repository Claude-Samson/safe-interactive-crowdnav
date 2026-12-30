"""KKT implicit differentiation & multi-step coupled response sensitivity propagation (Phase 2).

Computes exact sensitivities dv_i* / d(x_ego, x_i, x_j) of the lower-level convex ORCA
response QP without monolithic KKT-NLP embedding.

Mathematical form for strictly convex QP:
    min_z  0.5 z^T H z + q(theta)^T z   s.t.  G(theta) z <= h(theta)

At optimal (z*, lam*), differentiating the KKT system gives:
    [ H                 G^T              ] [ dz*   ]   [ -dq - (dG)^T lam*        ]
    [ diag(lam*) G      diag(g) - reg*I  ] [ dlam* ] = [ -diag(lam*)(dG z* - dh)  ]

Active-set fast path (when strictly active constraints satisfy LICQ):
    [ H      G_A^T  ] [ dz*    ]   [ -dq - (dG_A)^T lam_A* ]
    [ G_A   -reg*I  ] [ dlam_A ] = [ -(dG_A z* - dh_A)     ]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from sicnav_core.bilevel.orca_response_solver import (
    ConvexORCAResponseSolver,
    LowerLevelQPData,
)
from sicnav_core.types import (
    AgentState,
    EgoState,
    ResponseSolution,
    WorldState,
)


@dataclass(frozen=True)
class LowerLevelSensitivity:
    """Sensitivities of an agent's optimal response velocity v_i* (2,) to current states."""

    agent_id: int
    dv_dego_cart: np.ndarray  # (2, 4) w.r.t. [px_e, py_e, vx_e, vy_e]
    dv_dself: np.ndarray  # (2, 4) w.r.t. [px_i, py_i, vx_i, vy_i]
    dv_dothers: Dict[int, np.ndarray]  # other_agent_id -> (2, 4)
    condition_number: float
    used_regularized_fallback: bool


def ego_unicycle_to_cartesian_jacobian(ego_state_arr: np.ndarray) -> np.ndarray:
    """Jacobian d[px, py, vx, vy] / d[x, y, theta, v] (4, 4)."""
    theta = float(ego_state_arr[2])
    v = float(ego_state_arr[3])
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -v * s, c],
            [0.0, 0.0, v * c, s],
        ],
        dtype=np.float64,
    )


def _solve_kkt_linear_system(
    H: np.ndarray,
    G: np.ndarray,
    g_val: np.ndarray,
    lam: np.ndarray,
    rhs_stationarity: np.ndarray,
    rhs_primal_all: np.ndarray,
    active_dual_tol: float = 1e-6,
    dual_reg: float = 1e-9,
    max_cond: float = 1e10,
) -> Tuple[np.ndarray, float, bool]:
    """Solve KKT sensitivity system for dz* given multiple RHS columns.

    Args:
        H: (d, d) positive definite Hessian.
        G: (m, d) constraint matrix.
        g_val: (m,) constraint residuals G z* - h <= 0.
        lam: (m,) dual multipliers >= 0.
        rhs_stationarity: (d, p) matrix of [-dq - (dG)^T lam*].
        rhs_primal_all: (m, p) matrix of [-(dG z* - dh)].
    Returns:
        dz: (d, p) sensitivity matrix of z* w.r.t. the p parameters.
        cond: condition number of solved KKT matrix.
        used_fallback: whether Tikhonov regularized full-KKT fallback was needed.
    """
    d = H.shape[0]
    p = rhs_stationarity.shape[1]
    if p == 0:
        return np.zeros((d, 0), dtype=np.float64), 1.0, False

    active_idx = np.where(lam > active_dual_tol)[0]
    n_act = active_idx.size

    if n_act == 0:
        # Unconstrained at optimum: H dz = rhs_stationarity
        dz = np.linalg.solve(H, rhs_stationarity)
        return dz, float(np.linalg.cond(H)), False

    # Fast active-set KKT system (exact when LICQ holds)
    G_a = G[active_idx, :]  # (n_act, d)
    rhs_a = rhs_primal_all[active_idx, :]  # (n_act, p)

    K_act = np.zeros((d + n_act, d + n_act), dtype=np.float64)
    K_act[:d, :d] = H
    K_act[:d, d:] = G_a.T
    K_act[d:, :d] = G_a
    K_act[d:, d:] = -dual_reg * np.eye(n_act, dtype=np.float64)

    rhs_act = np.vstack([rhs_stationarity, rhs_a])
    cond_act = float(np.linalg.cond(K_act))

    if np.isfinite(cond_act) and cond_act < max_cond:
        sol = np.linalg.solve(K_act, rhs_act)
        return sol[:d, :], cond_act, False

    # Degenerate / rank-deficient active set fallback: damped least-squares on KKT system
    reg = 1e-4
    K_reg = np.zeros((d + n_act, d + n_act), dtype=np.float64)
    K_reg[:d, :d] = H + reg * np.eye(d, dtype=np.float64)
    K_reg[:d, d:] = G_a.T
    K_reg[d:, :d] = G_a
    K_reg[d:, d:] = -reg * np.eye(n_act, dtype=np.float64)
    sol, _, _, _ = np.linalg.lstsq(K_reg, rhs_act, rcond=1e-8)
    return sol[:d, :], float(np.linalg.cond(K_reg)), True


def compute_qp_sensitivity(
    sol: ResponseSolution,
    qp_data: LowerLevelQPData,
    active_dual_tol: float = 1e-6,
    dual_reg: float = 1e-9,
) -> LowerLevelSensitivity:
    """Compute exact sensitivities dv_i* / d(s_ego, s_i, s_j) via KKT implicit diff.

    Requires `qp_data` constructed with `compute_jacobians=True` and `sol` solved
    on that exact QP.
    """
    H = qp_data.H
    G = qp_data.G
    h = qp_data.h
    d = H.shape[0]
    m = G.shape[0]
    z = sol.primal
    lam = sol.dual
    g_val = G @ z - h
    v_opt = z[:2]

    # Collect parameter columns:
    #   [0:4]          -> ego cartesian state s_ego
    #   [4:8]          -> self state s_i
    #   [8 + 4*k : ..] -> other agents in order of pairwise_rows (other_id >= 0)
    other_ids: List[int] = [
        other_id for (_, other_id, _) in qp_data.pairwise_rows if other_id >= 0
    ]
    n_others = len(other_ids)
    total_cols = 4 + 4 + 4 * n_others

    rhs_stat = np.zeros((d, total_cols), dtype=np.float64)
    rhs_prim = np.zeros((m, total_cols), dtype=np.float64)

    # 1. Self preferred velocity contribution to -dq / ds_i (columns 4:6 -> pos_i)
    # q[0:2] = -2 * v_pref(p_i)  =>  -dq[0:2] / dp_i = +2 * dv_pref / dp_i
    rhs_stat[0:2, 4:6] += 2.0 * qp_data.dv_pref_dposA

    # 2. Pairwise ORCA rows (other agents & ego)
    other_col_cursor = 8
    for row_idx, other_id, hp in qp_data.pairwise_rows:
        lam_r = float(lam[row_idx])
        if hp.dn_dstateA is not None and hp.dc_dstateA is not None:
            # Self columns [4:8]:
            # -(dG^T lam)[0:2] = +lam_r * dn_dstateA
            # -(dG z* - dh)    = +(v_opt^T @ dn_dstateA) - dc_dstateA
            rhs_stat[0:2, 4:8] += lam_r * hp.dn_dstateA
            rhs_prim[row_idx, 4:8] += (v_opt @ hp.dn_dstateA) - hp.dc_dstateA

        if hp.dn_dstateB is not None and hp.dc_dstateB is not None:
            if other_id == -1:
                c0, c1 = 0, 4  # Ego columns
            else:
                c0, c1 = other_col_cursor, other_col_cursor + 4
                other_col_cursor += 4
            rhs_stat[0:2, c0:c1] += lam_r * hp.dn_dstateB
            rhs_prim[row_idx, c0:c1] += (v_opt @ hp.dn_dstateB) - hp.dc_dstateB

    # 3. Static obstacle ORCA rows (depend only on self state s_i, columns [4:8])
    for row_idx, hp_s in qp_data.static_rows:
        lam_r = float(lam[row_idx])
        if hp_s.dn_dstateA is not None and hp_s.dc_dstateA is not None:
            rhs_stat[0:2, 4:8] += lam_r * hp_s.dn_dstateA
            rhs_prim[row_idx, 4:8] += (v_opt @ hp_s.dn_dstateA) - hp_s.dc_dstateA

    # 4. Acceleration polygon rows (depend on self current velocity v_i, columns [6:8])
    if qp_data.accel_row_indices and qp_data.polygon_normals is not None:
        for poly_idx, row_idx in enumerate(qp_data.accel_row_indices):
            # h_m = dv_max_poly + n_m^T v_cur => -(dG z* - dh) = +dh = +n_m^T
            rhs_prim[row_idx, 6:8] += qp_data.polygon_normals[poly_idx]

    dz_all, cond, used_fallback = _solve_kkt_linear_system(
        H=H,
        G=G,
        g_val=g_val,
        lam=lam,
        rhs_stationarity=rhs_stat,
        rhs_primal_all=rhs_prim,
        active_dual_tol=active_dual_tol,
        dual_reg=dual_reg,
    )

    dv_all = dz_all[0:2, :]  # (2, total_cols)
    dv_dego = dv_all[:, 0:4].copy()
    dv_dself = dv_all[:, 4:8].copy()
    dv_dothers: Dict[int, np.ndarray] = {}
    for idx, oid in enumerate(other_ids):
        c0 = 8 + 4 * idx
        dv_dothers[oid] = dv_all[:, c0 : c0 + 4].copy()

    return LowerLevelSensitivity(
        agent_id=sol.agent_id,
        dv_dego_cart=dv_dego,
        dv_dself=dv_dself,
        dv_dothers=dv_dothers,
        condition_number=cond,
        used_regularized_fallback=used_fallback,
    )


def rollout_coupled_responses_with_sensitivity(
    world: WorldState,
    ego_trajectory: np.ndarray,
    response_solver: ConvexORCAResponseSolver,
    dt: float,
    compute_sensitivity: bool = True,
    interaction_mode: str = "bilevel_orca",
    sensitivity_clip: float = 10.0,
) -> Tuple[
    np.ndarray,
    Optional[np.ndarray],
    Tuple[Tuple[ResponseSolution, ...], ...],
]:
    """Roll out all agents over horizon N and propagate coupled sensitivities to Ego.

    Args:
        world: Initial WorldState at k=0.
        ego_trajectory: (N+1, 4) Ego states [x, y, theta, v].
        response_solver: Lower-level convex ORCA solver.
        dt: Time step (s).
        compute_sensitivity: Whether to compute d(agent_state_k) / d(ego_state_t).
        interaction_mode: 'bilevel_orca' (coupled convex ORCA) or 'cvmm' (constant velocity).
        sensitivity_clip: Elementwise clamp for numerical safety at extreme corners.

    Returns:
        agent_trajs: (M, N+1, 4) predicted [x, y, vx, vy] for all M agents.
        d_agents_dego: If `compute_sensitivity` is True, array of shape
            `(N+1, 4*M, N+1, 4)` where `[k, 4*i:4*i+4, t, :]` is
            `d(agent_i_state_k) / d(ego_state_t)`. Otherwise None.
        stage_solutions: Tuple of length N, each a tuple of M `ResponseSolution`s
            (empty tuples if `interaction_mode == 'cvmm'`).
    """
    N = ego_trajectory.shape[0] - 1
    M = world.num_agents
    agent_trajs = np.zeros((M, N + 1, 4), dtype=np.float64)

    current_agents: List[AgentState] = list(world.agents)
    for i, ag in enumerate(current_agents):
        agent_trajs[i, 0, :] = [ag.x, ag.y, ag.vx, ag.vy]

    if M == 0 or interaction_mode == "cvmm":
        for k in range(N):
            for i in range(M):
                px, py, vx, vy = agent_trajs[i, k]
                agent_trajs[i, k + 1, :] = [px + dt * vx, py + dt * vy, vx, vy]
        d_agents = np.zeros((N + 1, 4 * M, N + 1, 4), dtype=np.float64) if compute_sensitivity else None
        return agent_trajs, d_agents, tuple(() for _ in range(N))

    d_agents: Optional[np.ndarray] = (
        np.zeros((N + 1, 4 * M, N + 1, 4), dtype=np.float64) if compute_sensitivity else None
    )
    id_to_idx = {ag.agent_id: idx for idx, ag in enumerate(current_agents)}
    all_stage_sols: List[Tuple[ResponseSolution, ...]] = []

    for k in range(N):
        ego_k = EgoState.from_array(ego_trajectory[k], radius=world.ego.radius)
        J_ego_cart = ego_unicycle_to_cartesian_jacobian(ego_trajectory[k]) if compute_sensitivity else None

        next_agents: List[AgentState] = []
        stage_sols: List[ResponseSolution] = []

        A_H = np.zeros((4 * M, 4 * M), dtype=np.float64) if compute_sensitivity else None
        B_H = np.zeros((4 * M, 4), dtype=np.float64) if compute_sensitivity else None

        for i, ag_i in enumerate(current_agents):
            sol_i, qp_data_i = response_solver.solve_agent_with_qp_data(
                agent=ag_i,
                other_agents=current_agents,
                ego=ego_k,
                static_obstacles=world.static_obstacles,
                dt=dt,
                compute_jacobians=compute_sensitivity,
            )
            stage_sols.append(sol_i)

            v_next = sol_i.velocity
            p_next = ag_i.pos + dt * v_next
            next_agents.append(ag_i.with_pos_vel(p_next, v_next))
            agent_trajs[i, k + 1, 0:2] = p_next
            agent_trajs[i, k + 1, 2:4] = v_next

            if compute_sensitivity and A_H is not None and B_H is not None and J_ego_cart is not None:
                sens_i = compute_qp_sensitivity(sol_i, qp_data_i)
                r0 = 4 * i

                # Self transition: p_{k+1} = p_k + dt * v*, v_{k+1} = v*
                dv_self = np.clip(sens_i.dv_dself, -sensitivity_clip, sensitivity_clip)
                A_H[r0 : r0 + 2, r0 : r0 + 2] += np.eye(2)
                A_H[r0 : r0 + 2, r0 : r0 + 4] += dt * dv_self
                A_H[r0 + 2 : r0 + 4, r0 : r0 + 4] += dv_self

                # Other-agent coupling
                for oid, dv_oj in sens_i.dv_dothers.items():
                    j = id_to_idx[oid]
                    c0 = 4 * j
                    dv_oj_c = np.clip(dv_oj, -sensitivity_clip, sensitivity_clip)
                    A_H[r0 : r0 + 2, c0 : c0 + 4] += dt * dv_oj_c
                    A_H[r0 + 2 : r0 + 4, c0 : c0 + 4] += dv_oj_c

                # Ego coupling (chain rule through unicycle -> Cartesian)
                dv_ego = np.clip(sens_i.dv_dego_cart, -sensitivity_clip, sensitivity_clip) @ J_ego_cart
                B_H[r0 : r0 + 2, :] = dt * dv_ego
                B_H[r0 + 2 : r0 + 4, :] = dv_ego

        if compute_sensitivity and d_agents is not None and A_H is not None and B_H is not None:
            # Propagate sensitivities from t = 0..k-1
            for t in range(k):
                d_agents[k + 1, :, t, :] = A_H @ d_agents[k, :, t, :]
            # Direct influence of ego_k on agents_{k+1}
            d_agents[k + 1, :, k, :] = B_H

        current_agents = next_agents
        all_stage_sols.append(tuple(stage_sols))

    return agent_trajs, d_agents, tuple(all_stage_sols)
