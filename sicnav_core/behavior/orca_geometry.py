"""Exact ORCA half-plane geometry and analytical Jacobians.

Strictly aligned with upstream `sicnav/utils/mpc_utils/orca_casadi.py` and
`sicnav_diffusion/utils/mpc_utils/orca_casadi_new.py`, while adding:
- Pure-NumPy analytical Jacobians of (normal, scalar) w.r.t. agent A and agent B
  positions and velocities for fast KKT implicit differentiation.
- Clean branch tagging (cutoff_circle, left_leg, right_leg, current_collision, invalidated)
  for diagnostics and active-set / degeneracy monitoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

# 90-degree CCW rotation matrix: J @ [dx, dy] = [-dy, dx]
_J_ROT = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)


@dataclass(frozen=True)
class ORCAHalfPlane:
    """Linear velocity constraint:  n^T v >= c   <=>   -n^T v + c <= 0."""

    normal: np.ndarray  # (2,) unit vector pointing into feasible half-space
    scalar: float  # c = n^T line_pt (or invalidated dummy scalar)
    line_pt: np.ndarray  # (2,) point on boundary line
    branch: str  # 'cutoff_circle' | 'left_leg' | 'right_leg' | 'current_collision' | 'static_*'
    invalidated: bool = False
    # Analytical Jacobians w.r.t. state_A = [px_A, py_A, vx_A, vy_A] and state_B = [px_B, py_B, vx_B, vy_B]
    dn_dstateA: np.ndarray | None = None  # (2, 4)
    dc_dstateA: np.ndarray | None = None  # (4,)
    dn_dstateB: np.ndarray | None = None  # (2, 4)
    dc_dstateB: np.ndarray | None = None  # (4,)


def _det2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def compute_preferred_velocity_with_jacobian(
    pos: np.ndarray,
    goal: np.ndarray,
    v_max: float,
    dt: float = 0.25,
    divide_by_dt: bool = True,
    eps_mag: float = 1e-6,
    v_margin: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute preferred velocity v_pref(pos) and exact Jacobian dv_pref / dpos (2, 2).

    Matches `orca_casadi_new.py` when `divide_by_dt=True` and `orca_casadi.py` when
    `divide_by_dt=False`.
    """
    pos = np.asarray(pos, dtype=np.float64).reshape(2)
    goal = np.asarray(goal, dtype=np.float64).reshape(2)
    scale = (1.0 / dt) if divide_by_dt else 1.0
    raw = (goal - pos) * scale
    raw_sq = float(np.dot(raw, raw))
    mag = float(np.sqrt(raw_sq + eps_mag))

    v_cap = max(0.0, v_max - v_margin)
    if mag >= v_max and mag > 1e-4:
        v_pref = (v_cap / mag) * raw
        # d(raw)/dpos = -scale * I_2
        # d(raw / mag)/draw = (I - (raw raw^T)/(raw_sq + eps_mag)) / mag
        d_norm_draw = (np.eye(2) - np.outer(raw, raw) / (raw_sq + eps_mag)) / mag
        dv_dpos = -scale * v_cap * d_norm_draw
    else:
        v_pref = raw
        dv_dpos = -scale * np.eye(2)
    return v_pref, dv_dpos


def compute_pairwise_orca_with_jacobian(
    pos_A: np.ndarray,
    vel_A: np.ndarray,
    rad_A: float,
    pos_B: np.ndarray,
    vel_B: np.ndarray,
    rad_B: float,
    time_horizon: float = 2.5,
    dt: float = 0.25,
    responsibility: float = 0.5,
    v_bound_invalidate: float = 20.0,
    quadratic_curcoll: bool = True,
    compute_jacobians: bool = True,
) -> ORCAHalfPlane:
    """Compute pairwise ORCA_{A|B} half-plane and exact analytical Jacobians.

    Constraint for agent A:
        -normal^T v_A + scalar - xi <= 0

    Args:
        pos_A, vel_A, rad_A: Agent A position (2,), velocity (2,), effective radius.
        pos_B, vel_B, rad_B: Agent B (other human or Ego) position (2,), velocity (2,), effective radius.
        time_horizon: ORCA collision time horizon tau (s).
        dt: Time step (s) used in current-collision branch.
        responsibility: Reciprocal avoidance share for agent A (0.5 for standard ORCA).
        v_bound_invalidate: Upper speed bound beyond which the ORCA line is invalidated.
        quadratic_curcoll: If True, matches upstream SICNav `inv_ts * protrusion**2`;
            if False, uses standard RVO2 linear `inv_ts * protrusion`.
        compute_jacobians: Whether to compute exact analytical Jacobians w.r.t. A and B states.
    """
    pA = np.asarray(pos_A, dtype=np.float64).reshape(2)
    vA = np.asarray(vel_A, dtype=np.float64).reshape(2)
    pB = np.asarray(pos_B, dtype=np.float64).reshape(2)
    vB = np.asarray(vel_B, dtype=np.float64).reshape(2)

    rel_pos = pB - pA  # p
    rel_vel = vA - vB  # v
    dist_sq = float(np.dot(rel_pos, rel_pos))
    comb_rad = float(rad_A + rad_B)
    comb_rad_sq = comb_rad * comb_rad

    eps = 1e-12

    if dist_sq > comb_rad_sq + eps:
        inv_tau = 1.0 / time_horizon
        w = rel_vel - inv_tau * rel_pos
        w_len_sq = float(np.dot(w, w))
        dotprod_1 = float(np.dot(w, rel_pos))

        if dotprod_1 < 0.0 and (dotprod_1 * dotprod_1) > comb_rad_sq * w_len_sq:
            # --- Branch 1: Project onto cut-off circle ---
            branch = "cutoff_circle"
            w_len = float(np.sqrt(max(w_len_sq, eps)))
            unit_w = w / w_len
            line_dir = np.array([unit_w[1], -unit_w[0]], dtype=np.float64)
            line_norm = unit_w.copy()  # J @ line_dir == unit_w
            u = (comb_rad * inv_tau - w_len) * unit_w

            if compute_jacobians:
                P_orth = (np.eye(2) - np.outer(unit_w, unit_w)) / w_len
                dn_dw = P_orth
                du_dw = (comb_rad * inv_tau) * P_orth - np.eye(2)

                dn_dp = -inv_tau * dn_dw
                dn_dv = dn_dw
                du_dp = -inv_tau * du_dw
                du_dv = du_dw
        else:
            # --- Branch 2: Project onto VO legs ---
            leg = float(np.sqrt(max(dist_sq - comb_rad_sq, eps)))
            if _det2(rel_pos, w) > 0.0:
                branch = "left_leg"
                s_leg = 1.0
            else:
                branch = "right_leg"
                s_leg = -1.0

            # M = s_leg * leg * I + comb_rad * J
            M_mat = s_leg * leg * np.eye(2) + comb_rad * _J_ROT
            line_dir = (M_mat @ rel_pos) / dist_sq
            line_norm = _J_ROT @ line_dir
            v_dot_d = float(np.dot(rel_vel, line_dir))
            u = v_dot_d * line_dir - rel_vel

            if compute_jacobians:
                dd_dp = (
                    M_mat / dist_sq
                    + (s_leg / (dist_sq * leg)) * np.outer(rel_pos, rel_pos)
                    - (2.0 / dist_sq) * np.outer(line_dir, rel_pos)
                )
                dn_dp = _J_ROT @ dd_dp
                dn_dv = np.zeros((2, 2), dtype=np.float64)
                du_dp = (v_dot_d * np.eye(2) + np.outer(line_dir, rel_vel)) @ dd_dp
                du_dv = np.outer(line_dir, line_dir) - np.eye(2)
    else:
        # --- Branch 3: Currently colliding ---
        branch = "current_collision"
        inv_ts = 1.0 / dt
        dist = float(np.sqrt(max(dist_sq, eps)))
        unit_p = rel_pos / dist
        protrusion = comb_rad - dist

        line_norm = -unit_p
        line_dir = np.array([line_norm[1], -line_norm[0]], dtype=np.float64)
        k_c = inv_ts * (protrusion * protrusion) if quadratic_curcoll else inv_ts * protrusion
        cutoff_pt = k_c * line_norm
        v_dot_d = float(np.dot(rel_vel, line_dir))
        # Note: line_norm is orthogonal to line_dir, so (rel_vel - cutoff_pt) . line_dir == rel_vel . line_dir
        u = cutoff_pt + v_dot_d * line_dir - rel_vel

        if compute_jacobians:
            dn_dp = -(np.eye(2) - np.outer(unit_p, unit_p)) / dist
            dn_dv = np.zeros((2, 2), dtype=np.float64)
            dd_dp = -(_J_ROT @ dn_dp)  # line_dir = -J @ line_norm
            dkc_dp = (
                (-2.0 * inv_ts * protrusion) * unit_p
                if quadratic_curcoll
                else (-inv_ts) * unit_p
            )
            du_dp = (
                np.outer(line_norm, dkc_dp)
                + k_c * dn_dp
                + (v_dot_d * np.eye(2) + np.outer(line_dir, rel_vel)) @ dd_dp
            )
            du_dv = np.outer(line_dir, line_dir) - np.eye(2)

    line_pt = vA + responsibility * u

    # Upstream invalidation check: if half-plane doesn't intersect disk of radius v_bound_invalidate
    dotprod_check = float(np.dot(line_dir, line_pt))
    discriminant = dotprod_check * dotprod_check + v_bound_invalidate * v_bound_invalidate - float(
        np.dot(line_pt, line_pt)
    )
    if discriminant < 0.0:
        invalidated = True
        scalar = float(-1.15 * v_bound_invalidate)
    else:
        invalidated = False
        scalar = float(np.dot(line_norm, line_pt))

    if not compute_jacobians:
        return ORCAHalfPlane(
            normal=line_norm,
            scalar=scalar,
            line_pt=line_pt,
            branch=branch,
            invalidated=invalidated,
        )

    # Assemble Jacobians w.r.t. state_A = [px_A, py_A, vx_A, vy_A] and state_B = [px_B, py_B, vx_B, vy_B]
    # Recall: rel_pos = pB - pA, rel_vel = vA - vB, line_pt = vA + responsibility * u
    dn_dstateA = np.hstack([-dn_dp, dn_dv])  # (2, 4)
    dn_dstateB = np.hstack([dn_dp, -dn_dv])  # (2, 4)

    if invalidated:
        dc_dstateA = np.zeros(4, dtype=np.float64)
        dc_dstateB = np.zeros(4, dtype=np.float64)
    else:
        # c = line_norm^T line_pt
        # d(line_pt)/dpA = -responsibility * du_dp
        # d(line_pt)/dvA = I + responsibility * du_dv
        # d(line_pt)/dpB = +responsibility * du_dp
        # d(line_pt)/dvB = -responsibility * du_dv
        dpt_dpA = -responsibility * du_dp
        dpt_dvA = np.eye(2) + responsibility * du_dv
        dpt_dpB = responsibility * du_dp
        dpt_dvB = -responsibility * du_dv

        dc_dpA = line_pt @ (-dn_dp) + line_norm @ dpt_dpA
        dc_dvA = line_pt @ dn_dv + line_norm @ dpt_dvA
        dc_dpB = line_pt @ dn_dp + line_norm @ dpt_dpB
        dc_dvB = line_pt @ (-dn_dv) + line_norm @ dpt_dvB

        dc_dstateA = np.concatenate([dc_dpA, dc_dvA])
        dc_dstateB = np.concatenate([dc_dpB, dc_dvB])

    return ORCAHalfPlane(
        normal=line_norm,
        scalar=scalar,
        line_pt=line_pt,
        branch=branch,
        invalidated=invalidated,
        dn_dstateA=dn_dstateA,
        dc_dstateA=dc_dstateA,
        dn_dstateB=dn_dstateB,
        dc_dstateB=dc_dstateB,
    )


def compute_static_orca_halfplane(
    pos: np.ndarray,
    vel: np.ndarray,
    rad: float,
    p1_raw: np.ndarray,
    p2_raw: np.ndarray,
    time_horizon_obst: float = 1.5,
    compute_jacobians: bool = True,
) -> ORCAHalfPlane:
    """Compute ORCA half-plane for a static line-segment obstacle [p1, p2].

    Matches `init_get_ORCA_humstatic_fns` in upstream `orca_casadi.py`.
    Jacobians w.r.t. agent state [px, py, vx, vy] are computed accurately via central
    finite differences on the low-dimensional 2D segment geometry (only called per
    static wall, typically 0-4 segments).
    """
    pos = np.asarray(pos, dtype=np.float64).reshape(2)
    vel = np.asarray(vel, dtype=np.float64).reshape(2)
    p1_raw = np.asarray(p1_raw, dtype=np.float64).reshape(2)
    p2_raw = np.asarray(p2_raw, dtype=np.float64).reshape(2)

    normal, scalar, line_pt, branch = _eval_static_orca_core(
        pos, vel, rad, p1_raw, p2_raw, time_horizon_obst
    )

    if not compute_jacobians:
        return ORCAHalfPlane(
            normal=normal,
            scalar=scalar,
            line_pt=line_pt,
            branch=branch,
            invalidated=False,
        )

    # Central finite differences for static segment Jacobian (4 evaluations, ~15 us total)
    eps = 1e-6
    dn_dstateA = np.zeros((2, 4), dtype=np.float64)
    dc_dstateA = np.zeros(4, dtype=np.float64)
    base_state = np.concatenate([pos, vel])
    for i in range(4):
        s_plus = base_state.copy()
        s_minus = base_state.copy()
        s_plus[i] += eps
        s_minus[i] -= eps
        n_p, c_p, _, _ = _eval_static_orca_core(
            s_plus[:2], s_plus[2:], rad, p1_raw, p2_raw, time_horizon_obst
        )
        n_m, c_m, _, _ = _eval_static_orca_core(
            s_minus[:2], s_minus[2:], rad, p1_raw, p2_raw, time_horizon_obst
        )
        dn_dstateA[:, i] = (n_p - n_m) / (2.0 * eps)
        dc_dstateA[i] = (c_p - c_m) / (2.0 * eps)

    return ORCAHalfPlane(
        normal=normal,
        scalar=scalar,
        line_pt=line_pt,
        branch=branch,
        invalidated=False,
        dn_dstateA=dn_dstateA,
        dc_dstateA=dc_dstateA,
        dn_dstateB=None,
        dc_dstateB=None,
    )


def _eval_static_orca_core(
    pos: np.ndarray,
    vel: np.ndarray,
    rad: float,
    p1_raw: np.ndarray,
    p2_raw: np.ndarray,
    time_horizon_obst: float,
) -> Tuple[np.ndarray, float, np.ndarray, str]:
    """Core static line-segment ORCA evaluation matching upstream `orca_casadi.py`."""
    inv_tau = 1.0 / time_horizon_obst
    eps = 1e-12

    rel_1_raw = p1_raw - pos
    if _det2(p1_raw - p2_raw, rel_1_raw) < 0.0:
        p1, p2 = p1_raw, p2_raw
    else:
        p1, p2 = p2_raw, p1_raw

    rel_1 = p1 - pos
    rel_2 = p2 - pos
    dist_sq_1 = float(np.dot(rel_1, rel_1))
    dist_sq_2 = float(np.dot(rel_2, rel_2))
    rad_sq = rad * rad

    obst_vec = p2 - p1
    obst_sq = float(np.dot(obst_vec, obst_vec))
    s = float(np.dot(-rel_1, obst_vec) / max(obst_sq, eps))
    sq_line = -rel_1 - s * obst_vec
    dist_sq_line = float(np.dot(sq_line, sq_line))

    cond_left_coll = (s < 0.0) and (dist_sq_1 <= rad_sq)
    cond_right_coll = (s > 1.0) and (dist_sq_2 <= rad_sq)
    cond_seg_coll = (0.0 <= s < 1.0) and (dist_sq_line <= rad_sq)

    if cond_left_coll or cond_right_coll or cond_seg_coll:
        line_pt = np.zeros(2, dtype=np.float64)
        if cond_left_coll:
            d_len = float(np.sqrt(max(dist_sq_1, eps)))
            line_dir = np.array([-rel_1[1], rel_1[0]], dtype=np.float64) / d_len
            branch = "static_coll_left"
        elif cond_right_coll:
            d_len = float(np.sqrt(max(dist_sq_2, eps)))
            line_dir = np.array([-rel_2[1], rel_2[0]], dtype=np.float64) / d_len
            branch = "static_coll_right"
        else:
            o_len = float(np.sqrt(max(obst_sq, eps)))
            line_dir = -obst_vec / o_len
            branch = "static_coll_seg"
        line_norm = _J_ROT @ line_dir
        scalar = float(np.dot(line_norm, line_pt))
        return line_norm, scalar, line_pt, branch

    # Non-colliding static obstacle VO construction
    cond_left_vtx = (s < 0.0) and (dist_sq_line <= rad_sq)
    cond_right_vtx = (s > 1.0) and (dist_sq_line <= rad_sq)

    if cond_left_vtx:
        leg1 = float(np.sqrt(max(dist_sq_1 - rad_sq, eps)))
        left_leg = np.array(
            [rel_1[0] * leg1 - rel_1[1] * rad, rel_1[0] * rad + rel_1[1] * leg1],
            dtype=np.float64,
        ) / max(dist_sq_1, eps)
        right_leg = np.array(
            [rel_1[0] * leg1 + rel_1[1] * rad, -rel_1[0] * rad + rel_1[1] * leg1],
            dtype=np.float64,
        ) / max(dist_sq_1, eps)
        left_cutoff = inv_tau * rel_1
        right_cutoff = inv_tau * rel_1
        t = 0.5
    elif cond_right_vtx:
        leg2 = float(np.sqrt(max(dist_sq_2 - rad_sq, eps)))
        left_leg = np.array(
            [rel_2[0] * leg2 - rel_2[1] * rad, rel_2[0] * rad + rel_2[1] * leg2],
            dtype=np.float64,
        ) / max(dist_sq_2, eps)
        right_leg = np.array(
            [rel_2[0] * leg2 + rel_2[1] * rad, -rel_2[0] * rad + rel_2[1] * leg2],
            dtype=np.float64,
        ) / max(dist_sq_2, eps)
        left_cutoff = inv_tau * rel_2
        right_cutoff = inv_tau * rel_2
        t = 0.5
    else:
        leg1 = float(np.sqrt(max(dist_sq_1 - rad_sq, eps)))
        left_leg = np.array(
            [rel_1[0] * leg1 - rel_1[1] * rad, rel_1[0] * rad + rel_1[1] * leg1],
            dtype=np.float64,
        ) / max(dist_sq_1, eps)
        leg2 = float(np.sqrt(max(dist_sq_2 - rad_sq, eps)))
        right_leg = np.array(
            [rel_2[0] * leg2 + rel_2[1] * rad, -rel_2[0] * rad + rel_2[1] * leg2],
            dtype=np.float64,
        ) / max(dist_sq_2, eps)
        left_cutoff = inv_tau * rel_1
        right_cutoff = inv_tau * rel_2
        cutoff_vec = right_cutoff - left_cutoff
        cutoff_sq = float(np.dot(cutoff_vec, cutoff_vec))
        t = float(np.dot(vel - left_cutoff, cutoff_vec) / max(cutoff_sq, eps))

    t_left = float(np.dot(vel - left_cutoff, left_leg))
    t_right = float(np.dot(vel - right_cutoff, right_leg))

    if ((t < 0.0 and t_left < 0.0) or ((cond_left_vtx or cond_right_vtx) and t_left < 0.0 and t_right < 0.0)):
        w = vel - left_cutoff
        w_len = float(np.sqrt(max(float(np.dot(w, w)), eps)))
        unit_w = w / w_len
        line_dir = np.array([unit_w[1], -unit_w[0]], dtype=np.float64)
        line_pt = left_cutoff + (rad * inv_tau) * unit_w
        branch = "static_left_cutoff"
    elif t > 1.0 and t_right < 0.0:
        w = vel - right_cutoff
        w_len = float(np.sqrt(max(float(np.dot(w, w)), eps)))
        unit_w = w / w_len
        line_dir = np.array([unit_w[1], -unit_w[0]], dtype=np.float64)
        line_pt = right_cutoff + (rad * inv_tau) * unit_w
        branch = "static_right_cutoff"
    else:
        cutoff_vec = right_cutoff - left_cutoff
        if cond_left_vtx or cond_right_vtx or t < 0.0 or t > 1.0:
            dist_sq_cutoff = float("inf")
        else:
            d_cut = vel - (left_cutoff + t * cutoff_vec)
            dist_sq_cutoff = float(np.dot(d_cut, d_cut))

        dist_sq_left = float("inf") if t_left < 0.0 else float(
            np.dot(vel - (left_cutoff + t_left * left_leg), vel - (left_cutoff + t_left * left_leg))
        )
        dist_sq_right = float("inf") if t_right < 0.0 else float(
            np.dot(vel - (right_cutoff + t_right * right_leg), vel - (right_cutoff + t_right * right_leg))
        )

        if dist_sq_cutoff <= dist_sq_left and dist_sq_cutoff <= dist_sq_right:
            o_len = float(np.sqrt(max(obst_sq, eps)))
            line_dir = -obst_vec / o_len
            line_pt = left_cutoff + (rad * inv_tau) * np.array([-line_dir[1], line_dir[0]], dtype=np.float64)
            branch = "static_cutoff_seg"
        elif dist_sq_left <= dist_sq_right:
            line_dir = left_leg
            line_pt = left_cutoff + (rad * inv_tau) * np.array([-line_dir[1], line_dir[0]], dtype=np.float64)
            branch = "static_left_leg"
        else:
            line_dir = -right_leg
            line_pt = right_cutoff + (rad * inv_tau) * np.array([-line_dir[1], line_dir[0]], dtype=np.float64)
            branch = "static_right_leg"

    line_norm = _J_ROT @ line_dir
    scalar = float(np.dot(line_norm, line_pt))
    return line_norm, scalar, line_pt, branch
