"""Continuous-time swept-volume geometry, TTC, DCBF, and verified braking fallback (Phase 4).

Resolves Roadmap Section 4.4, 4.5, and Phase 4:
- Exact inter-sample continuous-time swept-volume distance (eliminates discrete tunneling).
- Exact continuous-time TTC and dynamic braking distance.
- Discrete Control Barrier Function (DCBF) invariance checks.
- Verified braking fallback supporting BOTH `kinematic` (unicycle) AND `dynamic`
  (longitudinal/lateral/yaw-rate vehicle model), removing upstream's `NotImplementedError`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from sicnav_core.audit.kkt_safety_audit import point_to_segment_distance


def swept_circle_pair_min_distance(
    pA0: np.ndarray,
    pA1: np.ndarray,
    pB0: np.ndarray,
    pB1: np.ndarray,
) -> Tuple[float, float]:
    """Exact minimum Euclidean distance between two linearly moving points over t in [0, 1].

    Returns:
        (min_dist, t_star): minimum center-to-center distance and minimizing fraction t* in [0, 1].
    """
    p0 = np.asarray(pA0, dtype=np.float64) - np.asarray(pB0, dtype=np.float64)
    dp = (np.asarray(pA1, dtype=np.float64) - np.asarray(pA0, dtype=np.float64)) - (
        np.asarray(pB1, dtype=np.float64) - np.asarray(pB0, dtype=np.float64)
    )
    a = float(np.dot(dp, dp))
    if a <= 1e-14:
        return float(np.linalg.norm(p0)), 0.0
    t_star = float(np.clip(-np.dot(p0, dp) / a, 0.0, 1.0))
    diff = p0 + t_star * dp
    return float(np.linalg.norm(diff)), t_star


def _segments_intersect(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> bool:
    """Exact 2D segment-segment intersection test (including touching endpoints)."""
    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    def on_seg(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return (
            min(p[0], r[0]) - 1e-12 <= q[0] <= max(p[0], r[0]) + 1e-12
            and min(p[1], r[1]) - 1e-12 <= q[1] <= max(p[1], r[1]) + 1e-12
        )

    o1 = orient(a1, a2, b1)
    o2 = orient(a1, a2, b2)
    o3 = orient(b1, b2, a1)
    o4 = orient(b1, b2, a2)

    if (o1 * o2 < 0.0) and (o3 * o4 < 0.0):
        return True
    if abs(o1) <= 1e-12 and on_seg(a1, b1, a2):
        return True
    if abs(o2) <= 1e-12 and on_seg(a1, b2, a2):
        return True
    if abs(o3) <= 1e-12 and on_seg(b1, a1, b2):
        return True
    if abs(o4) <= 1e-12 and on_seg(b1, a2, b2):
        return True
    return False


def swept_circle_segment_min_distance(
    p0: np.ndarray,
    p1: np.ndarray,
    obs_p1: np.ndarray,
    obs_p2: np.ndarray,
) -> float:
    """Exact minimum Euclidean distance between swept path segment [p0, p1] and static wall [obs_p1, obs_p2]."""
    p0 = np.asarray(p0, dtype=np.float64).reshape(2)
    p1 = np.asarray(p1, dtype=np.float64).reshape(2)
    q1 = np.asarray(obs_p1, dtype=np.float64).reshape(2)
    q2 = np.asarray(obs_p2, dtype=np.float64).reshape(2)

    if _segments_intersect(p0, p1, q1, q2):
        return 0.0

    return float(
        min(
            point_to_segment_distance(p0, q1, q2),
            point_to_segment_distance(p1, q1, q2),
            point_to_segment_distance(q1, p0, p1),
            point_to_segment_distance(q2, p0, p1),
        )
    )


def compute_ttc(
    p_ego: np.ndarray,
    v_ego: np.ndarray,
    p_agent: np.ndarray,
    v_agent: np.ndarray,
    comb_radius: float,
) -> float:
    """Exact analytical continuous-time Time-To-Collision (seconds).

    Returns:
        0.0 if already overlapping; +inf if diverging or non-colliding.
    """
    dp = np.asarray(p_ego, dtype=np.float64) - np.asarray(p_agent, dtype=np.float64)
    dv = np.asarray(v_ego, dtype=np.float64) - np.asarray(v_agent, dtype=np.float64)
    c = float(np.dot(dp, dp)) - float(comb_radius) ** 2
    if c <= 0.0:
        return 0.0
    a = float(np.dot(dv, dv))
    b = float(np.dot(dp, dv))
    if a <= 1e-12 or b >= 0.0:
        return float("inf")
    disc = b * b - a * c
    if disc < 0.0:
        return float("inf")
    t = (-b - float(np.sqrt(disc))) / a
    return float(t) if t >= 0.0 else float("inf")


def compute_stopping_distance(
    speed: float,
    max_dcc: float,
    reaction_dt: float = 0.25,
) -> float:
    """Conservative stopping distance d_stop = |v|*dt_react + v^2 / (2 * |a_dcc|)."""
    v = abs(float(speed))
    a_dec = max(abs(float(max_dcc)), 1e-3)
    return float(v * max(0.0, float(reaction_dt)) + (v * v) / (2.0 * a_dec))


def dcbf_margin(
    dist_k: float,
    dist_kp1: float,
    safe_radius: float,
    gamma: float = 0.4,
) -> float:
    """Discrete Control Barrier Function (DCBF) margin:

        h(k)   = dist_k^2   - safe_radius^2
        h(k+1) = dist_kp1^2 - safe_radius^2
        margin = h(k+1) - (1 - gamma) * h(k)  >= 0  (safe invariant condition)
    """
    h_k = float(dist_k) ** 2 - float(safe_radius) ** 2
    h_kp1 = float(dist_kp1) ** 2 - float(safe_radius) ** 2
    return float(h_kp1 - (1.0 - float(gamma)) * h_k)


@dataclass(frozen=True)
class DynamicVehicleFallbackState:
    """Dynamic single-track / vehicle state for braking fallback (Phase 4 & Phase 6 ready)."""

    x: float
    y: float
    yaw: float
    vx: float
    vy: float = 0.0
    yaw_rate: float = 0.0
    steer: float = 0.0


class VerifiedBrakingFallback:
    """Dynamics-aware safe braking fallback supporting BOTH `kinematic` and `dynamic` models.

    Directly resolves Roadmap Section 4.5 where upstream threw `NotImplementedError`
    for `dyn_type == 'dynamic'`.
    """

    def __init__(
        self,
        dyn_type: str = "kinematic",
        max_dcc: float = -1.5,
        max_acc: float = 0.5,
        max_yaw_rate_dcc: float = 3.0,
        lateral_damping: float = 2.5,
    ) -> None:
        if dyn_type not in ("kinematic", "dynamic"):
            raise ValueError(f"Unsupported dyn_type: {dyn_type}. Expected 'kinematic' or 'dynamic'.")
        self.dyn_type = dyn_type
        self.max_dcc = float(max_dcc)
        self.max_acc = float(max_acc)
        self.max_yaw_rate_dcc = float(max_yaw_rate_dcc)
        self.lateral_damping = float(lateral_damping)

    def compute_kinematic_brake(
        self,
        v_cur: float,
        omega_cur: float,
        dt: float,
    ) -> Tuple[float, float]:
        """Return safe braking (v_next, omega_next) for kinematic unicycle."""
        if v_cur > 0.0:
            v_next = max(0.0, v_cur + self.max_dcc * dt)
        else:
            v_next = min(0.0, v_cur + self.max_acc * dt)
        # Smoothly damp yaw rate toward 0 without violating yaw acceleration limits
        max_dom = self.max_yaw_rate_dcc * dt
        omega_next = float(omega_cur - np.clip(omega_cur, -max_dom, max_dom))
        return float(v_next), float(omega_next)

    def rollout_dynamic_brake(
        self,
        state: DynamicVehicleFallbackState,
        dt: float,
        horizon: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Roll out verified emergency braking trajectory for a dynamic vehicle model.

        Uses stability-preserving straight-line / yaw-damped deceleration so lateral
        slip vy and yaw_rate decay monotonically while longitudinal speed vx brakes
        at max_dcc down to 0.

        Returns:
            traj: (horizon + 1, 6) array of [x, y, yaw, vx, vy, yaw_rate]
            cmds: (horizon, 2) array of [a_lon, steer_cmd]
        """
        traj = np.zeros((horizon + 1, 6), dtype=np.float64)
        cmds = np.zeros((horizon, 2), dtype=np.float64)
        x, y, yaw = state.x, state.y, state.yaw
        vx, vy, r = state.vx, state.vy, state.yaw_rate
        traj[0] = [x, y, yaw, vx, vy, r]

        for k in range(horizon):
            if vx > 1e-4:
                a_lon = max(self.max_dcc, -vx / dt)
            elif vx < -1e-4:
                a_lon = min(self.max_acc, -vx / dt)
            else:
                a_lon = 0.0
            steer_cmd = 0.0
            cmds[k] = [a_lon, steer_cmd]

            # Semi-implicit Euler integration with passive tire lateral/yaw damping
            vx_next = vx + a_lon * dt
            if vx * vx_next < 0.0:
                vx_next = 0.0
            damp = float(np.exp(-self.lateral_damping * dt))
            vy_next = vy * damp
            r_next = r * damp
            yaw_mid = yaw + 0.5 * r * dt
            c, s = np.cos(yaw_mid), np.sin(yaw_mid)
            x += (vx * c - vy * s) * dt
            y += (vx * s + vy * c) * dt
            yaw += r * dt
            vx, vy, r = vx_next, vy_next, r_next
            traj[k + 1] = [x, y, yaw, vx, vy, r]

        return traj, cmds
