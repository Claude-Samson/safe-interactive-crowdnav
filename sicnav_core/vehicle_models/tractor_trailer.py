"""Phase 6: 49-Ton Articulated Tractor-Semitrailer Dynamic Model & Multi-Body Swept Envelope.

Addresses Roadmap Section 5.2, 5.3 & Phase 6:
- Full 49t articulated combination (~7.5 m tractor + ~13.0 m semitrailer = 20.5 m total):
  * Dual-regime dynamic single-track + articulated trailer model (smooth kinematic-to-dynamic
    blending around 3 m/s so both low-speed urban turns and 60-80 km/h highway maneuvers are
    singularity-free and physically realistic).
  * Explicit smooth Pacejka-like lateral tire saturation, tractor yaw dynamics, hitch
    articulation angle phi = psi1 - psi2, trailer off-tracking (内轮差), lateral acceleration
    rollover guard, and jackknife guard.
- Exact multi-body geometric envelope (8 covering circles + 2 exact OBBs covering tractor
  and trailer) with continuous-time swept-volume clearance against road boundaries, VRUs,
  and surrounding vehicles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from sicnav_core.safety.geometry_and_cbf import (
    swept_circle_pair_min_distance,
    swept_circle_segment_min_distance,
)
from sicnav_core.types import StaticObstacle


@dataclass(frozen=True)
class TractorTrailerParams:
    """Physical & geometric parameters for a 49-ton articulated tractor-semitrailer."""

    # Geometry (m) -> ~7.5 m tractor + ~13.0 m semitrailer
    tractor_length: float = 7.5
    tractor_width: float = 2.55
    tractor_wheelbase: float = 4.5        # L1: front axle to tractor rear drive axle
    tractor_front_overhang: float = 1.5   # ahead of front axle
    tractor_rear_overhang: float = 1.5    # behind tractor rear drive axle
    hitch_offset: float = 0.2             # l_h: fifth-wheel ahead (+)/behind (-) rear axle (m)

    trailer_length: float = 13.0
    trailer_width: float = 2.55
    trailer_wheelbase: float = 9.0        # L2: kingpin to trailer axle center
    trailer_front_overhang: float = 1.0   # ahead of kingpin
    trailer_rear_overhang: float = 3.0    # behind trailer axle

    # Mass & tire dynamics (total 49,000 kg = 49 t)
    m_tractor: float = 9000.0             # kg
    m_trailer: float = 40000.0            # kg
    iz_tractor: float = 35000.0           # kg m^2
    iz_trailer: float = 450000.0          # kg m^2
    lf1: float = 2.0                      # CG to front axle (m)
    lr1: float = 2.5                      # CG to rear axle (m)
    cf1: float = 2.2e5                    # front axle cornering stiffness (N/rad)
    cr1: float = 4.0e5                    # rear drive axle cornering stiffness (N/rad)
    mu_tire: float = 0.70                 # tire-road friction coefficient
    gravity: float = 9.81

    # Operational & stability limits (60-80 km/h urban/highway heavy truck)
    v_max: float = 22.5                   # ~81 km/h
    v_min: float = 0.0
    max_acc: float = 1.2                  # m/s^2 (loaded 49t)
    max_dcc: float = -4.0                 # m/s^2 (emergency air-brake limit)
    max_steer: float = 0.52               # ~30 deg front wheel angle
    max_steer_rate: float = 0.35          # rad/s
    max_hitch_angle: float = 0.785        # 45 deg jackknife protection
    max_lat_accel: float = 2.5            # m/s^2 rollover safety limit for loaded 49t truck
    v_dyn_blend: float = 3.5              # smooth kinematic -> dynamic transition speed (m/s)


@dataclass(frozen=True)
class TractorTrailerState:
    """8D articulated tractor-trailer state: [x1, y1, psi1, psi2, vx, vy1, r1, delta]."""

    x1: float       # tractor rear-axle center x (m)
    y1: float       # tractor rear-axle center y (m)
    psi1: float     # tractor heading (rad)
    psi2: float     # semitrailer heading (rad)
    vx: float       # longitudinal velocity (m/s)
    vy1: float = 0.0   # tractor lateral velocity (m/s)
    r1: float = 0.0    # tractor yaw rate (rad/s)
    delta: float = 0.0 # front wheel steering angle (rad)

    @property
    def hitch_angle(self) -> float:
        """Articulation angle phi = wrap(psi1 - psi2) in [-pi, pi]."""
        diff = (self.psi1 - self.psi2 + np.pi) % (2.0 * np.pi) - np.pi
        return float(diff)

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x1, self.y1], dtype=np.float64)

    @property
    def vel_world(self) -> np.ndarray:
        c, s = np.cos(self.psi1), np.sin(self.psi1)
        return np.array([self.vx * c - self.vy1 * s, self.vx * s + self.vy1 * c], dtype=np.float64)

    def as_array(self) -> np.ndarray:
        return np.array(
            [self.x1, self.y1, self.psi1, self.psi2, self.vx, self.vy1, self.r1, self.delta],
            dtype=np.float64,
        )

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "TractorTrailerState":
        return cls(
            x1=float(arr[0]),
            y1=float(arr[1]),
            psi1=float(arr[2]),
            psi2=float(arr[3]),
            vx=float(arr[4]),
            vy1=float(arr[5]),
            r1=float(arr[6]),
            delta=float(arr[7]),
        )


@dataclass(frozen=True)
class TractorTrailerControl:
    """Truck control input: longitudinal acceleration a_x (m/s^2) and steering rate d_delta (rad/s)."""

    ax: float
    d_delta: float

    def as_array(self) -> np.ndarray:
        return np.array([self.ax, self.d_delta], dtype=np.float64)


@dataclass(frozen=True)
class BodyCircle:
    """One rigid-body covering circle belonging to either tractor or semitrailer."""

    center: np.ndarray  # (2,) world position
    radius: float
    part: str           # 'tractor' | 'trailer'
    index: int


class TractorTrailerModel:
    """Dual-regime dynamic single-track + articulated trailer model (49t heavy truck)."""

    def __init__(self, params: TractorTrailerParams | None = None) -> None:
        self.params = params or TractorTrailerParams()

    def lateral_acceleration(self, state: TractorTrailerState) -> float:
        """Compute instantaneous tractor lateral acceleration a_y (m/s^2)."""
        p = self.params
        ay_kin = (state.vx * state.vx / p.tractor_wheelbase) * np.tan(state.delta)
        ay_dyn = state.vx * state.r1
        alpha = float(np.clip((state.vx - 1.5) / max(p.v_dyn_blend, 1.0), 0.0, 1.0))
        return float((1.0 - alpha) * ay_kin + alpha * ay_dyn)

    def _rhs(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Continuous-time ODE right-hand side dx/dt for 8D articulated state."""
        p = self.params
        _, _, psi1, psi2, vx, vy1, r1, delta = x
        ax, d_delta = float(u[0]), float(u[1])

        vx_pos = max(0.0, float(vx))
        phi = float((psi1 - psi2 + np.pi) % (2.0 * np.pi) - np.pi)

        # Kinematic baseline yaw rates (singularity-free at low speeds)
        r1_kin = (vx_pos / p.tractor_wheelbase) * np.tan(delta)
        psi2_dot_kin = (vx_pos * np.sin(phi) - p.hitch_offset * r1 * np.cos(phi)) / p.trailer_wheelbase

        # Dynamic single-track lateral + yaw equations with smooth tire force saturation
        alpha_blend = float(np.clip((vx_pos - 1.5) / max(p.v_dyn_blend, 1.0), 0.0, 1.0))
        if alpha_blend > 1e-4:
            vx_safe = max(vx_pos, 2.0)
            alpha_f = delta - np.arctan2(vy1 + p.lf1 * r1, vx_safe)
            alpha_r = -np.arctan2(vy1 - p.lr1 * r1, vx_safe)

            # Vertical load split (tractor + fifth-wheel vertical share)
            fz_f = p.m_tractor * p.gravity * (p.lr1 / p.tractor_wheelbase)
            fz_r = (p.m_tractor * (p.lf1 / p.tractor_wheelbase) + 0.35 * p.m_trailer) * p.gravity
            fy_f_max = p.mu_tire * fz_f
            fy_r_max = p.mu_tire * fz_r

            fy_f = fy_f_max * np.tanh((p.cf1 * alpha_f) / max(fy_f_max, 1.0))
            fy_r = fy_r_max * np.tanh((p.cr1 * alpha_r) / max(fy_r_max, 1.0))

            # Hitch coupling damping from loaded semitrailer inertia
            m_eff = p.m_tractor + 0.30 * p.m_trailer
            vy1_dot_dyn = (fy_f + fy_r) / m_eff - vx_safe * r1
            r1_dot_dyn = (p.lf1 * fy_f - p.lr1 * fy_r) / p.iz_tractor

            # Blend smoothly with kinematic tracker for low-speed stability
            tau_track = 0.25
            vy1_dot_kin = -vy1 / tau_track
            r1_dot_kin = (r1_kin - r1) / tau_track

            vy1_dot = (1.0 - alpha_blend) * vy1_dot_kin + alpha_blend * vy1_dot_dyn
            r1_dot = (1.0 - alpha_blend) * r1_dot_kin + alpha_blend * r1_dot_dyn
            psi1_dot = (1.0 - alpha_blend) * r1_kin + alpha_blend * r1
        else:
            tau_track = 0.20
            vy1_dot = -vy1 / tau_track
            r1_dot = (r1_kin - r1) / tau_track
            psi1_dot = r1_kin

        # Articulated trailer heading rate (includes lateral slip at hitch at higher speed)
        vy_hitch = vy1 + p.hitch_offset * r1
        psi2_dot_dyn = (vx_pos * np.sin(phi) - vy_hitch * np.cos(phi)) / p.trailer_wheelbase
        psi2_dot = (1.0 - alpha_blend) * psi2_dot_kin + alpha_blend * psi2_dot_dyn

        c1, s1 = np.cos(psi1), np.sin(psi1)
        x1_dot = vx_pos * c1 - vy1 * s1
        y1_dot = vx_pos * s1 + vy1 * c1

        return np.array(
            [x1_dot, y1_dot, psi1_dot, psi2_dot, ax, vy1_dot, r1_dot, d_delta],
            dtype=np.float64,
        )

    def step(
        self,
        state: TractorTrailerState,
        control: TractorTrailerControl,
        dt: float,
        substeps: int = 4,
    ) -> TractorTrailerState:
        """RK4 integration of the 8D articulated tractor-trailer model."""
        p = self.params
        x = state.as_array()
        u = np.array(
            [
                float(np.clip(control.ax, p.max_dcc, p.max_acc)),
                float(np.clip(control.d_delta, -p.max_steer_rate, p.max_steer_rate)),
            ],
            dtype=np.float64,
        )
        h = dt / max(1, substeps)
        for _ in range(max(1, substeps)):
            k1 = self._rhs(x, u)
            k2 = self._rhs(x + 0.5 * h * k1, u)
            k3 = self._rhs(x + 0.5 * h * k2, u)
            k4 = self._rhs(x + h * k3, u)
            x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            x[4] = float(np.clip(x[4], p.v_min, p.v_max))
            x[7] = float(np.clip(x[7], -p.max_steer, p.max_steer))
        return TractorTrailerState.from_array(x)

    def linearize(
        self,
        state: TractorTrailerState,
        control: TractorTrailerControl,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Central finite-difference Jacobians (Fx: 8x8, Fu: 8x2) of `step`."""
        x0 = state.as_array()
        u0 = control.as_array()
        eps = 1e-5
        Fx = np.zeros((8, 8), dtype=np.float64)
        Fu = np.zeros((8, 2), dtype=np.float64)
        for i in range(8):
            dx = np.zeros(8)
            dx[i] = eps
            xp = self.step(TractorTrailerState.from_array(x0 + dx), control, dt).as_array()
            xm = self.step(TractorTrailerState.from_array(x0 - dx), control, dt).as_array()
            Fx[:, i] = (xp - xm) / (2.0 * eps)
        for i in range(2):
            du = np.zeros(2)
            du[i] = eps
            xp = self.step(state, TractorTrailerControl(u0[0] + du[0], u0[1] + du[1]), dt).as_array()
            xm = self.step(state, TractorTrailerControl(u0[0] - du[0], u0[1] - du[1]), dt).as_array()
            Fu[:, i] = (xp - xm) / (2.0 * eps)
        return Fx, Fu


class TractorTrailerEnvelope:
    """Multi-body 20.5m tractor + semitrailer covering circles, OBBs, and swept-volume audit."""

    def __init__(self, params: TractorTrailerParams | None = None) -> None:
        self.params = params or TractorTrailerParams()
        # 3 tractor circles along [ -rear_overhang, wheelbase + front_overhang ] = [-1.5, 6.0] (7.5 m)
        self._tractor_offsets = np.linspace(-0.25, 4.75, 3)  # centers spacing 2.5 m
        self._tractor_rad = float(np.hypot(0.5 * self.params.tractor_width, 1.25))  # ~1.79 m covers full 7.5x2.55 box
        # 5 trailer circles along kingpin -> rear: [-12.0, +1.0] (13.0 m)
        self._trailer_offsets = np.linspace(-10.7, -0.3, 5)  # centers spacing 2.6 m
        self._trailer_rad = float(np.hypot(0.5 * self.params.trailer_width, 1.30))  # ~1.82 m covers full 13.0x2.55 box
        self._all_radii = np.array(
            [self._tractor_rad] * 3 + [self._trailer_rad] * 5, dtype=np.float64
        )
        self._part_names = tuple(
            [f"tractor_{i}" for i in range(3)] + [f"trailer_{i}" for i in range(5)]
        )

    def get_body_centers_array(self, state: TractorTrailerState) -> np.ndarray:
        """Fast vectorized (8, 2) array of tractor (3) + semitrailer (5) circle centers."""
        c1, s1 = np.cos(state.psi1), np.sin(state.psi1)
        c2, s2 = np.cos(state.psi2), np.sin(state.psi2)
        hx = state.x1 + self.params.hitch_offset * c1
        hy = state.y1 + self.params.hitch_offset * s1
        centers = np.empty((8, 2), dtype=np.float64)
        centers[:3, 0] = state.x1 + self._tractor_offsets * c1
        centers[:3, 1] = state.y1 + self._tractor_offsets * s1
        centers[3:, 0] = hx + self._trailer_offsets * c2
        centers[3:, 1] = hy + self._trailer_offsets * s2
        return centers

    def hitch_position(self, state: TractorTrailerState) -> np.ndarray:
        c1, s1 = np.cos(state.psi1), np.sin(state.psi1)
        return np.array(
            [state.x1 + self.params.hitch_offset * c1, state.y1 + self.params.hitch_offset * s1],
            dtype=np.float64,
        )

    def trailer_axle_position(self, state: TractorTrailerState) -> np.ndarray:
        hp = self.hitch_position(state)
        c2, s2 = np.cos(state.psi2), np.sin(state.psi2)
        return np.array(
            [hp[0] - self.params.trailer_wheelbase * c2, hp[1] - self.params.trailer_wheelbase * s2],
            dtype=np.float64,
        )

    def get_body_circles(self, state: TractorTrailerState) -> Tuple[BodyCircle, ...]:
        """Return 8 rigid-body covering circles (3 tractor + 5 semitrailer)."""
        circles: List[BodyCircle] = []
        c1, s1 = np.cos(state.psi1), np.sin(state.psi1)
        for idx, off in enumerate(self._tractor_offsets):
            center = np.array([state.x1 + off * c1, state.y1 + off * s1], dtype=np.float64)
            circles.append(BodyCircle(center=center, radius=self._tractor_rad, part="tractor", index=idx))

        hp = self.hitch_position(state)
        c2, s2 = np.cos(state.psi2), np.sin(state.psi2)
        for idx, off in enumerate(self._trailer_offsets):
            center = np.array([hp[0] + off * c2, hp[1] + off * s2], dtype=np.float64)
            circles.append(BodyCircle(center=center, radius=self._trailer_rad, part="trailer", index=idx))
        return tuple(circles)

    def get_obb_corners(self, state: TractorTrailerState) -> Tuple[np.ndarray, np.ndarray]:
        """Return exact 4x2 corner arrays for (tractor_obb, trailer_obb)."""
        p = self.params
        hw1 = 0.5 * p.tractor_width
        c1, s1 = np.cos(state.psi1), np.sin(state.psi1)
        R1 = np.array([[c1, -s1], [s1, c1]], dtype=np.float64)
        x_f1 = p.tractor_wheelbase + p.tractor_front_overhang
        x_r1 = -p.tractor_rear_overhang
        loc1 = np.array([[x_f1, hw1], [x_f1, -hw1], [x_r1, -hw1], [x_r1, hw1]], dtype=np.float64)
        tractor_obb = loc1 @ R1.T + np.array([state.x1, state.y1])

        hp = self.hitch_position(state)
        hw2 = 0.5 * p.trailer_width
        c2, s2 = np.cos(state.psi2), np.sin(state.psi2)
        R2 = np.array([[c2, -s2], [s2, c2]], dtype=np.float64)
        x_f2 = p.trailer_front_overhang
        x_r2 = -(p.trailer_wheelbase + p.trailer_rear_overhang)
        loc2 = np.array([[x_f2, hw2], [x_f2, -hw2], [x_r2, -hw2], [x_r2, hw2]], dtype=np.float64)
        trailer_obb = loc2 @ R2.T + hp
        return tractor_obb, trailer_obb

    def compute_swept_clearance_to_agent(
        self,
        state0: TractorTrailerState,
        state1: TractorTrailerState,
        agent_p0: np.ndarray,
        agent_p1: np.ndarray,
        agent_radius: float,
    ) -> Tuple[float, str]:
        """Vectorized continuous-time swept clearance across all 8 tractor+trailer body circles."""
        c0 = self.get_body_centers_array(state0)
        c1 = self.get_body_centers_array(state1)
        p0 = c0 - agent_p0[None, :]
        dp = (c1 - c0) - (agent_p1 - agent_p0)[None, :]
        a = np.einsum("ij,ij->i", dp, dp)
        t = np.where(a > 1e-14, np.clip(-np.einsum("ij,ij->i", p0, dp) / np.maximum(a, 1e-14), 0.0, 1.0), 0.0)
        diff = p0 + t[:, None] * dp
        dists = np.sqrt(np.einsum("ij,ij->i", diff, diff))
        clearances = dists - (self._all_radii + float(agent_radius))
        idx = int(np.argmin(clearances))
        return float(clearances[idx]), self._part_names[idx]

    def compute_swept_clearance_to_boundaries(
        self,
        state0: TractorTrailerState,
        state1: TractorTrailerState,
        boundaries: Sequence[StaticObstacle],
    ) -> Tuple[float, str]:
        """Fast vectorized swept clearance of all 8 tractor & trailer body centers to curbs."""
        if not boundaries:
            return float("inf"), "none"
        c0 = self.get_body_centers_array(state0)
        c1 = self.get_body_centers_array(state1)
        cmid = 0.5 * (c0 + c1)
        pts = np.vstack([c0, c1, cmid])  # (24, 2)
        hw = 0.5 * self.params.tractor_width

        p1s = np.array([o.p1 for o in boundaries], dtype=np.float64)  # (B, 2)
        p2s = np.array([o.p2 for o in boundaries], dtype=np.float64)  # (B, 2)
        segs = p2s - p1s                                              # (B, 2)
        seg_sq = np.maximum(np.einsum("ij,ij->i", segs, segs), 1e-14)  # (B,)

        # Vectorized point-to-segment distance for all (24, B) pairs
        rel = pts[:, None, :] - p1s[None, :, :]                       # (24, B, 2)
        t = np.clip(np.einsum("ijk,jk->ij", rel, segs) / seg_sq[None, :], 0.0, 1.0)
        proj = p1s[None, :, :] + t[:, :, None] * segs[None, :, :]
        diff = pts[:, None, :] - proj
        dists = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))         # (24, B)

        min_per_circle = np.min(dists.reshape(3, 8, -1), axis=(0, 2))  # (8,)
        idx = int(np.argmin(min_per_circle))
        min_d = float(min_per_circle[idx])
        # Exact segment-segment intersection refinement if very close to a curb
        if min_d < hw + 1.5:
            for b_i in range(8):
                if min_per_circle[b_i] < hw + 1.5:
                    for obs in boundaries:
                        d_ex = swept_circle_segment_min_distance(c0[b_i], c1[b_i], obs.p1, obs.p2)
                        if d_ex < min_d:
                            min_d = d_ex
                            idx = b_i
        return float(min_d - hw), self._part_names[idx]

    def offtracking_distance(self, state: TractorTrailerState) -> float:
        """Lateral deviation of trailer rear axle from tractor rear-axle heading line (内轮差)."""
        ta = self.trailer_axle_position(state)
        rel = ta - state.pos
        n1 = np.array([-np.sin(state.psi1), np.cos(state.psi1)], dtype=np.float64)
        return float(abs(np.dot(rel, n1)))
