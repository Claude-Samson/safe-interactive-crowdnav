"""Phase 5: Differentiable Road-Vehicle Behavior Response Models (IDM, MOBIL, Intersection).

Addresses Roadmap Section 5.1 & Phase 5:
- Explicitly separates behavior models by traffic participant type instead of forcing
  vehicles into pedestrian ORCA:
  1. Longitudinal car-following: smooth differentiable Intelligent Driver Model (IDM).
  2. Adjacent-lane merge / cut-in: MOBIL incentive + logistic Gap Acceptance yielding model.
  3. Unprotected intersection: TTA-based right-of-way priority & conflict-zone yielding.
  4. Driving style uncertainty: CAUTIOUS / NORMAL / ASSERTIVE style parameters with
     online Bayesian style belief update.
  5. Unified `HeterogeneousResponseModel` dispatching pedestrians (ORCA), cyclists
     (kinematically constrained ORCA), and vehicles (IDM/MOBIL/Intersection) with
     analytical/finite-difference sensitivities d(agent_state_{k+1}) / d(ego_state_k).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sicnav_core.types import AgentState, AgentType, EgoState, StaticObstacle

if TYPE_CHECKING:
    from sicnav_core.bilevel.orca_response_solver import (
        ConvexORCAResponseConfig,
        ConvexORCAResponseSolver,
    )


class DrivingStyle(str, Enum):
    CAUTIOUS = "cautious"
    NORMAL = "normal"
    ASSERTIVE = "assertive"


@dataclass(frozen=True)
class IDMParams:
    """Intelligent Driver Model parameters."""

    v_desired: float = 18.0       # m/s (~65 km/h)
    time_headway: float = 1.5     # T (s)
    min_gap: float = 2.5          # s0 (m)
    max_acc: float = 2.0          # a_max (m/s^2)
    comf_dcc: float = 2.5         # b_comf (m/s^2)
    max_dcc: float = -6.0         # hard emergency braking clamp (m/s^2)
    delta: float = 4.0            # acceleration exponent
    softplus_beta: float = 4.0    # smooth max(0, .) sharpness for differentiability


@dataclass(frozen=True)
class MOBILGapParams:
    """MOBIL politeness & logistic gap-acceptance parameters for merge / lane-change response."""

    politeness: float = 0.35          # p in MOBIL
    critical_time_gap: float = 1.4    # critical time gap (s) to yield to merging Ego
    min_spatial_gap: float = 4.0      # minimum bumper-to-bumper gap (m)
    lateral_influence_w: float = 2.6  # lateral distance over which Ego merge affects lane (m)
    yield_sharpness: float = 2.5      # logistic sharpness for smooth yielding response
    style: DrivingStyle = DrivingStyle.NORMAL

    @classmethod
    def for_style(cls, style: DrivingStyle) -> "MOBILGapParams":
        if style == DrivingStyle.CAUTIOUS:
            return cls(politeness=0.65, critical_time_gap=1.0, min_spatial_gap=3.0, style=style)
        if style == DrivingStyle.ASSERTIVE:
            return cls(politeness=0.05, critical_time_gap=2.6, min_spatial_gap=8.0, style=style)
        return cls(style=style)


@dataclass(frozen=True)
class IntersectionParams:
    """Unprotected intersection right-of-way and TTA negotiation parameters."""

    conflict_point: np.ndarray        # (2,) world coordinates of path conflict zone
    stop_line_dist: float = 5.0       # distance before conflict point to stop when yielding (m)
    has_priority: bool = False        # whether this surrounding vehicle nominally has ROW
    tta_margin_s: float = 0.8         # TTA advantage needed to assert
    sharpness: float = 2.2            # logistic transition sharpness
    style: DrivingStyle = DrivingStyle.NORMAL

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "conflict_point", np.asarray(self.conflict_point, dtype=np.float64).reshape(2)
        )


@dataclass(frozen=True)
class RoadVehicleState:
    """State of a surrounding road vehicle with lane/path context."""

    agent_id: int
    x: float
    y: float
    yaw: float
    speed: float
    length: float = 4.6
    width: float = 1.9
    lane_y: float = 0.0                # nominal lane centerline y (in road frame)
    target_speed: float = 16.0
    role: str = "lane_follower"        # 'lane_follower' | 'adjacent_merge' | 'intersection'
    style: DrivingStyle = DrivingStyle.NORMAL
    idm: IDMParams = IDMParams()
    mobil: Optional[MOBILGapParams] = None
    intersection: Optional[IntersectionParams] = None

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)

    @property
    def heading_vec(self) -> np.ndarray:
        return np.array([np.cos(self.yaw), np.sin(self.yaw)], dtype=np.float64)

    @property
    def vel(self) -> np.ndarray:
        return self.speed * self.heading_vec

    def with_step(self, x: float, y: float, yaw: float, speed: float) -> "RoadVehicleState":
        return RoadVehicleState(
            agent_id=self.agent_id,
            x=float(x),
            y=float(y),
            yaw=float(yaw),
            speed=float(speed),
            length=self.length,
            width=self.width,
            lane_y=self.lane_y,
            target_speed=self.target_speed,
            role=self.role,
            style=self.style,
            idm=self.idm,
            mobil=self.mobil,
            intersection=self.intersection,
        )


@dataclass(frozen=True)
class VehicleResponseOutput:
    """One-step road-vehicle interactive response and metadata."""

    agent_id: int
    accel: float
    next_state: RoadVehicleState
    yield_probability: float
    effective_gap_m: float
    da_dego_pos: np.ndarray   # (2,) sensitivity da / d[ego_x, ego_y]
    da_dego_vel: np.ndarray   # (2,) sensitivity da / d[ego_vx, ego_vy]


def _sigmoid(x: float) -> float:
    x_c = float(np.clip(x, -40.0, 40.0))
    return float(1.0 / (1.0 + np.exp(-x_c)))


def _softplus(x: float, beta: float = 4.0) -> Tuple[float, float]:
    """Return smooth max(0, x) and its exact derivative sigmoid(beta * x)."""
    bx = beta * x
    if bx > 30.0:
        return float(x), 1.0
    if bx < -30.0:
        return 0.0, 0.0
    val = float(np.log1p(np.exp(bx)) / beta)
    deriv = float(1.0 / (1.0 + np.exp(-bx)))
    return val, deriv


def compute_idm_acceleration_with_derivs(
    v: float,
    v_lead: float,
    gap: float,
    params: IDMParams,
) -> Tuple[float, float, float, float]:
    """Smooth differentiable IDM acceleration and exact partial derivatives.

    Args:
        v: follower speed (m/s).
        v_lead: leader speed projected onto follower lane (m/s).
        gap: bumper-to-bumper net gap s (m).
        params: IDMParams.

    Returns:
        (accel, da_ds, da_dv, da_dv_lead)
    """
    v_pos = max(0.0, float(v))
    s_safe = max(0.5, float(gap))
    dv = v_pos - float(v_lead)  # positive when closing on slower leader
    v0 = max(0.5, float(params.v_desired))
    a_max = float(params.max_acc)
    b_comf = max(0.2, float(params.comf_dcc))
    sqrt_ab = float(2.0 * np.sqrt(a_max * b_comf))

    raw_dyn = v_pos * params.time_headway + (v_pos * dv) / sqrt_ab
    dyn_term, d_sp = _softplus(raw_dyn, beta=params.softplus_beta)
    s_star = params.min_gap + dyn_term

    free_ratio = (v_pos / v0) ** params.delta
    int_ratio = (s_star / s_safe) ** 2
    a_raw = a_max * (1.0 - free_ratio - int_ratio)

    if a_raw <= params.max_dcc:
        return float(params.max_dcc), 0.0, 0.0, 0.0

    # Exact partial derivatives:
    # da / ds = +2 * a_max * s_star^2 / s^3
    da_ds = 2.0 * a_max * (s_star * s_star) / (s_safe ** 3)

    # d(raw_dyn)/dv = T + (2*v - v_lead) / sqrt_ab
    # d(raw_dyn)/dv_lead = -v / sqrt_ab
    ds_star_dv = d_sp * (params.time_headway + (2.0 * v_pos - v_lead) / sqrt_ab)
    ds_star_dv_lead = d_sp * (-v_pos / sqrt_ab)

    d_free_dv = params.delta * ((v_pos / v0) ** (params.delta - 1.0)) / v0 if v_pos > 1e-6 else 0.0
    da_dv = -a_max * (d_free_dv + 2.0 * s_star * ds_star_dv / (s_safe * s_safe))
    da_dv_lead = -a_max * (2.0 * s_star * ds_star_dv_lead / (s_safe * s_safe))

    return float(a_raw), float(da_ds), float(da_dv), float(da_dv_lead)


def compute_mobil_merge_response(
    veh: RoadVehicleState,
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    ego_length: float,
    dt: float,
    lead_vehicle: Optional[RoadVehicleState] = None,
    compute_sens: bool = True,
) -> VehicleResponseOutput:
    """Interactive IDM + MOBIL / Gap Acceptance response for lane-following or adjacent merge.

    When Ego approaches/merges laterally toward `veh`'s lane ahead of `veh`:
    - Computes lateral intrusion factor `w_lat` smoothly via Gaussian/logistic kernel.
    - Evaluates Gap Acceptance yielding probability `p_yield` based on longitudinal gap,
      time gap, and driving style (`CAUTIOUS` vs `NORMAL` vs `ASSERTIVE`).
    - Blends free/lead-following IDM with Ego-yielding IDM weighted by `w_lat * p_yield`,
      yielding smooth, non-zero bilevel sensitivities to Ego's position and velocity!
    """
    mobil = veh.mobil or MOBILGapParams.for_style(veh.style)
    idm = IDMParams(
        v_desired=veh.target_speed,
        time_headway=veh.idm.time_headway,
        min_gap=veh.idm.min_gap,
        max_acc=veh.idm.max_acc,
        comf_dcc=veh.idm.comf_dcc,
        max_dcc=veh.idm.max_dcc,
        delta=veh.idm.delta,
    )

    def eval_accel(ep: np.ndarray, ev: np.ndarray) -> Tuple[float, float, float]:
        h_vec = veh.heading_vec
        n_vec = np.array([-h_vec[1], h_vec[0]], dtype=np.float64)

        # Base acceleration (either free-road or following existing same-lane leader)
        if lead_vehicle is not None:
            rel_l = lead_vehicle.pos - veh.pos
            lon_l = float(np.dot(rel_l, h_vec)) - 0.5 * (veh.length + lead_vehicle.length)
            v_l = float(np.dot(lead_vehicle.vel, h_vec))
            a_base, _, _, _ = compute_idm_acceleration_with_derivs(veh.speed, v_l, max(0.5, lon_l), idm)
        else:
            a_base, _, _, _ = compute_idm_acceleration_with_derivs(veh.speed, veh.target_speed, 200.0, idm)

        # Ego relative geometry in vehicle lane frame
        rel_e = ep - veh.pos
        lon_e = float(np.dot(rel_e, h_vec))
        lat_e = abs(float(np.dot(rel_e, n_vec)))
        net_gap = lon_e - 0.5 * (veh.length + ego_length)
        v_ego_lon = float(np.dot(ev, h_vec))

        # Smooth longitudinal ahead-gate: Ego only influences `veh` when Ego is ahead or alongside
        ahead_gate = _sigmoid(1.2 * (lon_e + 0.3 * ego_length))

        # Smooth lateral lane-intrusion weight: 1.0 when Ego is in same lane, decays over lateral_influence_w
        lat_norm = lat_e / max(mobil.lateral_influence_w, 0.5)
        w_lat = float(np.exp(-1.5 * (lat_norm * lat_norm)))

        # Gap Acceptance & MOBIL politeness yielding probability
        time_gap = net_gap / max(veh.speed, 1.5)
        gap_margin = (time_gap - mobil.critical_time_gap) + 0.15 * (net_gap - mobil.min_spatial_gap)
        politeness_bias = 1.5 * (mobil.politeness - 0.25)
        # If Ego is ALREADY squarely in the same lane (lat_e < 1.2 m), even assertive drivers must brake to avoid rear-ending!
        same_lane_mandatory = _sigmoid(4.0 * (1.35 - lat_e))
        p_yield_merge = _sigmoid(mobil.yield_sharpness * (gap_margin + politeness_bias))
        p_yield = float(max(same_lane_mandatory, p_yield_merge))

        # Ego-as-leader IDM acceleration
        a_yield_ego, _, _, _ = compute_idm_acceleration_with_derivs(
            veh.speed, v_ego_lon, max(0.5, net_gap), idm
        )

        # Only decelerate relative to base when Ego is slower/closer
        influence = ahead_gate * w_lat * p_yield
        a_eff = a_base + influence * min(0.0, a_yield_ego - a_base)
        a_eff = float(np.clip(a_eff, idm.max_dcc, idm.max_acc))
        return a_eff, p_yield, float(net_gap)

    a0, p_y, gap0 = eval_accel(ego_pos, ego_vel)

    da_dp = np.zeros(2, dtype=np.float64)
    da_dv = np.zeros(2, dtype=np.float64)
    if compute_sens:
        eps = 1e-4
        for i in range(2):
            dp = np.zeros(2)
            dp[i] = eps
            ap, _, _ = eval_accel(ego_pos + dp, ego_vel)
            am, _, _ = eval_accel(ego_pos - dp, ego_vel)
            da_dp[i] = (ap - am) / (2.0 * eps)

            dv = np.zeros(2)
            dv[i] = eps
            ap, _, _ = eval_accel(ego_pos, ego_vel + dv)
            am, _, _ = eval_accel(ego_pos, ego_vel - dv)
            da_dv[i] = (ap - am) / (2.0 * eps)

    # Kinematic lane-following integration
    v_next = max(0.0, veh.speed + a0 * dt)
    dist = 0.5 * (veh.speed + v_next) * dt
    hv = veh.heading_vec
    nxt = veh.with_step(veh.x + dist * hv[0], veh.y + dist * hv[1], veh.yaw, v_next)
    return VehicleResponseOutput(
        agent_id=veh.agent_id,
        accel=a0,
        next_state=nxt,
        yield_probability=p_y,
        effective_gap_m=gap0,
        da_dego_pos=da_dp,
        da_dego_vel=da_dv,
    )


def compute_intersection_vehicle_response(
    veh: RoadVehicleState,
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    ego_length: float,
    dt: float,
    compute_sens: bool = True,
) -> VehicleResponseOutput:
    """Interactive unprotected intersection yielding / asserting response via TTA negotiation."""
    ip = veh.intersection or IntersectionParams(conflict_point=np.zeros(2))
    idm = IDMParams(
        v_desired=veh.target_speed,
        time_headway=veh.idm.time_headway,
        min_gap=veh.idm.min_gap,
        max_acc=veh.idm.max_acc,
        comf_dcc=veh.idm.comf_dcc,
        max_dcc=veh.idm.max_dcc,
        delta=veh.idm.delta,
    )

    def eval_accel(ep: np.ndarray, ev: np.ndarray) -> Tuple[float, float, float]:
        h_vec = veh.heading_vec
        to_conf_v = ip.conflict_point - veh.pos
        dist_v = float(np.dot(to_conf_v, h_vec))
        # Already past conflict zone -> resume free driving
        if dist_v < -0.5 * veh.length:
            a_free, _, _, _ = compute_idm_acceleration_with_derivs(veh.speed, veh.target_speed, 200.0, idm)
            return a_free, 0.0, 200.0

        to_conf_e = ip.conflict_point - ep
        dist_e = float(np.linalg.norm(to_conf_e))
        e_speed_toward = float(np.dot(ev, to_conf_e) / max(dist_e, 1e-3))

        # Ego already cleared or moving away from conflict point
        ego_approaching = _sigmoid(2.0 * (e_speed_toward + 0.5)) * _sigmoid(0.5 * (28.0 - dist_e))
        tta_v = max(0.0, dist_v) / max(veh.speed, 1.5)
        tta_e = max(0.0, dist_e - 0.5 * ego_length) / max(e_speed_toward, 1.5)

        style_bias = (
            0.8 if veh.style == DrivingStyle.CAUTIOUS else (-0.8 if veh.style == DrivingStyle.ASSERTIVE else 0.0)
        )
        priority_bias = -1.2 if ip.has_priority else 0.6

        # Positive (tta_v - tta_e) means Ego arrives sooner -> vehicle yields!
        # Also if Ego is already inside the conflict zone (dist_e < 0.6*ego_length + 3.0), vehicle must yield.
        ego_in_box = _sigmoid(2.5 * (0.6 * ego_length + 3.0 - dist_e))
        p_yield_tta = _sigmoid(ip.sharpness * ((tta_v - tta_e) + style_bias + priority_bias - ip.tta_margin_s))
        p_yield = float(max(ego_in_box, ego_approaching * p_yield_tta))

        a_free, _, _, _ = compute_idm_acceleration_with_derivs(veh.speed, veh.target_speed, 200.0, idm)
        gap_to_stop = max(0.5, dist_v - ip.stop_line_dist - 0.5 * veh.length)
        a_stop, _, _, _ = compute_idm_acceleration_with_derivs(veh.speed, 0.0, gap_to_stop, idm)

        a_eff = a_free + p_yield * min(0.0, a_stop - a_free)
        a_eff = float(np.clip(a_eff, idm.max_dcc, idm.max_acc))
        return a_eff, p_yield, float(gap_to_stop)

    a0, p_y, gap0 = eval_accel(ego_pos, ego_vel)

    da_dp = np.zeros(2, dtype=np.float64)
    da_dv = np.zeros(2, dtype=np.float64)
    if compute_sens:
        eps = 1e-4
        for i in range(2):
            dp = np.zeros(2)
            dp[i] = eps
            ap, _, _ = eval_accel(ego_pos + dp, ego_vel)
            am, _, _ = eval_accel(ego_pos - dp, ego_vel)
            da_dp[i] = (ap - am) / (2.0 * eps)

            dv = np.zeros(2)
            dv[i] = eps
            ap, _, _ = eval_accel(ego_pos, ego_vel + dv)
            am, _, _ = eval_accel(ego_pos, ego_vel - dv)
            da_dv[i] = (ap - am) / (2.0 * eps)

    v_next = max(0.0, veh.speed + a0 * dt)
    dist = 0.5 * (veh.speed + v_next) * dt
    hv = veh.heading_vec
    nxt = veh.with_step(veh.x + dist * hv[0], veh.y + dist * hv[1], veh.yaw, v_next)
    return VehicleResponseOutput(
        agent_id=veh.agent_id,
        accel=a0,
        next_state=nxt,
        yield_probability=p_y,
        effective_gap_m=gap0,
        da_dego_pos=da_dp,
        da_dego_vel=da_dv,
    )


class HeterogeneousResponseModel:
    """Unified Phase 5 multi-type interactive response dispatcher (VRUs + Road Vehicles).

    - Pedestrians & cyclists -> Convex ORCA (with cyclist higher speed/radius envelope)
    - Passenger vehicles -> IDM + MOBIL/Gap Acceptance or Intersection TTA response
    - Supports multi-style Bayesian belief tracking over CAUTIOUS / NORMAL / ASSERTIVE.
    """

    def __init__(
        self,
        orca_config: Optional["ConvexORCAResponseConfig"] = None,
        use_cpp_vru: bool = True,
    ) -> None:
        from sicnav_core.bilevel.orca_response_solver import (
            ConvexORCAResponseConfig,
            ConvexORCAResponseSolver,
        )

        self.orca_solver = ConvexORCAResponseSolver(orca_config or ConvexORCAResponseConfig())
        self.use_cpp_vru = bool(use_cpp_vru)
        self._style_beliefs: Dict[int, Dict[DrivingStyle, float]] = {}

    def step_vehicles(
        self,
        vehicles: Sequence[RoadVehicleState],
        ego_pos: np.ndarray,
        ego_vel: np.ndarray,
        ego_length: float,
        dt: float,
        compute_sens: bool = False,
    ) -> Tuple[Tuple[RoadVehicleState, ...], Tuple[VehicleResponseOutput, ...]]:
        """Advance all road vehicles one step with interactive responses to Ego."""
        next_states: List[RoadVehicleState] = []
        outputs: List[VehicleResponseOutput] = []

        for idx, veh in enumerate(vehicles):
            if veh.role == "intersection":
                resp = compute_intersection_vehicle_response(
                    veh, ego_pos, ego_vel, ego_length, dt, compute_sens=compute_sens
                )
            else:
                # Find nearest same-lane leader vehicle ahead (if any)
                lead = None
                best_lon = float("inf")
                hv = veh.heading_vec
                nv = np.array([-hv[1], hv[0]])
                for j, other in enumerate(vehicles):
                    if j == idx:
                        continue
                    rel = other.pos - veh.pos
                    lon = float(np.dot(rel, hv))
                    lat = abs(float(np.dot(rel, nv)))
                    if lon > 0.0 and lat < 1.8 and lon < best_lon:
                        best_lon = lon
                        lead = other
                resp = compute_mobil_merge_response(
                    veh, ego_pos, ego_vel, ego_length, dt, lead_vehicle=lead, compute_sens=compute_sens
                )
            next_states.append(resp.next_state)
            outputs.append(resp)

        return tuple(next_states), tuple(outputs)

    def step_vrus(
        self,
        vrus: Sequence[AgentState],
        ego_pos: np.ndarray,
        ego_vel: np.ndarray,
        ego_radius: float,
        static_obstacles: Sequence[StaticObstacle],
        dt: float,
    ) -> Tuple[AgentState, ...]:
        """Advance pedestrians & cyclists via C++17 (or Python fallback) convex ORCA response."""
        if not vrus:
            return ()
        ego_yaw = float(np.arctan2(ego_vel[1], ego_vel[0])) if np.linalg.norm(ego_vel) > 1e-4 else 0.0
        ego_st = EgoState(
            x=float(ego_pos[0]),
            y=float(ego_pos[1]),
            theta=ego_yaw,
            v=float(np.linalg.norm(ego_vel)),
            radius=float(ego_radius),
        )
        cpp_fn = None
        if self.use_cpp_vru:
            try:
                from sicnav_core.solvers.cpp_bilevel_mpc import cpp_solve_lower_orca_qp

                cpp_fn = cpp_solve_lower_orca_qp
            except Exception:
                cpp_fn = None

        nxt: List[AgentState] = []
        for idx, ag in enumerate(vrus):
            if cpp_fn is not None:
                v_out, _, _, _, _ = cpp_fn(
                    agent_idx=idx,
                    agents=vrus,
                    ego=ego_st,
                    static_obstacles=static_obstacles,
                    dt=dt,
                    compute_sens=False,
                )
                v_new = v_out[:2]
            else:
                sol = self.orca_solver.solve_agent(ag, vrus, ego_st, static_obstacles, dt)
                v_new = sol.velocity
            if ag.agent_type == AgentType.CYCLIST and np.linalg.norm(ag.vel) > 0.5:
                v_new = 0.65 * v_new + 0.35 * ag.vel
            nxt.append(ag.with_pos_vel(ag.pos + dt * v_new, v_new))
        return tuple(nxt)

    def update_vehicle_style_belief(
        self,
        veh: RoadVehicleState,
        observed_accel: float,
        ego_pos: np.ndarray,
        ego_vel: np.ndarray,
        ego_length: float,
        dt: float,
    ) -> Dict[DrivingStyle, float]:
        """Online Bayesian belief update over CAUTIOUS / NORMAL / ASSERTIVE driving styles."""
        prior = self._style_beliefs.get(
            veh.agent_id,
            {DrivingStyle.CAUTIOUS: 1.0 / 3.0, DrivingStyle.NORMAL: 1.0 / 3.0, DrivingStyle.ASSERTIVE: 1.0 / 3.0},
        )
        sigma = 0.8  # accel observation noise std (m/s^2)
        unnorm: Dict[DrivingStyle, float] = {}
        for style in (DrivingStyle.CAUTIOUS, DrivingStyle.NORMAL, DrivingStyle.ASSERTIVE):
            v_styled = RoadVehicleState(
                agent_id=veh.agent_id,
                x=veh.x,
                y=veh.y,
                yaw=veh.yaw,
                speed=veh.speed,
                length=veh.length,
                width=veh.width,
                lane_y=veh.lane_y,
                target_speed=veh.target_speed,
                role=veh.role,
                style=style,
                idm=veh.idm,
                mobil=MOBILGapParams.for_style(style),
                intersection=veh.intersection,
            )
            if veh.role == "intersection":
                pred_a = compute_intersection_vehicle_response(v_styled, ego_pos, ego_vel, ego_length, dt).accel
            else:
                pred_a = compute_mobil_merge_response(v_styled, ego_pos, ego_vel, ego_length, dt).accel
            lik = float(np.exp(-0.5 * ((observed_accel - pred_a) / sigma) ** 2))
            unnorm[style] = max(1e-3, prior[style] * lik)

        tot = sum(unnorm.values())
        post = {k: v / tot for k, v in unnorm.items()}
        self._style_beliefs[veh.agent_id] = post
        return post
