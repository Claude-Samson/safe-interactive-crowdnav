"""Phase 6: 49t Tractor-Trailer Interactive Bilevel Planner & Multi-Body Hard Safety Filter.

Decouples vehicle dynamics & multi-body envelope from heterogeneous agent responses:
- Ego truck dynamics: 8D dual-regime dynamic single-track + articulated semitrailer (49t).
- Nominal trajectory interface: tracks externally provided reference waypoints/speed profile
  (e.g., Dynamic MINCO or road centerline planner).
- Interactive layer: evaluates candidate-conditioned heterogeneous responses (IDM/MOBIL/
  Intersection for road vehicles + convex ORCA for VRUs).
- Independent safety layer (`TruckHardSafetyFilter`): verifies continuous swept-volume
  clearance across ALL 8 tractor+trailer covering circles against vehicles, VRUs, and road
  boundaries (explicitly checking trailer off-tracking), plus hitch-angle jackknife &
  rollover lateral-acceleration hard gates, with articulated dynamic braking fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

from sicnav_core.behavior.road_agent_response import (
    HeterogeneousResponseModel,
    RoadVehicleState,
)
from sicnav_core.types import AgentState, StaticObstacle
from sicnav_core.vehicle_models.tractor_trailer import (
    TractorTrailerControl,
    TractorTrailerEnvelope,
    TractorTrailerModel,
    TractorTrailerParams,
    TractorTrailerState,
)


@dataclass(frozen=True)
class TruckWorldState:
    """Snapshot of a 49t tractor-trailer road scene with heterogeneous agents & curbs."""

    ego: TractorTrailerState
    ref_path: np.ndarray                         # (P, 2) nominal reference polyline (e.g. MINCO)
    target_speed: float                          # m/s
    vehicles: Tuple[RoadVehicleState, ...] = ()
    vrus: Tuple[AgentState, ...] = ()            # pedestrians & cyclists
    road_boundaries: Tuple[StaticObstacle, ...] = ()
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "ref_path", np.asarray(self.ref_path, dtype=np.float64))
        object.__setattr__(self, "vehicles", tuple(self.vehicles))
        object.__setattr__(self, "vrus", tuple(self.vrus))
        object.__setattr__(self, "road_boundaries", tuple(self.road_boundaries))


@dataclass(frozen=True)
class TruckSafetyAudit:
    """Independent multi-body hard safety audit for 49t articulated truck."""

    passed: bool
    min_vehicle_clearance_m: float
    min_vru_clearance_m: float
    min_boundary_clearance_m: float
    max_hitch_angle_rad: float
    max_lat_accel_mps2: float
    max_offtracking_m: float
    action_modified: bool = False
    fallback_triggered: bool = False
    violated_items: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TruckMPCConfig:
    """Configuration for 49t Tractor-Trailer Interactive Bilevel Planner."""

    horizon: int = 8
    dt: float = 0.25
    interaction_mode: str = "interactive"   # 'interactive' | 'cvmm'
    truck_params: TractorTrailerParams = TractorTrailerParams()
    vehicle_clearance_buffer_m: float = 1.0
    vru_clearance_buffer_m: float = 0.8
    boundary_clearance_buffer_m: float = 0.20
    # Candidate trajectory lattice (compact 5x3 grid + local refinement for real-time speed)
    accel_candidates: Tuple[float, ...] = (-3.5, -1.8, 0.0, 0.6, 1.1)
    lateral_offsets_m: Tuple[float, ...] = (0.0, 1.1, -1.1)
    enable_safety_filter: bool = True


@dataclass(frozen=True)
class TruckMPCPlan:
    """Output plan of the 49t Tractor-Trailer Interactive MPC."""

    first_control: TractorTrailerControl
    controls: Tuple[TractorTrailerControl, ...]
    ego_trajectory: Tuple[TractorTrailerState, ...]
    predicted_vehicles: Tuple[Tuple[RoadVehicleState, ...], ...]
    predicted_vrus: Tuple[Tuple[AgentState, ...], ...]
    safety_audit: TruckSafetyAudit
    solve_time_ms: float
    selected_cost: float


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _project_onto_polyline(pos: np.ndarray, path: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray, float]:
    """Vectorized NumPy projection returning (seg_idx, closest_pt, tangent_unit, signed_lateral_err)."""
    p1 = path[:-1]
    segs = path[1:] - p1
    seg_sq = np.einsum("ij,ij->i", segs, segs)
    valid = seg_sq > 1e-12
    safe_sq = np.where(valid, seg_sq, 1.0)
    t = np.clip(np.einsum("ij,ij->i", pos[None, :] - p1, segs) / safe_sq, 0.0, 1.0)
    pts = p1 + t[:, None] * segs
    diff = pos[None, :] - pts
    d2 = np.where(valid, np.einsum("ij,ij->i", diff, diff), np.inf)
    best_idx = int(np.argmin(d2))
    best_pt = pts[best_idx]
    seg_len = float(np.sqrt(max(float(seg_sq[best_idx]), 1e-12)))
    best_tan = segs[best_idx] / seg_len
    lat_err = float((pos[0] - best_pt[0]) * (-best_tan[1]) + (pos[1] - best_pt[1]) * best_tan[0])
    return best_idx, best_pt, best_tan, lat_err


def _lookahead_target(
    pos: np.ndarray,
    path: np.ndarray,
    lookahead_dist: float,
    lateral_offset: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Compute lookahead waypoint & reference heading along polyline with optional lateral offset."""
    seg_idx, closest, tan_u, _ = _project_onto_polyline(pos, path)
    rem = lookahead_dist
    cur = closest.copy()
    cur_tan = tan_u.copy()

    for i in range(seg_idx, len(path) - 1):
        p_end = path[i + 1]
        seg = p_end - cur
        seg_len = float(np.linalg.norm(seg))
        if seg_len >= rem and seg_len > 1e-6:
            cur_tan = seg / seg_len
            cur = cur + (rem / seg_len) * seg
            rem = 0.0
            break
        rem -= seg_len
        cur = p_end.copy()
        if seg_len > 1e-6:
            cur_tan = seg / seg_len

    normal = np.array([-cur_tan[1], cur_tan[0]], dtype=np.float64)
    target_pt = cur + lateral_offset * normal
    target_yaw = float(np.arctan2(cur_tan[1], cur_tan[0]))
    return target_pt, target_yaw


class TruckHardSafetyFilter:
    """Independent Phase 6 hard safety filter for 49t articulated tractor-semitrailer."""

    def __init__(
        self,
        params: Optional[TractorTrailerParams] = None,
        min_veh_clear_m: float = 0.35,
        min_vru_clear_m: float = 0.35,
        min_bound_clear_m: float = 0.05,
    ) -> None:
        self.params = params or TractorTrailerParams()
        self.model = TractorTrailerModel(self.params)
        self.envelope = TractorTrailerEnvelope(self.params)
        self.min_veh_clear_m = float(min_veh_clear_m)
        self.min_vru_clear_m = float(min_vru_clear_m)
        self.min_bound_clear_m = float(min_bound_clear_m)

    def audit_trajectory(
        self,
        ego_traj: Sequence[TractorTrailerState],
        veh_traj: Sequence[Tuple[RoadVehicleState, ...]],
        vru_traj: Sequence[Tuple[AgentState, ...]],
        boundaries: Sequence[StaticObstacle],
        action_modified: bool = False,
        fallback_triggered: bool = False,
    ) -> TruckSafetyAudit:
        """Independently certify multi-body swept clearance, hitch stability, and rollover limit."""
        p = self.params
        min_veh = float("inf")
        min_vru = float("inf")
        min_bnd = float("inf")
        max_phi = 0.0
        max_ay = 0.0
        max_off = 0.0
        violated: List[str] = []

        for k in range(len(ego_traj)):
            st = ego_traj[k]
            phi = abs(st.hitch_angle)
            ay = abs(self.model.lateral_acceleration(st))
            off = self.envelope.offtracking_distance(st)
            max_phi = max(max_phi, phi)
            max_ay = max(max_ay, ay)
            max_off = max(max_off, off)
            if phi > p.max_hitch_angle + 1e-3:
                violated.append(f"jackknife_hitch(k={k},phi={np.degrees(phi):.1f}deg)")
            if ay > p.max_lat_accel + 0.15:
                violated.append(f"rollover_lat_accel(k={k},ay={ay:.2f}m/s2)")

        for k in range(len(ego_traj) - 1):
            s0, s1 = ego_traj[k], ego_traj[k + 1]
            # Road boundaries (all 8 tractor+trailer circles swept)
            cl_b, part_b = self.envelope.compute_swept_clearance_to_boundaries(s0, s1, boundaries)
            min_bnd = min(min_bnd, cl_b)
            if cl_b < self.min_bound_clear_m:
                violated.append(f"boundary_intrusion(k={k+1},part={part_b},cl={cl_b:.3f}m)")

            # Surrounding vehicles (multi-body swept clearance vs vehicle half-length/width radius)
            if k + 1 < len(veh_traj):
                for v0, v1 in zip(veh_traj[k], veh_traj[k + 1]):
                    v_rad = 0.5 * float(np.hypot(v0.length * 0.6, v0.width))
                    cl_v, part_v = self.envelope.compute_swept_clearance_to_agent(
                        s0, s1, v0.pos, v1.pos, v_rad
                    )
                    min_veh = min(min_veh, cl_v)
                    if cl_v < self.min_veh_clear_m:
                        violated.append(f"vehicle_collision(k={k+1},veh={v0.agent_id},part={part_v},cl={cl_v:.3f}m)")

            # VRUs (pedestrians & cyclists)
            if k + 1 < len(vru_traj):
                for u0, u1 in zip(vru_traj[k], vru_traj[k + 1]):
                    cl_u, part_u = self.envelope.compute_swept_clearance_to_agent(
                        s0, s1, u0.pos, u1.pos, u0.radius
                    )
                    min_vru = min(min_vru, cl_u)
                    if cl_u < self.min_vru_clear_m:
                        violated.append(f"vru_collision(k={k+1},vru={u0.agent_id},part={part_u},cl={cl_u:.3f}m)")

        return TruckSafetyAudit(
            passed=len(violated) == 0,
            min_vehicle_clearance_m=min_veh,
            min_vru_clearance_m=min_vru,
            min_boundary_clearance_m=min_bnd,
            max_hitch_angle_rad=max_phi,
            max_lat_accel_mps2=max_ay,
            max_offtracking_m=max_off,
            action_modified=action_modified,
            fallback_triggered=fallback_triggered,
            violated_items=tuple(violated),
        )

    def filter_first_step(
        self,
        nominal_ctrl: TractorTrailerControl,
        world: TruckWorldState,
        next_vehicles: Sequence[RoadVehicleState],
        next_vrus: Sequence[AgentState],
        dt: float,
    ) -> Tuple[TractorTrailerControl, bool, bool]:
        """Verify 1-step swept multi-body safety; if unsafe, trigger stabilizing emergency brake."""
        p = self.params
        s0 = world.ego
        s1_nom = self.model.step(s0, nominal_ctrl, dt)

        audit_nom = self.audit_trajectory(
            [s0, s1_nom],
            [world.vehicles, tuple(next_vehicles)],
            [world.vrus, tuple(next_vrus)],
            world.road_boundaries,
        )
        if audit_nom.passed:
            return nominal_ctrl, False, False

        # Evaluate stabilizing braking candidates (decelerate hard while damping hitch angle & steering away)
        nom_min = min(audit_nom.min_vehicle_clearance_m, audit_nom.min_vru_clearance_m, audit_nom.min_boundary_clearance_m)
        ax_brake = max(p.max_dcc, -s0.vx / max(dt, 1e-3))
        d_delta_cands = [
            0.0,
            float(np.clip(-s0.delta / dt, -p.max_steer_rate, p.max_steer_rate)),
            nominal_ctrl.d_delta,
            p.max_steer_rate,
            -p.max_steer_rate,
        ]
        best_ctrl = TractorTrailerControl(ax=ax_brake, d_delta=0.0)
        best_score = -float("inf")
        best_passed = False

        for ax_c in (ax_brake, 0.5 * ax_brake):
            for dd_c in d_delta_cands:
                cand = TractorTrailerControl(ax=float(ax_c), d_delta=float(dd_c))
                s1_c = self.model.step(s0, cand, dt)
                aud_c = self.audit_trajectory(
                    [s0, s1_c],
                    [world.vehicles, tuple(next_vehicles)],
                    [world.vrus, tuple(next_vrus)],
                    world.road_boundaries,
                )
                c_min = min(aud_c.min_vehicle_clearance_m, aud_c.min_vru_clearance_m, aud_c.min_boundary_clearance_m)
                score = (100.0 if aud_c.passed else 0.0) + c_min - 0.1 * abs(s1_c.hitch_angle)
                if score > best_score:
                    best_score = score
                    best_ctrl = cand
                    best_passed = aud_c.passed

        # Safety monotonicity: if fallback didn't improve clearance over nominal and didn't pass, keep higher-clearance one
        s1_fb = self.model.step(s0, best_ctrl, dt)
        aud_fb = self.audit_trajectory(
            [s0, s1_fb],
            [world.vehicles, tuple(next_vehicles)],
            [world.vrus, tuple(next_vrus)],
            world.road_boundaries,
        )
        fb_min = min(aud_fb.min_vehicle_clearance_m, aud_fb.min_vru_clearance_m, aud_fb.min_boundary_clearance_m)
        if (not best_passed) and fb_min < nom_min - 1e-3:
            return nominal_ctrl, False, False

        return best_ctrl, True, True


class TractorTrailerInteractiveMPC:
    """Phase 6 Bilevel Interactive MPC for 49t Articulated Tractor-Semitrailer."""

    def __init__(
        self,
        config: Optional[TruckMPCConfig] = None,
        response_model: Optional[HeterogeneousResponseModel] = None,
    ) -> None:
        self.config = config or TruckMPCConfig()
        self.model = TractorTrailerModel(self.config.truck_params)
        self.envelope = TractorTrailerEnvelope(self.config.truck_params)
        self.response_model = response_model or HeterogeneousResponseModel()
        self.safety_filter = TruckHardSafetyFilter(self.config.truck_params)

    def _rollout_candidate(
        self,
        world: TruckWorldState,
        target_ax: float,
        lat_offset: float,
    ) -> Tuple[
        Tuple[TractorTrailerControl, ...],
        Tuple[TractorTrailerState, ...],
        Tuple[Tuple[RoadVehicleState, ...], ...],
        Tuple[Tuple[AgentState, ...], ...],
        float,
    ]:
        """Roll out one dynamically feasible truck trajectory + coupled heterogeneous agent responses."""
        cfg = self.config
        p = cfg.truck_params
        N = cfg.horizon
        dt = cfg.dt

        ego_states: List[TractorTrailerState] = [world.ego]
        controls: List[TractorTrailerControl] = []
        veh_traj: List[Tuple[RoadVehicleState, ...]] = [world.vehicles]
        vru_traj: List[Tuple[AgentState, ...]] = [world.vrus]

        cur_ego = world.ego
        cur_vehs = world.vehicles
        cur_vrus = world.vrus

        # Curvature-aware safe speed ceiling for 49t truck rollover & off-tracking protection
        cost = 0.0
        for k in range(N):
            # Lookahead steering tracker along nominal path + lateral offset
            lh = max(7.5, min(20.0, 1.3 * cur_ego.vx + 6.5))
            tgt_pt, tgt_yaw = _lookahead_target(cur_ego.pos, world.ref_path, lh, lat_offset)
            to_tgt = tgt_pt - cur_ego.pos
            alpha = _wrap_angle(float(np.arctan2(to_tgt[1], to_tgt[0])) - cur_ego.psi1)
            ld = max(3.5, float(np.linalg.norm(to_tgt)))
            delta_des = float(np.arctan2(2.0 * p.tractor_wheelbase * np.sin(alpha), ld))
            # Respect rollover lateral acceleration limit: |v^2 / L1 * tan(delta)| <= 0.85 * max_lat_accel
            if cur_ego.vx > 3.0:
                max_tan = (0.85 * p.max_lat_accel * p.tractor_wheelbase) / (cur_ego.vx * cur_ego.vx)
                max_delta_dyn = float(np.arctan(max_tan))
                delta_des = float(np.clip(delta_des, -max_delta_dyn, max_delta_dyn))
            delta_des = float(np.clip(delta_des, -p.max_steer, p.max_steer))

            d_delta = float(np.clip((delta_des - cur_ego.delta) / dt, -p.max_steer_rate, p.max_steer_rate))

            # Longitudinal acceleration respecting target speed & curvature speed cap
            # Slow down smoothly if steering angle is large (urban right-turn / tight curve)
            v_curve_cap = world.target_speed
            if abs(delta_des) > 0.08:
                v_curve_cap = min(
                    v_curve_cap,
                    float(np.sqrt(0.75 * p.max_lat_accel * p.tractor_wheelbase / max(abs(np.tan(delta_des)), 1e-3))),
                )
            ax_track = float(np.clip((v_curve_cap - cur_ego.vx) / max(1.0, dt * 3.0), p.max_dcc, p.max_acc))
            ax_cmd = float(np.clip(min(ax_track, target_ax) if target_ax < 0.0 else target_ax, p.max_dcc, p.max_acc))
            # Do not exceed v_curve_cap significantly
            if cur_ego.vx + ax_cmd * dt > v_curve_cap + 0.5:
                ax_cmd = float(np.clip((v_curve_cap - cur_ego.vx) / dt, p.max_dcc, p.max_acc))
            if cur_ego.vx + ax_cmd * dt < 0.0:
                ax_cmd = -cur_ego.vx / dt

            ctrl = TractorTrailerControl(ax=ax_cmd, d_delta=d_delta)
            nxt_ego = self.model.step(cur_ego, ctrl, dt, substeps=1)

            # Coupled heterogeneous agent response step
            ego_len_total = p.tractor_length + p.trailer_length
            if cfg.interaction_mode == "interactive":
                nxt_vehs, _ = self.response_model.step_vehicles(
                    cur_vehs, cur_ego.pos, cur_ego.vel_world, ego_len_total, dt, compute_sens=False
                )
                nxt_vrus = self.response_model.step_vrus(
                    cur_vrus, cur_ego.pos, cur_ego.vel_world, 2.2, world.road_boundaries, dt
                )
            else:
                # Non-interactive constant-velocity (CVMM) rollout
                nxt_vehs = tuple(
                    v.with_step(
                        v.x + dt * v.speed * np.cos(v.yaw),
                        v.y + dt * v.speed * np.sin(v.yaw),
                        v.yaw,
                        v.speed,
                    )
                    for v in cur_vehs
                )
                nxt_vrus = tuple(a.with_pos_vel(a.pos + dt * a.vel, a.vel) for a in cur_vrus)

            # Evaluate stage cost: progress + path tracking + comfort + multi-body safety margins
            _, _, _, lat_err = _project_onto_polyline(nxt_ego.pos, world.ref_path)
            speed_err = nxt_ego.vx - v_curve_cap
            ay = abs(self.model.lateral_acceleration(nxt_ego))
            phi = abs(nxt_ego.hitch_angle)

            cost += (
                0.8 * (lat_err ** 2)
                + 0.45 * (speed_err ** 2)
                + 0.25 * (ax_cmd ** 2)
                + 1.5 * (d_delta ** 2)
                + 0.2 * (lat_offset ** 2)
            )
            if phi > 0.85 * p.max_hitch_angle:
                cost += 5000.0 * ((phi - 0.85 * p.max_hitch_angle) ** 2 + 1.0)
            if ay > 0.90 * p.max_lat_accel:
                cost += 4000.0 * ((ay - 0.90 * p.max_lat_accel) ** 2 + 1.0)

            # Road boundary swept clearance across ALL 8 tractor+trailer circles
            cl_b, _ = self.envelope.compute_swept_clearance_to_boundaries(cur_ego, nxt_ego, world.road_boundaries)
            if cl_b < cfg.boundary_clearance_buffer_m:
                pen = cfg.boundary_clearance_buffer_m - cl_b
                cost += 8000.0 * (pen ** 2 + pen) + (50000.0 if cl_b < 0.0 else 0.0)

            # Surrounding vehicle swept clearance
            for v0, v1 in zip(cur_vehs, nxt_vehs):
                v_rad = 0.5 * float(np.hypot(v0.length * 0.6, v0.width))
                cl_v, _ = self.envelope.compute_swept_clearance_to_agent(cur_ego, nxt_ego, v0.pos, v1.pos, v_rad)
                if cl_v < cfg.vehicle_clearance_buffer_m:
                    pen = cfg.vehicle_clearance_buffer_m - cl_v
                    cost += 6000.0 * (pen ** 2 + pen) + (60000.0 if cl_v < 0.0 else 0.0)

            # VRU (pedestrian/cyclist) swept clearance across tractor + trailer inner-wheel zone!
            for u0, u1 in zip(cur_vrus, nxt_vrus):
                cl_u, _ = self.envelope.compute_swept_clearance_to_agent(cur_ego, nxt_ego, u0.pos, u1.pos, u0.radius)
                if cl_u < cfg.vru_clearance_buffer_m:
                    pen = cfg.vru_clearance_buffer_m - cl_u
                    cost += 9000.0 * (pen ** 2 + pen) + (80000.0 if cl_u < 0.0 else 0.0)

            controls.append(ctrl)
            ego_states.append(nxt_ego)
            veh_traj.append(nxt_vehs)
            vru_traj.append(nxt_vrus)
            cur_ego, cur_vehs, cur_vrus = nxt_ego, nxt_vehs, nxt_vrus

        # Reward forward progress along nominal path
        prog = float(np.linalg.norm(ego_states[-1].pos - ego_states[0].pos))
        cost -= 1.2 * prog
        return tuple(controls), tuple(ego_states), tuple(veh_traj), tuple(vru_traj), float(cost)

    def plan(self, world: TruckWorldState) -> TruckMPCPlan:
        """Solve one interactive bilevel planning cycle for the 49t tractor-trailer."""
        t0 = time.perf_counter()
        cfg = self.config

        # Cull distant road boundaries once per cycle (horizon reach + 25m trailer margin)
        cull_r = max(40.0, cfg.horizon * cfg.dt * max(world.ego.vx, world.target_speed) + 28.0)
        ep = world.ego.pos
        local_bnds = tuple(
            obs
            for obs in world.road_boundaries
            if (
                min(
                    float(np.linalg.norm(obs.p1 - ep)),
                    float(np.linalg.norm(obs.p2 - ep)),
                    float(np.linalg.norm(0.5 * (obs.p1 + obs.p2) - ep)),
                )
                <= cull_r
                or float(np.linalg.norm(obs.p2 - obs.p1)) > 50.0
            )
        )
        local_world = TruckWorldState(
            ego=world.ego,
            ref_path=world.ref_path,
            target_speed=world.target_speed,
            vehicles=world.vehicles,
            vrus=world.vrus,
            road_boundaries=local_bnds,
            timestamp=world.timestamp,
        )

        best_cost = float("inf")
        best_tuple = None

        # Coarse-to-fine structured interactive search over (accel, lateral offset)
        best_ax, best_lat = 0.0, 0.0
        for ax_c in cfg.accel_candidates:
            for lat_c in cfg.lateral_offsets_m:
                res = self._rollout_candidate(local_world, ax_c, lat_c)
                if res[4] < best_cost:
                    best_cost = res[4]
                    best_tuple = res
                    best_ax, best_lat = ax_c, lat_c

        # Local refinement around winning candidate
        for dax, dlat in ((-0.35, 0.0), (0.35, 0.0), (0.0, -0.4), (0.0, 0.4)):
            res = self._rollout_candidate(local_world, best_ax + dax, best_lat + dlat)
            if res[4] < best_cost:
                best_cost = res[4]
                best_tuple = res

        assert best_tuple is not None
        controls, ego_traj, veh_traj, vru_traj, sel_cost = best_tuple
        first_ctrl = controls[0]
        action_mod = False
        fb_trig = False

        if cfg.enable_safety_filter:
            filt_ctrl, action_mod, fb_trig = self.safety_filter.filter_first_step(
                first_ctrl,
                world,
                veh_traj[1] if len(veh_traj) > 1 else world.vehicles,
                vru_traj[1] if len(vru_traj) > 1 else world.vrus,
                cfg.dt,
            )
            if action_mod:
                first_ctrl = filt_ctrl
                # Recompute stage-1 state for accurate audit
                s1_new = self.model.step(world.ego, first_ctrl, cfg.dt)
                controls = (first_ctrl,) + controls[1:]
                ego_traj = (world.ego, s1_new) + ego_traj[2:]

        audit = self.safety_filter.audit_trajectory(
            ego_traj,
            veh_traj,
            vru_traj,
            world.road_boundaries,
            action_modified=action_mod,
            fallback_triggered=fb_trig,
        )
        solve_ms = (time.perf_counter() - t0) * 1000.0
        return TruckMPCPlan(
            first_control=first_ctrl,
            controls=controls,
            ego_trajectory=ego_traj,
            predicted_vehicles=veh_traj,
            predicted_vrus=vru_traj,
            safety_audit=audit,
            solve_time_ms=solve_ms,
            selected_cost=sel_cost,
        )
