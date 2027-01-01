"""Python ctypes wrapper for the C++17 49t Tractor-Trailer Continuous Bilevel SQP / SQP-RTI solver."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from sicnav_core.behavior.road_agent_response import (
    DrivingStyle,
    HeterogeneousResponseModel,
    MOBILGapParams,
    RoadVehicleState,
)
from sicnav_core.solvers.cpp_bilevel_mpc import _C_DBL_PTR, _C_INT_PTR, _load_cpp_lib
from sicnav_core.solvers.truck_interactive_mpc import (
    TruckMPCConfig,
    TruckMPCPlan,
    TruckSafetyAudit,
    TruckWorldState,
)
from sicnav_core.types import AgentState, StaticObstacle, UpperSolverMode
from sicnav_core.vehicle_models.tractor_trailer import (
    TractorTrailerControl,
    TractorTrailerParams,
    TractorTrailerState,
)

_TRUCK_API_READY = False


def _ensure_truck_api() -> ctypes.CDLL:
    global _TRUCK_API_READY
    lib = _load_cpp_lib()
    if not _TRUCK_API_READY:
        lib.sicnav_truck_step_rk4.argtypes = [
            _C_DBL_PTR,
            _C_DBL_PTR,
            ctypes.c_double,
            ctypes.c_int,
            _C_DBL_PTR,
        ]
        lib.sicnav_truck_step_rk4.restype = None

        lib.sicnav_solve_truck_bilevel_mpc.argtypes = [
            _C_DBL_PTR,       # ego_x0 (8)
            _C_DBL_PTR,       # ref_path_xy (P*2)
            ctypes.c_int,     # n_path_pts
            ctypes.c_double,  # target_speed
            ctypes.c_int,     # num_vehs
            _C_DBL_PTR,       # vehs_flat (V*22)
            ctypes.c_int,     # num_vrus
            _C_DBL_PTR,       # vrus_flat (U*9)
            ctypes.c_int,     # num_boundaries
            _C_DBL_PTR,       # boundaries_flat (B*4)
            _C_DBL_PTR,       # prev_controls (N*2 or NULL)
            _C_INT_PTR,       # cfg_ints (5)
            _C_DBL_PTR,       # cfg_doubles (10)
            _C_DBL_PTR,       # out_controls (N*2)
            _C_DBL_PTR,       # out_ego_traj ((N+1)*8)
            _C_DBL_PTR,       # out_veh_trajs (V*(N+1)*4)
            _C_DBL_PTR,       # out_vru_trajs (U*(N+1)*4)
            _C_DBL_PTR,       # out_stats (16)
        ]
        lib.sicnav_solve_truck_bilevel_mpc.restype = ctypes.c_int
        _TRUCK_API_READY = True
    return lib


def cpp_truck_step_rk4(
    state: TractorTrailerState,
    control: TractorTrailerControl,
    dt: float,
    substeps: int = 4,
) -> TractorTrailerState:
    """Call native C++17 8D RK4 step directly (for exact physics parity verification)."""
    lib = _ensure_truck_api()
    x_in = np.ascontiguousarray(state.as_array(), dtype=np.float64)
    u_in = np.ascontiguousarray(control.as_array(), dtype=np.float64)
    x_out = np.zeros(8, dtype=np.float64)
    lib.sicnav_truck_step_rk4(
        x_in.ctypes.data_as(_C_DBL_PTR),
        u_in.ctypes.data_as(_C_DBL_PTR),
        float(dt),
        int(substeps),
        x_out.ctypes.data_as(_C_DBL_PTR),
    )
    return TractorTrailerState.from_array(x_out)


def _pack_vehicles(vehs: Sequence[RoadVehicleState]) -> np.ndarray:
    arr = np.zeros((len(vehs), 22), dtype=np.float64)
    role_map = {"lane_follower": 0, "adjacent_merge": 1, "intersection": 2}
    style_map = {DrivingStyle.CAUTIOUS: 0, DrivingStyle.NORMAL: 1, DrivingStyle.ASSERTIVE: 2}
    for i, v in enumerate(vehs):
        mob = v.mobil or MOBILGapParams.for_style(v.style)
        cx = float(v.intersection.conflict_point[0]) if v.intersection is not None else 0.0
        cy = float(v.intersection.conflict_point[1]) if v.intersection is not None else 0.0
        sld = float(v.intersection.stop_line_dist) if v.intersection is not None else 5.0
        prio = 1.0 if (v.intersection is not None and v.intersection.has_priority) else 0.0
        arr[i] = (
            float(v.agent_id), v.x, v.y, v.yaw, v.speed,
            v.length, v.width, v.target_speed,
            float(role_map.get(v.role, 0)), float(style_map.get(v.style, 1)),
            v.idm.time_headway, v.idm.min_gap, v.idm.max_acc, v.idm.comf_dcc, v.idm.max_dcc,
            mob.politeness, mob.critical_time_gap, mob.min_spatial_gap,
            cx, cy, sld, prio,
        )
    return np.ascontiguousarray(arr, dtype=np.float64)


def _pack_vrus(vrus: Sequence[AgentState]) -> np.ndarray:
    arr = np.zeros((len(vrus), 9), dtype=np.float64)
    for i, a in enumerate(vrus):
        arr[i] = (a.x, a.y, a.vx, a.vy, a.gx, a.gy, a.radius, a.v_max, a.safety_space)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _pack_boundaries(bnds: Sequence[StaticObstacle]) -> np.ndarray:
    arr = np.zeros((len(bnds), 4), dtype=np.float64)
    for i, o in enumerate(bnds):
        arr[i] = (o.p1[0], o.p1[1], o.p2[0], o.p2[1])
    return np.ascontiguousarray(arr, dtype=np.float64)


@dataclass(frozen=True)
class CppTruckSQPConfig:
    """Configuration for the native C++17 49t Tractor-Trailer Continuous SQP / SQP-RTI solver."""

    horizon: int = 8
    dt: float = 0.25
    upper_mode: UpperSolverMode = UpperSolverMode.SQP_RTI
    interaction_mode: str = "interactive"   # 'interactive' | 'cvmm'
    qp_backend: str = "auto"                # 'auto' | 'full_condensing' | 'sparse_riccati'
    max_sqp_iters: int = 6
    enable_safety_filter: bool = True
    truck_params: TractorTrailerParams = TractorTrailerParams()
    veh_buffer: float = 1.1
    vru_buffer: float = 0.9
    bnd_buffer: float = 0.25
    w_lat: float = 2.2
    w_yaw: float = 8.0
    w_speed: float = 1.2
    w_hitch: float = 0.6
    w_ax: float = 0.4
    w_ddelta: float = 6.0


class CppTractorTrailerBilevelMPC:
    """Native C++17 continuous Bilevel SQP / SQP-RTI planner for 49t tractor-semitrailer."""

    def __init__(self, config: Optional[CppTruckSQPConfig] = None) -> None:
        self.config = config or CppTruckSQPConfig()
        self._lib = _ensure_truck_api()
        self.response_model = HeterogeneousResponseModel()
        self._prev_controls: Optional[np.ndarray] = None

        c = self.config
        backend_map = {"auto": 0, "full_condensing": 1, "sparse_riccati": 2}
        if c.qp_backend not in backend_map:
            raise ValueError(f"Unknown qp_backend: {c.qp_backend!r}. Expected one of {tuple(backend_map)}.")
        self.last_used_sparse_backend: bool = False
        self.last_qp_solve_time_ms: float = 0.0
        self._cfg_ints = np.ascontiguousarray(
            [
                c.horizon,
                1 if c.upper_mode == UpperSolverMode.SQP_RTI else 0,
                1 if c.interaction_mode == "interactive" else 0,
                c.max_sqp_iters,
                1 if c.enable_safety_filter else 0,
                backend_map[c.qp_backend],
            ],
            dtype=np.int32,
        )
        self._cfg_doubles = np.ascontiguousarray(
            [
                c.dt,
                c.veh_buffer,
                c.vru_buffer,
                c.bnd_buffer,
                c.w_lat,
                c.w_yaw,
                c.w_speed,
                c.w_hitch,
                c.w_ax,
                c.w_ddelta,
            ],
            dtype=np.float64,
        )

    def reset(self) -> None:
        self._prev_controls = None

    def plan(self, world: TruckWorldState) -> TruckMPCPlan:
        N = self.config.horizon
        V = len(world.vehicles)
        U = len(world.vrus)
        B = len(world.road_boundaries)

        ego_x0 = np.ascontiguousarray(world.ego.as_array(), dtype=np.float64)
        ref_xy = np.ascontiguousarray(world.ref_path.reshape(-1, 2), dtype=np.float64)
        vehs_arr = _pack_vehicles(world.vehicles)
        vrus_arr = _pack_vrus(world.vrus)
        bnds_arr = _pack_boundaries(world.road_boundaries)

        out_u = np.zeros((N, 2), dtype=np.float64)
        out_x = np.zeros((N + 1, 8), dtype=np.float64)
        out_v = np.zeros((max(1, V), N + 1, 4), dtype=np.float64)
        out_u_vru = np.zeros((max(1, U), N + 1, 4), dtype=np.float64)
        out_stats = np.zeros(16, dtype=np.float64)

        prev_ptr = (
            self._prev_controls.ctypes.data_as(_C_DBL_PTR)
            if self._prev_controls is not None
            else None
        )

        self._lib.sicnav_solve_truck_bilevel_mpc(
            ego_x0.ctypes.data_as(_C_DBL_PTR),
            ref_xy.ctypes.data_as(_C_DBL_PTR),
            ref_xy.shape[0],
            float(world.target_speed),
            V,
            vehs_arr.ctypes.data_as(_C_DBL_PTR) if V > 0 else None,
            U,
            vrus_arr.ctypes.data_as(_C_DBL_PTR) if U > 0 else None,
            B,
            bnds_arr.ctypes.data_as(_C_DBL_PTR) if B > 0 else None,
            prev_ptr,
            self._cfg_ints.ctypes.data_as(_C_INT_PTR),
            self._cfg_doubles.ctypes.data_as(_C_DBL_PTR),
            out_u.ctypes.data_as(_C_DBL_PTR),
            out_x.ctypes.data_as(_C_DBL_PTR),
            out_v.ctypes.data_as(_C_DBL_PTR) if V > 0 else None,
            out_u_vru.ctypes.data_as(_C_DBL_PTR) if U > 0 else None,
            out_stats.ctypes.data_as(_C_DBL_PTR),
        )

        self._prev_controls = np.ascontiguousarray(out_u.copy(), dtype=np.float64)
        self.last_used_sparse_backend = bool(int(round(out_stats[13])) != 0)
        self.last_qp_solve_time_ms = float(out_stats[14])
        ctrls = tuple(TractorTrailerControl(ax=float(out_u[k, 0]), d_delta=float(out_u[k, 1])) for k in range(N))
        ego_traj = tuple(TractorTrailerState.from_array(out_x[k]) for k in range(N + 1))

        # Rebuild predicted vehicle / VRU state tuples for unified TruckMPCPlan output
        pred_vehs = tuple(
            tuple(
                world.vehicles[j].with_step(out_v[j, k, 0], out_v[j, k, 1], out_v[j, k, 2], out_v[j, k, 3])
                for j in range(V)
            )
            for k in range(N + 1)
        )
        pred_vrus = tuple(
            tuple(
                world.vrus[i].with_pos_vel(out_u_vru[i, k, 0:2], out_u_vru[i, k, 2:4])
                for i in range(U)
            )
            for k in range(N + 1)
        )

        audit = TruckSafetyAudit(
            passed=bool(
                out_stats[4] >= 0.35
                and out_stats[5] >= 0.35
                and out_stats[6] >= 0.05
                and out_stats[7] <= self.config.truck_params.max_hitch_angle + 1e-3
                and out_stats[8] <= self.config.truck_params.max_lat_accel + 0.15
            ),
            min_vehicle_clearance_m=float(out_stats[4]),
            min_vru_clearance_m=float(out_stats[5]),
            min_boundary_clearance_m=float(out_stats[6]),
            max_hitch_angle_rad=float(out_stats[7]),
            max_lat_accel_mps2=float(out_stats[8]),
            max_offtracking_m=float(out_stats[9]),
            action_modified=bool(int(round(out_stats[11])) != 0),
            fallback_triggered=bool(int(round(out_stats[12])) != 0),
        )
        return TruckMPCPlan(
            first_control=ctrls[0],
            controls=ctrls,
            ego_trajectory=ego_traj,
            predicted_vehicles=pred_vehs,
            predicted_vrus=pred_vrus,
            safety_audit=audit,
            solve_time_ms=float(out_stats[3]),
            selected_cost=float(out_stats[10]),
        )
