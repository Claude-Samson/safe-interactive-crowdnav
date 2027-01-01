"""Python ctypes wrapper for the C++17 native Bilevel Interactive MPC kernel."""

from __future__ import annotations

import ctypes
import os
from typing import Optional, Sequence, Tuple

import numpy as np

from sicnav_core.audit.kkt_safety_audit import HardSafetyAuditor
from sicnav_core.cpp.build import LIB_FILE, build_shared_lib
from sicnav_core.solvers.structured_sqp_mpc import StructuredSQPConfig
from sicnav_core.types import (
    AgentState,
    EgoControl,
    EgoState,
    KKTResiduals,
    MPCPlan,
    SolverDiagnostics,
    SolverStatus,
    StaticObstacle,
    UpperSolverMode,
    WorldState,
)

_C_DBL_PTR = ctypes.POINTER(ctypes.c_double)
_C_INT_PTR = ctypes.POINTER(ctypes.c_int)
_LIB_CACHE: Optional[ctypes.CDLL] = None


def _load_cpp_lib(auto_build: bool = True) -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    lib_path = LIB_FILE
    if not os.path.exists(lib_path):
        if auto_build:
            lib_path = build_shared_lib(force=False)
        else:
            raise FileNotFoundError(f"Native library not built: {lib_path}")
    lib = ctypes.CDLL(lib_path)

    lib.sicnav_solve_lower_orca_qp.argtypes = [
        ctypes.c_int,     # agent_idx
        ctypes.c_int,     # num_agents
        _C_DBL_PTR,       # agents_flat
        ctypes.c_double,  # ego_px
        ctypes.c_double,  # ego_py
        ctypes.c_double,  # ego_vx
        ctypes.c_double,  # ego_vy
        ctypes.c_double,  # ego_rad
        ctypes.c_int,     # num_static_obs
        _C_DBL_PTR,       # static_obs_flat
        ctypes.c_double,  # dt
        ctypes.c_int,     # polygon_sides
        ctypes.c_double,  # rho_orca_slack
        ctypes.c_double,  # time_horizon
        ctypes.c_double,  # time_horizon_obst
        ctypes.c_int,     # compute_sens
        _C_DBL_PTR,       # out_vel (3)
        _C_DBL_PTR,       # out_kkt (4)
        _C_DBL_PTR,       # out_dv_dego (8)
        _C_DBL_PTR,       # out_dv_dself (8)
    ]
    lib.sicnav_solve_lower_orca_qp.restype = ctypes.c_int

    lib.sicnav_solve_bilevel_mpc.argtypes = [
        _C_DBL_PTR,       # ego_x0 (4)
        ctypes.c_double,  # ego_radius
        _C_DBL_PTR,       # ego_goal (2)
        ctypes.c_int,     # num_agents
        _C_DBL_PTR,       # agents_flat (M*9)
        ctypes.c_int,     # num_static_obs
        _C_DBL_PTR,       # static_obs_flat (S*4)
        _C_DBL_PTR,       # prev_controls (N*2 or NULL)
        _C_INT_PTR,       # cfg_ints (6)
        _C_DBL_PTR,       # cfg_doubles (28)
        _C_DBL_PTR,       # out_controls (N*2)
        _C_DBL_PTR,       # out_ego_traj ((N+1)*4)
        _C_DBL_PTR,       # out_agent_trajs (M*(N+1)*4)
        _C_DBL_PTR,       # out_stats (16)
    ]
    lib.sicnav_solve_bilevel_mpc.restype = ctypes.c_int

    _LIB_CACHE = lib
    return lib


def _pack_agents(agents: Sequence[AgentState]) -> np.ndarray:
    arr = np.empty((len(agents), 9), dtype=np.float64)
    for i, a in enumerate(agents):
        arr[i] = (a.x, a.y, a.vx, a.vy, a.gx, a.gy, a.radius, a.v_max, a.safety_space)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _pack_static_obs(obs: Sequence[StaticObstacle]) -> np.ndarray:
    arr = np.empty((len(obs), 4), dtype=np.float64)
    for i, o in enumerate(obs):
        arr[i] = (o.p1[0], o.p1[1], o.p2[0], o.p2[1])
    return np.ascontiguousarray(arr, dtype=np.float64)


def _map_status(code: int) -> SolverStatus:
    return {
        0: SolverStatus.OPTIMAL,
        1: SolverStatus.MAX_ITER,
        2: SolverStatus.INFEASIBLE,
        3: SolverStatus.NUMERICAL_ERROR,
        5: SolverStatus.FALLBACK,
    }.get(code, SolverStatus.ACCEPTABLE)


def cpp_solve_lower_orca_qp(
    agent_idx: int,
    agents: Sequence[AgentState],
    ego: EgoState,
    static_obstacles: Sequence[StaticObstacle],
    dt: float = 0.25,
    polygon_sides: int = 16,
    rho_orca_slack: float = 100.0,
    time_horizon: float = 2.5,
    time_horizon_obst: float = 1.5,
    compute_sens: bool = True,
) -> Tuple[np.ndarray, KKTResiduals, np.ndarray, np.ndarray, SolverStatus]:
    """Call native C++17 lower-level ORCA QP + KKT implicit diff directly."""
    lib = _load_cpp_lib()
    ag_arr = _pack_agents(agents)
    obs_arr = _pack_static_obs(static_obstacles)

    out_vel = np.zeros(3, dtype=np.float64)
    out_kkt = np.zeros(4, dtype=np.float64)
    out_dv_ego = np.zeros(8, dtype=np.float64)
    out_dv_self = np.zeros(8, dtype=np.float64)

    st = lib.sicnav_solve_lower_orca_qp(
        int(agent_idx),
        len(agents),
        ag_arr.ctypes.data_as(_C_DBL_PTR),
        float(ego.x),
        float(ego.y),
        float(ego.vel[0]),
        float(ego.vel[1]),
        float(ego.radius),
        len(static_obstacles),
        obs_arr.ctypes.data_as(_C_DBL_PTR) if len(static_obstacles) > 0 else None,
        float(dt),
        int(polygon_sides),
        float(rho_orca_slack),
        float(time_horizon),
        float(time_horizon_obst),
        1 if compute_sens else 0,
        out_vel.ctypes.data_as(_C_DBL_PTR),
        out_kkt.ctypes.data_as(_C_DBL_PTR),
        out_dv_ego.ctypes.data_as(_C_DBL_PTR),
        out_dv_self.ctypes.data_as(_C_DBL_PTR),
    )
    kkt = KKTResiduals(
        primal_inf=float(out_kkt[0]),
        dual_inf=float(out_kkt[1]),
        stationarity_inf=float(out_kkt[2]),
        complementarity_inf=float(out_kkt[3]),
    )
    return (
        out_vel,
        kkt,
        out_dv_ego.reshape(2, 4),
        out_dv_self.reshape(2, 4),
        _map_status(int(st)),
    )


class CppBilevelInteractiveMPC:
    """Native C++17 accelerated Structured SQP / SQP-RTI Interactive MPC (sub-ms latency)."""

    def __init__(self, config: Optional[StructuredSQPConfig] = None) -> None:
        self.config = config or StructuredSQPConfig(upper_mode=UpperSolverMode.SQP_RTI)
        self._lib = _load_cpp_lib()
        self.safety_auditor = HardSafetyAuditor(
            v_max=self.config.v_max,
            v_min=self.config.v_min,
            omega_max=self.config.omega_max,
            max_acc=self.config.max_acc,
            max_dcc=self.config.max_dcc,
        )
        self._prev_controls: Optional[np.ndarray] = None

        c = self.config
        lc = c.lower_config
        self._cfg_ints = np.ascontiguousarray(
            [
                c.horizon,
                1 if c.upper_mode == UpperSolverMode.SQP_RTI else 0,
                1 if c.interaction_mode == "bilevel_orca" else 0,
                lc.polygon_sides,
                c.max_sqp_iters,
                1 if c.enable_safety_fallback else 0,
            ],
            dtype=np.int32,
        )
        self._cfg_doubles = np.ascontiguousarray(
            [
                c.dt,
                lc.rho_orca_slack,
                lc.time_horizon,
                lc.time_horizon_obst,
                c.pref_speed,
                c.v_max,
                c.v_min,
                c.omega_max,
                c.max_acc,
                c.max_dcc,
                c.collision_buffer,
                c.static_obs_buffer,
                c.q_pos,
                c.q_theta,
                c.q_v,
                c.r_v,
                c.r_omega,
                c.w_dv,
                c.w_domega,
                c.term_q_pos,
                c.term_q_theta,
                c.step_tol,
                c.reg_init,
                c.trust_step_v,
                c.trust_step_omega,
                c.slack_l1_weight,
                c.slack_l2_weight,
                c.merit_weight,
            ],
            dtype=np.float64,
        )

    def reset(self) -> None:
        self._prev_controls = None

    def plan(self, world: WorldState) -> MPCPlan:
        N = self.config.horizon
        M = world.num_agents
        ego_x0 = np.ascontiguousarray(world.ego.as_array(), dtype=np.float64)
        ego_goal = np.ascontiguousarray(world.ego_goal, dtype=np.float64)
        ag_arr = _pack_agents(world.agents)
        obs_arr = _pack_static_obs(world.static_obstacles)

        out_u = np.zeros((N, 2), dtype=np.float64)
        out_x = np.zeros((N + 1, 4), dtype=np.float64)
        out_ag = np.zeros((M, N + 1, 4), dtype=np.float64)
        out_stats = np.zeros(16, dtype=np.float64)

        prev_ptr = (
            self._prev_controls.ctypes.data_as(_C_DBL_PTR)
            if self._prev_controls is not None
            else None
        )

        st_code = self._lib.sicnav_solve_bilevel_mpc(
            ego_x0.ctypes.data_as(_C_DBL_PTR),
            float(world.ego.radius),
            ego_goal.ctypes.data_as(_C_DBL_PTR),
            M,
            ag_arr.ctypes.data_as(_C_DBL_PTR) if M > 0 else None,
            len(world.static_obstacles),
            obs_arr.ctypes.data_as(_C_DBL_PTR) if len(world.static_obstacles) > 0 else None,
            prev_ptr,
            self._cfg_ints.ctypes.data_as(_C_INT_PTR),
            self._cfg_doubles.ctypes.data_as(_C_DBL_PTR),
            out_u.ctypes.data_as(_C_DBL_PTR),
            out_x.ctypes.data_as(_C_DBL_PTR),
            out_ag.ctypes.data_as(_C_DBL_PTR) if M > 0 else None,
            out_stats.ctypes.data_as(_C_DBL_PTR),
        )

        self._prev_controls = np.ascontiguousarray(out_u.copy(), dtype=np.float64)
        worst_kkt = KKTResiduals(
            primal_inf=float(out_stats[9]),
            dual_inf=float(out_stats[10]),
            stationarity_inf=float(out_stats[11]),
            complementarity_inf=float(out_stats[12]),
        )
        fb_triggered = bool(int(round(out_stats[14])) != 0)
        diag = SolverDiagnostics(
            status=_map_status(int(st_code)),
            solve_time_ms=float(out_stats[3]),
            sqp_iters=int(round(out_stats[1])),
            qp_iters_total=int(round(out_stats[2])),
            lower_solve_time_ms=float(out_stats[4]),
            sensitivity_time_ms=float(out_stats[5]),
            upper_qp_time_ms=float(out_stats[6]),
            upper_primal_res=float(out_stats[7]),
            upper_dual_res=float(out_stats[8]),
            worst_lower_kkt=worst_kkt,
            fallback_triggered=fb_triggered,
            fallback_reason="cpp_hard_safety_fallback" if fb_triggered else "",
        )
        safety = self.safety_auditor.audit(
            ego_trajectory=out_x,
            ego_controls=out_u,
            agent_trajectories=out_ag,
            world=world,
            dt=self.config.dt,
            slack_used_max=float(out_stats[13]),
        )
        return MPCPlan(
            ego_controls=out_u,
            ego_trajectory=out_x,
            agent_trajectories=out_ag,
            first_control=EgoControl(v=float(out_u[0, 0]), omega=float(out_u[0, 1])),
            diagnostics=diag,
            safety_audit=safety,
        )
