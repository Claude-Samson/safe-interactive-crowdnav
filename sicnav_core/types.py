"""Core strongly-typed data structures for SICNav bilevel interactive planning."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Tuple

import numpy as np


class AgentType(str, Enum):
    PEDESTRIAN = "pedestrian"
    CYCLIST = "cyclist"
    PASSENGER_VEHICLE = "passenger_vehicle"
    HEAVY_TRUCK = "heavy_truck"


class SolverStatus(str, Enum):
    OPTIMAL = "optimal"
    ACCEPTABLE = "acceptable"
    MAX_ITER = "max_iter"
    INFEASIBLE = "infeasible"
    NUMERICAL_ERROR = "numerical_error"
    FALLBACK = "fallback"


class LowerLevelMode(str, Enum):
    QP_POLYGON = "qp_polygon"
    SOCP_EXACT = "socp_exact"


class UpperSolverMode(str, Enum):
    SQP = "sqp"
    SQP_RTI = "sqp_rti"


@dataclass(frozen=True)
class EgoState:
    """Unicycle / kinematic ego state compatible with CrowdSimPlus & SICNav."""

    x: float
    y: float
    theta: float
    v: float
    omega: float = 0.0
    radius: float = 0.25

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)

    @property
    def vel(self) -> np.ndarray:
        return np.array(
            [self.v * np.cos(self.theta), self.v * np.sin(self.theta)],
            dtype=np.float64,
        )

    def as_array(self) -> np.ndarray:
        """Return [x, y, theta, v]."""
        return np.array([self.x, self.y, self.theta, self.v], dtype=np.float64)

    @classmethod
    def from_array(
        cls,
        arr: np.ndarray,
        omega: float = 0.0,
        radius: float = 0.25,
    ) -> "EgoState":
        return cls(
            x=float(arr[0]),
            y=float(arr[1]),
            theta=float(arr[2]),
            v=float(arr[3]),
            omega=float(omega),
            radius=float(radius),
        )


@dataclass(frozen=True)
class EgoControl:
    """Ego control command: linear speed v and angular velocity omega."""

    v: float
    omega: float

    def as_array(self) -> np.ndarray:
        return np.array([self.v, self.omega], dtype=np.float64)


@dataclass(frozen=True)
class AgentState:
    """Unified state for any surrounding traffic participant."""

    agent_id: int
    x: float
    y: float
    vx: float
    vy: float
    gx: float
    gy: float
    radius: float = 0.30
    v_pref: float = 1.5
    v_max: float = 1.5
    max_acc: float = 2.0
    safety_space: float = 0.01
    agent_type: AgentType = AgentType.PEDESTRIAN

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)

    @property
    def vel(self) -> np.ndarray:
        return np.array([self.vx, self.vy], dtype=np.float64)

    @property
    def goal(self) -> np.ndarray:
        return np.array([self.gx, self.gy], dtype=np.float64)

    @property
    def effective_radius(self) -> float:
        return self.radius + self.safety_space

    def as_pos_vel_goal(self) -> np.ndarray:
        return np.array(
            [self.x, self.y, self.vx, self.vy, self.gx, self.gy],
            dtype=np.float64,
        )

    def with_pos_vel(self, pos: np.ndarray, vel: np.ndarray) -> "AgentState":
        return AgentState(
            agent_id=self.agent_id,
            x=float(pos[0]),
            y=float(pos[1]),
            vx=float(vel[0]),
            vy=float(vel[1]),
            gx=self.gx,
            gy=self.gy,
            radius=self.radius,
            v_pref=self.v_pref,
            v_max=self.v_max,
            max_acc=self.max_acc,
            safety_space=self.safety_space,
            agent_type=self.agent_type,
        )


@dataclass(frozen=True)
class StaticObstacle:
    """2D line segment static obstacle (p1 -> p2)."""

    p1: np.ndarray
    p2: np.ndarray

    def __post_init__(self) -> None:
        p1 = np.asarray(self.p1, dtype=np.float64).reshape(2)
        p2 = np.asarray(self.p2, dtype=np.float64).reshape(2)
        object.__setattr__(self, "p1", p1)
        object.__setattr__(self, "p2", p2)


@dataclass(frozen=True)
class WorldState:
    """Snapshot of the ego vehicle, agents, and static obstacles at time t."""

    ego: EgoState
    ego_goal: np.ndarray
    agents: Tuple[AgentState, ...]
    static_obstacles: Tuple[StaticObstacle, ...] = ()
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        goal = np.asarray(self.ego_goal, dtype=np.float64).reshape(2)
        object.__setattr__(self, "ego_goal", goal)
        object.__setattr__(self, "agents", tuple(self.agents))
        object.__setattr__(self, "static_obstacles", tuple(self.static_obstacles))

    @property
    def num_agents(self) -> int:
        return len(self.agents)


@dataclass(frozen=True)
class PredictionOutput:
    """Multi-modal trajectory prediction for a single agent (Phase 3 ready)."""

    agent_id: int
    trajectories: np.ndarray  # shape: (K_modes, H, 2)
    weights: np.ndarray  # shape: (K_modes,), sums to 1
    covariances: Optional[np.ndarray] = None  # optional (K_modes, H, 2, 2)


@dataclass(frozen=True)
class KKTResiduals:
    """All four KKT optimality residuals (infinity norm)."""

    primal_inf: float
    dual_inf: float
    stationarity_inf: float
    complementarity_inf: float

    @property
    def max_residual(self) -> float:
        return float(
            max(
                self.primal_inf,
                self.dual_inf,
                self.stationarity_inf,
                self.complementarity_inf,
            )
        )

    def is_within(self, tol: float = 1e-4) -> bool:
        return self.max_residual <= tol

    def to_dict(self) -> Dict[str, float]:
        return {
            "primal_inf": float(self.primal_inf),
            "dual_inf": float(self.dual_inf),
            "stationarity_inf": float(self.stationarity_inf),
            "complementarity_inf": float(self.complementarity_inf),
            "max_residual": self.max_residual,
        }

    @classmethod
    def zero(cls) -> "KKTResiduals":
        return cls(0.0, 0.0, 0.0, 0.0)

    @classmethod
    def componentwise_max(cls, items: Tuple["KKTResiduals", ...]) -> "KKTResiduals":
        if not items:
            return cls.zero()
        return cls(
            primal_inf=max(r.primal_inf for r in items),
            dual_inf=max(r.dual_inf for r in items),
            stationarity_inf=max(r.stationarity_inf for r in items),
            complementarity_inf=max(r.complementarity_inf for r in items),
        )


@dataclass(frozen=True)
class ResponseSolution:
    """Auditable primal-dual solution of a lower-level agent response optimization."""

    agent_id: int
    velocity: np.ndarray  # (2,)
    slack_orca: float
    slack_acc: float
    primal: np.ndarray
    dual: np.ndarray
    constraints_val: np.ndarray  # g(z*) <= 0
    constraint_names: Tuple[str, ...]
    active_mask: np.ndarray
    kkt: KKTResiduals
    status: SolverStatus
    solve_time_ms: float
    degenerate: bool = False


@dataclass(frozen=True)
class SafetyAuditResult:
    """Independent hard safety verification result, decoupled from solver status."""

    passed: bool
    min_agent_clearance: float
    min_obstacle_clearance: float
    max_speed_violation: float
    max_omega_violation: float
    max_accel_violation: float
    slack_used_max: float
    violated_items: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "min_agent_clearance": float(self.min_agent_clearance),
            "min_obstacle_clearance": float(self.min_obstacle_clearance),
            "max_speed_violation": float(self.max_speed_violation),
            "max_omega_violation": float(self.max_omega_violation),
            "max_accel_violation": float(self.max_accel_violation),
            "slack_used_max": float(self.slack_used_max),
            "violated_items": list(self.violated_items),
        }


@dataclass(frozen=True)
class SolverDiagnostics:
    """Detailed numerical and timing diagnostics for an upper-level MPC solve."""

    status: SolverStatus
    solve_time_ms: float
    sqp_iters: int
    qp_iters_total: int
    lower_solve_time_ms: float
    sensitivity_time_ms: float
    upper_qp_time_ms: float
    upper_primal_res: float
    upper_dual_res: float
    worst_lower_kkt: KKTResiduals = field(default_factory=KKTResiduals.zero)
    fallback_triggered: bool = False
    fallback_reason: str = ""


@dataclass(frozen=True)
class MPCPlan:
    """Output of an interactive MPC solve cycle."""

    ego_controls: np.ndarray  # (N, 2)
    ego_trajectory: np.ndarray  # (N + 1, 4)
    agent_trajectories: np.ndarray  # (M, N + 1, 4) -> [x, y, vx, vy]
    first_control: EgoControl
    diagnostics: SolverDiagnostics
    safety_audit: SafetyAuditResult
