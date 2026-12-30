"""Abstract interfaces decoupling prediction, behavior response, solvers, and safety."""

from __future__ import annotations

from typing import Dict, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from sicnav_core.types import (
    AgentState,
    EgoState,
    MPCPlan,
    PredictionOutput,
    ResponseSolution,
    SafetyAuditResult,
    StaticObstacle,
    WorldState,
)


@runtime_checkable
class PredictionProvider(Protocol):
    """Provides multi-modal future trajectory hypotheses for agents."""

    def predict(
        self,
        world: WorldState,
        horizon: int,
        dt: float,
    ) -> Dict[int, PredictionOutput]:
        ...


@runtime_checkable
class ResponseSolver(Protocol):
    """Solves the lower-level convex response optimization for one agent."""

    def solve_agent(
        self,
        agent: AgentState,
        other_agents: Sequence[AgentState],
        ego: EgoState,
        static_obstacles: Sequence[StaticObstacle],
        dt: float,
    ) -> ResponseSolution:
        ...


@runtime_checkable
class BehaviorResponseModel(Protocol):
    """Computes coupled agent responses and optional sensitivities along an Ego rollout."""

    def rollout_responses(
        self,
        world: WorldState,
        ego_trajectory: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, Tuple[Tuple[ResponseSolution, ...], ...]]:
        """Return agent trajectories (M, N+1, 4) and per-stage ResponseSolutions."""
        ...


@runtime_checkable
class SafetyAuditor(Protocol):
    """Independently verifies hard collision and kinodynamic safety constraints."""

    def audit(
        self,
        ego_trajectory: np.ndarray,
        ego_controls: np.ndarray,
        agent_trajectories: np.ndarray,
        world: WorldState,
        dt: float,
        slack_used_max: float = 0.0,
    ) -> SafetyAuditResult:
        ...


@runtime_checkable
class InteractiveMPC(Protocol):
    """Upper-level bilevel interactive MPC planner."""

    def plan(self, world: WorldState) -> MPCPlan:
        ...

    def reset(self) -> None:
        ...
