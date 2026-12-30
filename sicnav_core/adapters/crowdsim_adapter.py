"""Read-only adapter for CrowdSimPlus plus deterministic standalone scenario runner.

Does NOT modify any upstream crowd_sim_plus code. Provides:
1. `world_state_from_crowdsim`: converts upstream CrowdSimPlus JointState -> WorldState.
2. `build_standard_scenarios`: reproducible benchmark scenarios (head-on, crossing,
   narrow corridor with static walls, multi-human circle, scaling N=1..6).
3. `StandaloneCrowdSim`: closed-loop simulator driving humans with convex ORCA or CVMM
   so every planner (CVMM, Bilevel-QP-SQP, Bilevel-QP-RTI, Bilevel-SOCP-SQP) can be
   evaluated identically with zero legacy gym/rvo2 friction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sicnav_core.audit.kkt_safety_audit import point_to_segment_distance
from sicnav_core.types import (
    AgentState,
    AgentType,
    EgoControl,
    EgoState,
    StaticObstacle,
    WorldState,
)


def world_state_from_crowdsim(
    joint_state: Any,
    timestamp: float = 0.0,
    default_v_max: float = 1.5,
    safety_space: float = 0.01,
) -> WorldState:
    """Convert an upstream CrowdSimPlus JointState/FullyObservableJointState to WorldState."""
    rob = joint_state.self_state
    theta = float(getattr(rob, "theta", np.arctan2(rob.vy, rob.vx)))
    v = float(np.hypot(rob.vx, rob.vy))
    ego = EgoState(
        x=float(rob.px),
        y=float(rob.py),
        theta=theta,
        v=v,
        omega=0.0,
        radius=float(rob.radius),
    )
    ego_goal = np.array([float(rob.gx), float(rob.gy)], dtype=np.float64)

    agents: List[AgentState] = []
    for idx, h in enumerate(joint_state.human_states):
        gx = float(getattr(h, "gx", h.px + 3.0 * h.vx))
        gy = float(getattr(h, "gy", h.py + 3.0 * h.vy))
        v_pref = float(getattr(h, "v_pref", default_v_max))
        agents.append(
            AgentState(
                agent_id=idx,
                x=float(h.px),
                y=float(h.py),
                vx=float(h.vx),
                vy=float(h.vy),
                gx=gx,
                gy=gy,
                radius=float(h.radius),
                v_pref=v_pref,
                v_max=v_pref,
                safety_space=safety_space,
                agent_type=AgentType.PEDESTRIAN,
            )
        )

    static_obs: List[StaticObstacle] = []
    raw_obs = getattr(joint_state, "static_obs", None) or []
    for seg in raw_obs:
        static_obs.append(StaticObstacle(p1=np.asarray(seg[0], dtype=np.float64), p2=np.asarray(seg[1], dtype=np.float64)))

    return WorldState(
        ego=ego,
        ego_goal=ego_goal,
        agents=tuple(agents),
        static_obstacles=tuple(static_obs),
        timestamp=timestamp,
    )


@dataclass(frozen=True)
class ScenarioSpec:
    """Reproducible benchmark scenario definition."""

    name: str
    description: str
    initial_world: WorldState
    dt: float = 0.25
    max_steps: int = 80
    goal_tolerance: float = 0.30


def build_standard_scenarios() -> Dict[str, ScenarioSpec]:
    """Build deterministic Phase 0-2 closed-loop interaction scenarios."""
    scenarios: Dict[str, ScenarioSpec] = {}

    # 1. Head-on passing (1 human walking straight toward ego)
    scenarios["head_on_1"] = ScenarioSpec(
        name="head_on_1",
        description="Single pedestrian walking head-on toward ego in open space",
        initial_world=WorldState(
            ego=EgoState(x=-3.0, y=0.0, theta=0.0, v=0.5, radius=0.25),
            ego_goal=np.array([3.0, 0.0]),
            agents=(
                AgentState(
                    agent_id=0,
                    x=3.0,
                    y=0.05,
                    vx=-0.9,
                    vy=0.0,
                    gx=-3.0,
                    gy=0.05,
                    radius=0.30,
                    v_pref=1.0,
                    v_max=1.2,
                ),
            ),
        ),
    )

    # 2. Perpendicular crossing (2 pedestrians crossing ego path)
    scenarios["crossing_2"] = ScenarioSpec(
        name="crossing_2",
        description="Two pedestrians crossing perpendicularly across ego path",
        initial_world=WorldState(
            ego=EgoState(x=-3.0, y=0.0, theta=0.0, v=0.5, radius=0.25),
            ego_goal=np.array([3.0, 0.0]),
            agents=(
                AgentState(
                    agent_id=0,
                    x=0.2,
                    y=-2.5,
                    vx=0.0,
                    vy=0.9,
                    gx=0.2,
                    gy=2.5,
                    radius=0.30,
                    v_pref=1.0,
                    v_max=1.2,
                ),
                AgentState(
                    agent_id=1,
                    x=1.2,
                    y=2.6,
                    vx=0.0,
                    vy=-0.85,
                    gx=1.2,
                    gy=-2.6,
                    radius=0.30,
                    v_pref=1.0,
                    v_max=1.2,
                ),
            ),
        ),
    )

    # 3. Narrow corridor with static walls and 3 oncoming/crossing humans
    walls = (
        StaticObstacle(p1=np.array([-4.0, 1.4]), p2=np.array([4.0, 1.4])),
        StaticObstacle(p1=np.array([4.0, -1.4]), p2=np.array([-4.0, -1.4])),
    )
    scenarios["narrow_corridor_3"] = ScenarioSpec(
        name="narrow_corridor_3",
        description="Narrow hallway (width 2.8m) with static walls and 3 pedestrians",
        initial_world=WorldState(
            ego=EgoState(x=-3.2, y=0.0, theta=0.0, v=0.4, radius=0.25),
            ego_goal=np.array([3.2, 0.0]),
            agents=(
                AgentState(
                    agent_id=0,
                    x=2.0,
                    y=0.25,
                    vx=-0.8,
                    vy=0.0,
                    gx=-3.2,
                    gy=0.25,
                    radius=0.25,
                    v_pref=0.9,
                    v_max=1.2,
                ),
                AgentState(
                    agent_id=1,
                    x=0.6,
                    y=-0.45,
                    vx=-0.7,
                    vy=0.0,
                    gx=-3.2,
                    gy=-0.45,
                    radius=0.25,
                    v_pref=0.85,
                    v_max=1.2,
                ),
                AgentState(
                    agent_id=2,
                    x=3.0,
                    y=-0.1,
                    vx=-0.75,
                    vy=0.0,
                    gx=-3.2,
                    gy=-0.1,
                    radius=0.25,
                    v_pref=0.85,
                    v_max=1.2,
                ),
            ),
            static_obstacles=walls,
        ),
        max_steps=90,
    )

    # 4. Multi-human circle crossing (N = 4, 6 for scalability tests)
    for n_hums in (4, 6):
        radius_ring = 3.2
        agents: List[AgentState] = []
        for idx in range(n_hums):
            ang = 2.0 * np.pi * (idx + 0.5) / n_hums + 0.15
            px = radius_ring * np.cos(ang)
            py = radius_ring * np.sin(ang)
            gx = -px
            gy = -py
            speed = 0.85
            vx = -speed * np.cos(ang)
            vy = -speed * np.sin(ang)
            agents.append(
                AgentState(
                    agent_id=idx,
                    x=float(px),
                    y=float(py),
                    vx=float(vx),
                    vy=float(vy),
                    gx=float(gx),
                    gy=float(gy),
                    radius=0.25,
                    v_pref=0.9,
                    v_max=1.2,
                )
            )
        scenarios[f"circle_{n_hums}"] = ScenarioSpec(
            name=f"circle_{n_hums}",
            description=f"Circle crossing with {n_hums} interactive pedestrians",
            initial_world=WorldState(
                ego=EgoState(x=-3.2, y=0.0, theta=0.0, v=0.4, radius=0.25),
                ego_goal=np.array([3.2, 0.0]),
                agents=tuple(agents),
            ),
            max_steps=95,
        )

    return scenarios


@dataclass
class StepOutcome:
    world: WorldState
    done: bool
    reached_goal: bool
    agent_collision: bool
    wall_collision: bool
    min_agent_clearance: float
    min_wall_clearance: float


class StandaloneCrowdSim:
    """Deterministic closed-loop crowd simulator decoupled from legacy gym/rvo2."""

    def __init__(
        self,
        scenario: ScenarioSpec,
        human_step_fn: Callable[[WorldState, float], Tuple[AgentState, ...]],
    ) -> None:
        self.scenario = scenario
        self.human_step_fn = human_step_fn
        self.world = scenario.initial_world
        self.step_count = 0

    def reset(self) -> WorldState:
        self.world = self.scenario.initial_world
        self.step_count = 0
        return self.world

    def step(self, control: EgoControl) -> StepOutcome:
        dt = self.scenario.dt
        ego = self.world.ego

        # 1. Compute human responses simultaneously based on current world state
        next_agents = self.human_step_fn(self.world, dt)

        # 2. Advance ego unicycle dynamics (matching upstream MPCEnv.gen_kin_model)
        next_theta = ego.theta + dt * control.omega
        next_x = ego.x + dt * control.v * np.cos(next_theta)
        next_y = ego.y + dt * control.v * np.sin(next_theta)
        next_ego = EgoState(
            x=float(next_x),
            y=float(next_y),
            theta=float(next_theta),
            v=float(control.v),
            omega=float(control.omega),
            radius=ego.radius,
        )

        self.step_count += 1
        self.world = WorldState(
            ego=next_ego,
            ego_goal=self.world.ego_goal,
            agents=next_agents,
            static_obstacles=self.world.static_obstacles,
            timestamp=self.step_count * dt,
        )

        # 3. Evaluate collision & goal status
        min_ag_clear = float("inf")
        for ag in next_agents:
            d = float(np.linalg.norm(next_ego.pos - ag.pos)) - (next_ego.radius + ag.radius)
            min_ag_clear = min(min_ag_clear, d)

        min_wall_clear = float("inf")
        for obs in self.world.static_obstacles:
            d = point_to_segment_distance(next_ego.pos, obs.p1, obs.p2) - next_ego.radius
            min_wall_clear = min(min_wall_clear, d)

        ag_coll = min_ag_clear < 0.0
        wall_coll = min_wall_clear < 0.0
        reached = float(np.linalg.norm(next_ego.pos - self.world.ego_goal)) <= self.scenario.goal_tolerance
        timeout = self.step_count >= self.scenario.max_steps
        done = reached or ag_coll or wall_coll or timeout

        return StepOutcome(
            world=self.world,
            done=done,
            reached_goal=reached and not ag_coll and not wall_coll,
            agent_collision=ag_coll,
            wall_collision=wall_coll,
            min_agent_clearance=min_ag_clear,
            min_wall_clearance=min_wall_clear,
        )
