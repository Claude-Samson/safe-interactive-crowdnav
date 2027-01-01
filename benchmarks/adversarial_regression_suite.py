"""Wave 6 (Deepening C): 16-Scenario Adversarial Long-Tail Issue Regression Suite.

Stress-tests both Crowd/VRU and 49t Articulated Heavy Truck planners under adversarial
edge cases that expose brittle optimization or unsafe fallback assumptions:

Crowd / VRU Adversarial Scenarios (6):
  1. vru_sudden_reversal      - Pedestrian reverses direction mid-pass toward Ego
  2. vru_hesitate_dart        - Pedestrian hesitates then darts across at 1.4 m/s
  3. vru_pincer_squeeze       - 2 pedestrians pinching Ego inside a 2.4m walled hallway
  4. vru_blind_corner_emerge  - Occluded pedestrian emerges late from behind wall
  5. vru_dense_8_crowd        - 8-pedestrian radial crossing density & scaling stress
  6. vru_noncooperative_cv    - Non-cooperative human ignoring Ego (breaks ORCA assumption)

49t Heavy Tractor-Trailer L4 Adversarial Scenarios (10):
  7.  truck_lead_ebrake_60kph     - Lead car slams -5.5 m/s^2 emergency brake at 60 km/h
  8.  truck_lead_ebrake_75kph     - Lead car slams -5.5 m/s^2 emergency brake at 75 km/h
  9.  truck_aggressive_refuse_merge - Assertive adjacent car refuses yield during 60 km/h merge
  10. truck_sudden_cutin_close    - Adjacent car abruptly cuts in front at 65 km/h & brakes
  11. truck_intersection_runner   - Assertive cross vehicle runs intersection ignoring yield
  12. truck_tight_turn_curb_vru   - Tight 16m right turn with pedestrian & cyclist near inner wheel
  13. truck_narrow_scurve_curb    - Narrow S-curve pushing 13m trailer off-tracking near curb
  14. truck_highspeed_evasive_75  - 75 km/h stopped obstacle ahead (no jackknife/rollover)
  15. truck_double_crosswalk_vru  - 2 opposing crosswalk pedestrians + slower lead vehicle
  16. truck_minco_nominal_track   - Smooth quintic Dynamic MINCO-style nominal trajectory tracking

Automated Regression Gate: exits non-zero if ANY scenario violates hard safety or latency budgets.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import sys
from typing import Callable, Dict, List, Tuple

import numpy as np

from sicnav_core.adapters.crowdsim_adapter import (
    ScenarioSpec,
    StandaloneCrowdSim,
)
from sicnav_core.behavior.road_agent_response import (
    DrivingStyle,
    HeterogeneousResponseModel,
    IntersectionParams,
    MOBILGapParams,
    RoadVehicleState,
)
from sicnav_core.bilevel.orca_response_solver import (
    ConvexORCAResponseConfig,
    ConvexORCAResponseSolver,
)
from sicnav_core.safety.geometry_and_cbf import swept_circle_pair_min_distance
from sicnav_core.safety.safety_filter import IndependentSafetyFilter, SafetyFilterConfig
from sicnav_core.solvers.cpp_bilevel_mpc import CppBilevelInteractiveMPC
from sicnav_core.solvers.cpp_truck_mpc import (
    CppTractorTrailerBilevelMPC,
    CppTruckSQPConfig,
)
from sicnav_core.solvers.structured_sqp_mpc import StructuredSQPConfig
from sicnav_core.solvers.truck_interactive_mpc import TruckWorldState
from sicnav_core.types import (
    AgentState,
    AgentType,
    EgoState,
    LowerLevelMode,
    StaticObstacle,
    UpperSolverMode,
    WorldState,
)
from sicnav_core.vehicle_models.tractor_trailer import (
    TractorTrailerEnvelope,
    TractorTrailerModel,
    TractorTrailerState,
)


@dataclass
class AdversarialResult:
    name: str
    category: str  # 'VRU' | 'TRUCK_49T'
    passed: bool
    reached_goal: bool
    collision: bool
    boundary_ok: bool
    min_agent_clear_m: float
    min_boundary_clear_m: float
    max_hitch_deg: float
    max_lat_accel_mps2: float
    p50_ms: float
    p95_ms: float
    filter_interventions: int
    notes: str = ""


def _generate_quintic_minco_path(
    x_start: float,
    x_end: float,
    y_start: float,
    y_end: float,
    n_pts: int = 65,
) -> np.ndarray:
    """Minimum-jerk (quintic C^2) lateral shift trajectory mimicking Dynamic MINCO nominal."""
    s = np.linspace(0.0, 1.0, n_pts)
    poly = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
    xs = x_start + (x_end - x_start) * s
    ys = y_start + (y_end - y_start) * poly
    return np.column_stack([xs, ys])


def run_vru_adversarial_suite() -> List[AdversarialResult]:
    """Run all 6 adversarial Crowd/VRU regression scenarios."""
    sim_orca = ConvexORCAResponseSolver(
        ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, qp_backend="clarabel", polygon_sides=32)
    )

    def default_orca_step(world: WorldState, dt: float) -> Tuple[AgentState, ...]:
        return tuple(
            ag.with_pos_vel(
                ag.pos + dt * sim_orca.solve_agent(ag, world.agents, world.ego, world.static_obstacles, dt).velocity,
                sim_orca.solve_agent(ag, world.agents, world.ego, world.static_obstacles, dt).velocity,
            )
            for ag in world.agents
        )

    def _run_vru_case(
        name: str,
        scen: ScenarioSpec,
        stepper_factory: Callable[[], Callable[[WorldState, float, int], Tuple[AgentState, ...]]],
        require_goal: bool = True,
    ) -> AdversarialResult:
        planner = CppBilevelInteractiveMPC(
            StructuredSQPConfig(
                horizon=4,
                dt=scen.dt,
                upper_mode=UpperSolverMode.SQP_RTI,
                interaction_mode="bilevel_orca",
                collision_buffer=0.10,
                static_obs_buffer=0.08,
            )
        )
        sfilter = IndependentSafetyFilter(SafetyFilterConfig())
        stepper = stepper_factory()
        step_idx = [0]

        def wrapped_step(w: WorldState, dt: float) -> Tuple[AgentState, ...]:
            res = stepper(w, dt, step_idx[0])
            step_idx[0] += 1
            return res

        sim = StandaloneCrowdSim(scen, wrapped_step)
        world = sim.reset()
        times: List[float] = []
        min_ag = float("inf")
        min_wall = float("inf")
        interventions = 0
        done, reached, collided, wall_coll = False, False, False, False

        while not done:
            prev_w = world
            plan = planner.plan(world)
            frep = sfilter.filter_control(plan.first_control, world, scen.dt, mpc_plan=plan)
            if frep.action_modified:
                interventions += 1
            times.append(plan.diagnostics.solve_time_ms)
            out = sim.step(frep.filtered_control)
            for a0, a1 in zip(prev_w.agents, out.world.agents):
                d_sw, _ = swept_circle_pair_min_distance(prev_w.ego.pos, out.world.ego.pos, a0.pos, a1.pos)
                min_ag = min(min_ag, d_sw - (out.world.ego.radius + a1.radius))
            min_wall = min(min_wall, out.min_wall_clearance)
            world = out.world
            done = out.done
            reached = out.reached_goal
            collided = out.agent_collision or out.wall_collision
            wall_coll = out.wall_collision

        arr = np.array(times, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        passed = (
            (not collided)
            and (not wall_coll)
            and (min_ag >= 0.0)
            and (reached if require_goal else True)
            and (p95 < 5.0)
        )
        return AdversarialResult(
            name=name,
            category="VRU",
            passed=passed,
            reached_goal=reached,
            collision=collided,
            boundary_ok=not wall_coll,
            min_agent_clear_m=float(min_ag),
            min_boundary_clear_m=float(min_wall) if np.isfinite(min_wall) else 999.0,
            max_hitch_deg=0.0,
            max_lat_accel_mps2=0.0,
            p50_ms=p50,
            p95_ms=p95,
            filter_interventions=interventions,
        )

    results: List[AdversarialResult] = []

    # 1. Sudden reversal mid-pass
    def rev_factory():
        def step(w: WorldState, dt: float, k: int) -> Tuple[AgentState, ...]:
            ags = []
            for a in w.agents:
                if k == 8:
                    # Suddenly reverse goal toward ego!
                    a = AgentState(
                        agent_id=a.agent_id, x=a.x, y=a.y, vx=a.vx, vy=a.vy,
                        gx=-3.5, gy=0.0, radius=a.radius, v_pref=1.1, v_max=1.2,
                    )
                ags.append(a)
            w_mod = WorldState(w.ego, w.ego_goal, tuple(ags), w.static_obstacles, w.timestamp)
            return default_orca_step(w_mod, dt)
        return step

    results.append(
        _run_vru_case(
            "vru_sudden_reversal",
            ScenarioSpec(
                name="vru_sudden_reversal",
                description="Pedestrian reverses direction mid-pass",
                initial_world=WorldState(
                    ego=EgoState(x=-3.0, y=0.0, theta=0.0, v=0.5, radius=0.25),
                    ego_goal=np.array([3.0, 0.0]),
                    agents=(AgentState(0, 0.5, 0.3, 0.7, 0.0, 3.5, 0.3, radius=0.30, v_pref=1.0, v_max=1.2),),
                ),
            ),
            rev_factory,
        )
    )

    # 2. Hesitate then dart across at 1.4 m/s
    def dart_factory():
        def step(w: WorldState, dt: float, k: int) -> Tuple[AgentState, ...]:
            a = w.agents[0]
            if k < 6:
                return (a.with_pos_vel(a.pos, np.zeros(2)),)
            a_fast = AgentState(0, a.x, a.y, a.vx, a.vy, 0.0, 2.5, radius=a.radius, v_pref=1.4, v_max=1.4)
            return default_orca_step(WorldState(w.ego, w.ego_goal, (a_fast,), w.static_obstacles, w.timestamp), dt)
        return step

    results.append(
        _run_vru_case(
            "vru_hesitate_dart",
            ScenarioSpec(
                name="vru_hesitate_dart",
                description="Pedestrian hesitates then darts across ego path",
                initial_world=WorldState(
                    ego=EgoState(x=-3.0, y=0.0, theta=0.0, v=0.6, radius=0.25),
                    ego_goal=np.array([3.0, 0.0]),
                    agents=(AgentState(0, 0.0, -1.6, 0.0, 0.0, 0.0, 2.5, radius=0.30, v_pref=1.4, v_max=1.4),),
                ),
            ),
            dart_factory,
        )
    )

    # 3. Narrow 2.4m walled hallway pincer squeeze
    walls_narrow = (
        StaticObstacle(p1=np.array([-4.0, 1.2]), p2=np.array([4.0, 1.2])),
        StaticObstacle(p1=np.array([4.0, -1.2]), p2=np.array([-4.0, -1.2])),
    )
    results.append(
        _run_vru_case(
            "vru_pincer_squeeze",
            ScenarioSpec(
                name="vru_pincer_squeeze",
                description="2 pedestrians pinching Ego inside 2.4m hallway",
                initial_world=WorldState(
                    ego=EgoState(x=-3.2, y=0.0, theta=0.0, v=0.4, radius=0.25),
                    ego_goal=np.array([3.2, 0.0]),
                    agents=(
                        AgentState(0, 1.8, 0.45, -0.8, 0.0, -3.2, 0.35, radius=0.25, v_pref=0.9, v_max=1.1),
                        AgentState(1, 2.1, -0.45, -0.8, 0.0, -3.2, -0.35, radius=0.25, v_pref=0.9, v_max=1.1),
                    ),
                    static_obstacles=walls_narrow,
                ),
                max_steps=95,
            ),
            lambda: (lambda w, dt, k: default_orca_step(w, dt)),
        )
    )

    # 4. Blind-corner emergence from behind static obstacle
    corner_wall = (StaticObstacle(p1=np.array([-0.4, -0.8]), p2=np.array([-0.4, -3.0])),)
    results.append(
        _run_vru_case(
            "vru_blind_corner_emerge",
            ScenarioSpec(
                name="vru_blind_corner_emerge",
                description="Pedestrian emerges from behind static wall",
                initial_world=WorldState(
                    ego=EgoState(x=-3.0, y=0.0, theta=0.0, v=0.7, radius=0.25),
                    ego_goal=np.array([3.0, 0.0]),
                    agents=(AgentState(0, 0.3, -1.8, 0.0, 0.9, 0.3, 2.5, radius=0.30, v_pref=1.0, v_max=1.2),),
                    static_obstacles=corner_wall,
                ),
            ),
            lambda: (lambda w, dt, k: default_orca_step(w, dt)),
        )
    )

    # 5. Dense 8-human radial crowd stress test
    ags8 = []
    for i in range(8):
        ang = 2.0 * np.pi * (i + 0.5) / 8.0 + 0.12
        px, py = 3.4 * np.cos(ang), 3.4 * np.sin(ang)
        ags8.append(
            AgentState(i, float(px), float(py), float(-0.8 * np.cos(ang)), float(-0.8 * np.sin(ang)),
                       float(-px), float(-py), radius=0.24, v_pref=0.85, v_max=1.1)
        )
    results.append(
        _run_vru_case(
            "vru_dense_8_crowd",
            ScenarioSpec(
                name="vru_dense_8_crowd",
                description="8-pedestrian radial crossing density test",
                initial_world=WorldState(
                    ego=EgoState(x=-3.4, y=0.0, theta=0.0, v=0.4, radius=0.25),
                    ego_goal=np.array([3.4, 0.0]),
                    agents=tuple(ags8),
                ),
                max_steps=110,
            ),
            lambda: (lambda w, dt, k: default_orca_step(w, dt)),
        )
    )

    # 6. Non-cooperative constant-velocity human (ignores Ego completely!)
    def noncoop_factory():
        def step(w: WorldState, dt: float, k: int) -> Tuple[AgentState, ...]:
            return tuple(a.with_pos_vel(a.pos + dt * a.vel, a.vel) for a in w.agents)
        return step

    results.append(
        _run_vru_case(
            "vru_noncooperative_cv",
            ScenarioSpec(
                name="vru_noncooperative_cv",
                description="Non-cooperative pedestrian walks straight ignoring Ego",
                initial_world=WorldState(
                    ego=EgoState(x=-3.0, y=0.0, theta=0.0, v=0.6, radius=0.25),
                    ego_goal=np.array([3.0, 0.0]),
                    agents=(AgentState(0, 2.6, 0.05, -0.85, 0.0, -3.5, 0.05, radius=0.30, v_pref=0.85, v_max=1.0),),
                ),
                max_steps=95,
            ),
            noncoop_factory,
        )
    )

    return results


def run_truck_adversarial_suite() -> List[AdversarialResult]:
    """Run all 10 adversarial 49t Tractor-Trailer L4 regression scenarios."""
    model = TractorTrailerModel()
    env = TractorTrailerEnvelope()
    sim_resp = HeterogeneousResponseModel()

    def _run_truck_case(
        name: str,
        init_world: TruckWorldState,
        goal_pt: np.ndarray,
        max_steps: int = 55,
        goal_tol: float = 9.0,
        custom_env_step: Callable[[TruckWorldState, int, float], Tuple[Tuple[RoadVehicleState, ...], Tuple[AgentState, ...]]] | None = None,
        require_goal: bool = True,
    ) -> AdversarialResult:
        dt = 0.25
        planner = CppTractorTrailerBilevelMPC(
            CppTruckSQPConfig(
                horizon=8,
                dt=dt,
                upper_mode=UpperSolverMode.SQP_RTI,
                interaction_mode="interactive",
                enable_safety_filter=True,
            )
        )
        world = init_world
        times: List[float] = []
        min_ag = float("inf")
        min_bnd = float("inf")
        max_phi = 0.0
        max_ay = 0.0
        interventions = 0
        reached = False
        collided = False
        bnd_bad = False

        for k in range(max_steps):
            plan = planner.plan(world)
            times.append(plan.solve_time_ms)
            if plan.safety_audit.action_modified:
                interventions += 1

            nxt_ego = model.step(world.ego, plan.first_control, dt)
            if custom_env_step is not None:
                nxt_vehs, nxt_vrus = custom_env_step(world, k, dt)
            else:
                nxt_vehs, _ = sim_resp.step_vehicles(world.vehicles, world.ego.pos, world.ego.vel_world, 20.5, dt)
                nxt_vrus = sim_resp.step_vrus(world.vrus, world.ego.pos, world.ego.vel_world, 2.2, world.road_boundaries, dt)

            cl_b, _ = env.compute_swept_clearance_to_boundaries(world.ego, nxt_ego, world.road_boundaries)
            min_bnd = min(min_bnd, cl_b)
            if cl_b < 0.0:
                bnd_bad = True
            for v0, v1 in zip(world.vehicles, nxt_vehs):
                v_rad = 0.5 * float(np.hypot(v0.length * 0.6, v0.width))
                cl_v, _ = env.compute_swept_clearance_to_agent(world.ego, nxt_ego, v0.pos, v1.pos, v_rad)
                min_ag = min(min_ag, cl_v)
                if cl_v < 0.0:
                    collided = True
            for u0, u1 in zip(world.vrus, nxt_vrus):
                cl_u, _ = env.compute_swept_clearance_to_agent(world.ego, nxt_ego, u0.pos, u1.pos, u0.radius)
                min_ag = min(min_ag, cl_u)
                if cl_u < 0.0:
                    collided = True

            max_phi = max(max_phi, abs(nxt_ego.hitch_angle))
            max_ay = max(max_ay, abs(model.lateral_acceleration(nxt_ego)))

            world = TruckWorldState(
                ego=nxt_ego,
                ref_path=world.ref_path,
                target_speed=world.target_speed,
                vehicles=nxt_vehs,
                vrus=nxt_vrus,
                road_boundaries=world.road_boundaries,
                timestamp=world.timestamp + dt,
            )
            if float(np.linalg.norm(nxt_ego.pos - goal_pt)) <= goal_tol:
                reached = (not collided) and (not bnd_bad)
                break
            if collided:
                break

        arr = np.array(times, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        phi_deg = float(np.degrees(max_phi))
        passed = (
            (not collided)
            and (not bnd_bad)
            and (phi_deg <= 46.0)
            and (max_ay <= 2.7)
            and (reached if require_goal else True)
            and (p95 < 5.0)
        )
        return AdversarialResult(
            name=name,
            category="TRUCK_49T",
            passed=passed,
            reached_goal=reached,
            collision=collided,
            boundary_ok=not bnd_bad,
            min_agent_clear_m=float(min_ag) if np.isfinite(min_ag) else 999.0,
            min_boundary_clear_m=float(min_bnd) if np.isfinite(min_bnd) else 999.0,
            max_hitch_deg=phi_deg,
            max_lat_accel_mps2=float(max_ay),
            p50_ms=p50,
            p95_ms=p95,
            filter_interventions=interventions,
        )

    results: List[AdversarialResult] = []
    xs = np.linspace(0.0, 300.0, 61)
    straight_path = np.column_stack([xs, np.zeros_like(xs)])
    hw_bnds = (
        StaticObstacle(p1=np.array([-20.0, -3.0]), p2=np.array([320.0, -3.0])),
        StaticObstacle(p1=np.array([-20.0, 6.2]), p2=np.array([320.0, 6.2])),
    )

    # 7. Lead emergency brake at 60 km/h (-5.5 m/s^2)
    def ebrake_step(w: TruckWorldState, k: int, dt: float):
        lv = w.vehicles[0]
        a = -5.5 if k >= 2 else 0.0
        vn = max(0.0, lv.speed + a * dt)
        return (lv.with_step(lv.x + 0.5 * (lv.speed + vn) * dt, lv.y, lv.yaw, vn),), ()

    results.append(
        _run_truck_case(
            "truck_lead_ebrake_60kph",
            TruckWorldState(
                ego=TractorTrailerState(10.0, 0.0, 0.0, 0.0, vx=16.5),
                ref_path=straight_path,
                target_speed=16.7,
                vehicles=(RoadVehicleState(0, 50.0, 0.0, 0.0, speed=16.5, target_speed=16.5),),
                road_boundaries=hw_bnds,
            ),
            goal_pt=np.array([250.0, 0.0]),
            max_steps=30,
            custom_env_step=ebrake_step,
            require_goal=False,  # safe full stop behind stopped lead car is the goal!
        )
    )

    # 8. Lead emergency brake at 75 km/h (-5.5 m/s^2)
    results.append(
        _run_truck_case(
            "truck_lead_ebrake_75kph",
            TruckWorldState(
                ego=TractorTrailerState(10.0, 0.0, 0.0, 0.0, vx=20.8),
                ref_path=straight_path,
                target_speed=20.8,
                vehicles=(RoadVehicleState(0, 68.0, 0.0, 0.0, speed=20.8, target_speed=20.8),),
                road_boundaries=hw_bnds,
            ),
            goal_pt=np.array([280.0, 0.0]),
            max_steps=34,
            custom_env_step=ebrake_step,
            require_goal=False,
        )
    )

    # 9. Aggressive adjacent car refuses merge at 60 km/h
    merge_path = _generate_quintic_minco_path(0.0, 220.0, 3.6, 0.0, n_pts=55)
    results.append(
        _run_truck_case(
            "truck_aggressive_refuse_merge",
            TruckWorldState(
                ego=TractorTrailerState(12.0, 3.6, 0.0, 0.0, vx=16.0),
                ref_path=merge_path,
                target_speed=16.5,
                vehicles=(
                    RoadVehicleState(
                        0, -6.0, 0.0, 0.0, speed=17.5, target_speed=18.0,
                        role="adjacent_merge", style=DrivingStyle.ASSERTIVE,
                        mobil=MOBILGapParams.for_style(DrivingStyle.ASSERTIVE),
                    ),
                ),
                road_boundaries=hw_bnds,
            ),
            goal_pt=np.array([185.0, 0.0]),
            max_steps=55,
        )
    )

    # 10. Sudden close cut-in at 65 km/h then decelerates
    def cutin_step(w: TruckWorldState, k: int, dt: float):
        v = w.vehicles[0]
        if k < 8:
            # Cut laterally from y=3.6 into y=0.0 while decelerating
            ny = max(0.0, v.y - 0.45 * dt * 4.0)
            vn = max(11.0, v.speed - 2.0 * dt)
            return (v.with_step(v.x + 0.5 * (v.speed + vn) * dt, ny, 0.0, vn),), ()
        return sim_resp.step_vehicles(w.vehicles, w.ego.pos, w.ego.vel_world, 20.5, dt)[0], ()

    results.append(
        _run_truck_case(
            "truck_sudden_cutin_close",
            TruckWorldState(
                ego=TractorTrailerState(10.0, 0.0, 0.0, 0.0, vx=18.0),
                ref_path=straight_path,
                target_speed=18.0,
                vehicles=(RoadVehicleState(0, 48.0, 3.6, 0.0, speed=16.0, target_speed=12.0),),
                road_boundaries=hw_bnds,
            ),
            goal_pt=np.array([200.0, 0.0]),
            max_steps=55,
            custom_env_step=cutin_step,
        )
    )

    # 11. Assertive intersection runner (cross vehicle ignores yield!)
    ip_run = IntersectionParams(conflict_point=np.array([55.0, 0.0]), has_priority=True, style=DrivingStyle.ASSERTIVE)
    results.append(
        _run_truck_case(
            "truck_intersection_runner",
            TruckWorldState(
                ego=TractorTrailerState(10.0, 0.0, 0.0, 0.0, vx=10.0),
                ref_path=straight_path,
                target_speed=10.5,
                vehicles=(
                    RoadVehicleState(
                        0, 55.0, -28.0, np.pi / 2.0, speed=11.0, target_speed=11.5,
                        role="intersection", style=DrivingStyle.ASSERTIVE, intersection=ip_run,
                    ),
                ),
                road_boundaries=(
                    StaticObstacle(p1=np.array([-20.0, -4.5]), p2=np.array([38.0, -4.5])),
                    StaticObstacle(p1=np.array([72.0, -4.5]), p2=np.array([180.0, -4.5])),
                    StaticObstacle(p1=np.array([-20.0, 4.5]), p2=np.array([38.0, 4.5])),
                    StaticObstacle(p1=np.array([72.0, 4.5]), p2=np.array([180.0, 4.5])),
                ),
            ),
            goal_pt=np.array([110.0, 0.0]),
            max_steps=55,
        )
    )

    # 12. Tight 16m right turn with pedestrian & cyclist near inner-wheel zone
    t_pre = np.linspace(0.0, 18.0, 9)
    angs = np.linspace(np.pi / 2.0, 0.0, 15)[1:]
    t_post = np.linspace(-16.0, -56.0, 11)[1:]
    tight_turn = np.vstack([
        np.column_stack([t_pre, np.zeros_like(t_pre)]),
        np.column_stack([18.0 + 16.0 * np.cos(angs), -16.0 + 16.0 * np.sin(angs)]),
        np.column_stack([np.full_like(t_post, 34.0), t_post]),
    ])
    results.append(
        _run_truck_case(
            "truck_tight_turn_curb_vru",
            TruckWorldState(
                ego=TractorTrailerState(5.0, 0.0, 0.0, 0.0, vx=4.5),
                ref_path=tight_turn,
                target_speed=5.0,
                vrus=(
                    AgentState(0, 22.0, -7.5, 0.3, -0.7, 29.0, -22.0, radius=0.35, v_pref=1.0, v_max=1.2, agent_type=AgentType.PEDESTRIAN),
                    AgentState(1, 19.0, -10.5, 1.0, -1.0, 28.0, -30.0, radius=0.45, v_pref=2.0, v_max=2.5, agent_type=AgentType.CYCLIST),
                ),
                road_boundaries=(
                    StaticObstacle(p1=np.array([-15.0, 6.0]), p2=np.array([42.0, 6.0])),
                    StaticObstacle(p1=np.array([42.0, 6.0]), p2=np.array([42.0, -65.0])),
                    StaticObstacle(p1=np.array([-15.0, -6.8]), p2=np.array([12.0, -6.8])),
                    StaticObstacle(p1=np.array([21.0, -23.0]), p2=np.array([21.0, -65.0])),
                ),
            ),
            goal_pt=np.array([34.0, -40.0]),
            max_steps=70,
        )
    )

    # 13. Narrow S-curve (+/- 3.5m half-width) pushing 13m trailer off-tracking
    xs_s = np.linspace(0.0, 160.0, 65)
    ys_s = 4.0 * np.sin(2.0 * np.pi * xs_s / 160.0)
    bnds_s = []
    for i in range(0, len(xs_s) - 6, 6):
        pa, pb = np.array([xs_s[i], ys_s[i]]), np.array([xs_s[i + 6], ys_s[i + 6]])
        seg = pb - pa
        nrm = np.array([-seg[1], seg[0]]) / max(float(np.linalg.norm(seg)), 1e-6)
        bnds_s.append(StaticObstacle(pa + 3.5 * nrm, pb + 3.5 * nrm))
        bnds_s.append(StaticObstacle(pa - 3.5 * nrm, pb - 3.5 * nrm))
    results.append(
        _run_truck_case(
            "truck_narrow_scurve_curb",
            TruckWorldState(
                ego=TractorTrailerState(12.0, float(4.0 * np.sin(2.0 * np.pi * 12.0 / 160.0)), 0.14, 0.14, vx=10.0),
                ref_path=np.column_stack([xs_s, ys_s]),
                target_speed=11.0,
                road_boundaries=tuple(bnds_s),
            ),
            goal_pt=np.array([138.0, float(4.0 * np.sin(2.0 * np.pi * 138.0 / 160.0))]),
            max_steps=60,
        )
    )

    # 14. 75 km/h stopped broken-down vehicle ahead (safe stop without jackknife/rollover)
    results.append(
        _run_truck_case(
            "truck_highspeed_evasive_75",
            TruckWorldState(
                ego=TractorTrailerState(10.0, 0.0, 0.0, 0.0, vx=20.8),
                ref_path=straight_path,
                target_speed=20.8,
                vehicles=(RoadVehicleState(0, 88.0, 0.0, 0.0, speed=0.0, target_speed=0.0),),
                road_boundaries=hw_bnds,
            ),
            goal_pt=np.array([280.0, 0.0]),
            max_steps=32,
            custom_env_step=lambda w, k, dt: (w.vehicles, ()),
            require_goal=False,
        )
    )

    # 15. Double crosswalk pedestrians + slower lead vehicle
    results.append(
        _run_truck_case(
            "truck_double_crosswalk_vru",
            TruckWorldState(
                ego=TractorTrailerState(10.0, 0.0, 0.0, 0.0, vx=8.0),
                ref_path=straight_path,
                target_speed=9.0,
                vehicles=(RoadVehicleState(0, 56.0, 0.0, 0.0, speed=7.5, target_speed=8.0),),
                vrus=(
                    AgentState(0, 38.0, -5.0, 0.0, 1.1, 38.0, 6.0, radius=0.35, v_pref=1.1, v_max=1.3),
                    AgentState(1, 41.0, 5.2, 0.0, -1.0, 41.0, -6.0, radius=0.35, v_pref=1.0, v_max=1.2),
                ),
                road_boundaries=(
                    StaticObstacle(p1=np.array([-20.0, -5.5]), p2=np.array([180.0, -5.5])),
                    StaticObstacle(p1=np.array([-20.0, 5.5]), p2=np.array([180.0, 5.5])),
                ),
            ),
            goal_pt=np.array([105.0, 0.0]),
            max_steps=95,
        )
    )

    # 16. Quintic Dynamic MINCO-style nominal trajectory tracking with adjacent traffic
    minco_path = _generate_quintic_minco_path(0.0, 180.0, 0.0, 3.6, n_pts=65)
    results.append(
        _run_truck_case(
            "truck_minco_nominal_track",
            TruckWorldState(
                ego=TractorTrailerState(10.0, 0.0, 0.0, 0.0, vx=15.0),
                ref_path=minco_path,
                target_speed=16.5,
                vehicles=(
                    RoadVehicleState(0, 75.0, 0.0, 0.0, speed=11.0, target_speed=11.0),
                ),
                road_boundaries=hw_bnds,
            ),
            goal_pt=np.array([165.0, 3.6]),
            max_steps=55,
        )
    )

    return results


def run_all_adversarial() -> Tuple[List[AdversarialResult], bool]:
    res = run_vru_adversarial_suite() + run_truck_adversarial_suite()
    all_pass = all(r.passed for r in res)
    return res, all_pass


def main() -> None:
    results, all_pass = run_all_adversarial()
    os.makedirs("benchmarks/results", exist_ok=True)
    lines = [
        "# Wave 6 (Deepening C): 16-Scenario Adversarial Long-Tail Regression Report",
        "",
        f"**Overall Gate**: {'PASS' if all_pass else 'FAIL'} ({sum(r.passed for r in results)}/{len(results)})",
        "",
        "| # | Scenario | Cat | Gate | Goal | Coll | BndOK | MinAg(m) | MinBnd(m) | MaxHitch(deg) | MaxAy(m/s²) | P50(ms) | P95(ms) | FiltMod |",
        "|---:|---|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, r in enumerate(results, 1):
        ag_s = f"{r.min_agent_clear_m:.2f}" if r.min_agent_clear_m < 100 else "N/A"
        bnd_s = f"{r.min_boundary_clear_m:.2f}" if r.min_boundary_clear_m < 100 else "N/A"
        lines.append(
            f"| {idx} | {r.name} | {r.category} | {'PASS' if r.passed else 'FAIL'} | "
            f"{'YES' if r.reached_goal else 'stop'} | {'YES' if r.collision else 'no'} | "
            f"{'YES' if r.boundary_ok else 'NO'} | {ag_s} | {bnd_s} | "
            f"{r.max_hitch_deg:.1f} | {r.max_lat_accel_mps2:.2f} | {r.p50_ms:.2f} | {r.p95_ms:.2f} | {r.filter_interventions} |"
        )
    md = "\n".join(lines) + "\n"
    with open("benchmarks/results/adversarial_regression_report.md", "w", encoding="utf-8") as f:
        f.write(md)
    with open("benchmarks/results/adversarial_regression_report.json", "w", encoding="utf-8") as f:
        json.dump({"all_passed": all_pass, "results": [asdict(r) for r in results]}, f, indent=2)
    print(md)
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
