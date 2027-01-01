"""Phase 7: L4 Road Traffic & 49-Ton Heavy Truck Interactive Planning Benchmark.

Implements all 6 road-traffic & heavy-truck scenarios from Roadmap Section 7:
  1. highway_merge_60kph          (60 km/h highway merge with adjacent-lane yielding vehicle)
  2. lead_brake_cutin_70kph       (70 km/h lead deceleration + cut-in vehicle response)
  3. unprotected_intersection     (unprotected intersection yield/assert negotiation)
  4. truck_right_turn_vru         (49t tractor-trailer urban right turn + VRU inner-wheel conflict)
  5. truck_curved_road_offtracking(49t truck S-curve off-tracking & road-boundary non-intrusion)
  6. mixed_urban_arterial         (49t truck + passenger vehicles + crossing pedestrians)

Compares 3 planners:
  - NonInteractive-CVMM-TruckMPC
  - Interactive-Bilevel-TruckMPC
  - SafetyFiltered-Interactive-TruckMPC

Also evaluates explicit Interactive Competence (counterfactual response sensitivity).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from typing import Dict, List, Tuple

import numpy as np

from sicnav_core.behavior.road_agent_response import (
    DrivingStyle,
    HeterogeneousResponseModel,
    IntersectionParams,
    MOBILGapParams,
    RoadVehicleState,
    compute_mobil_merge_response,
)
from sicnav_core.solvers.cpp_truck_mpc import (
    CppTractorTrailerBilevelMPC,
    CppTruckSQPConfig,
)
from sicnav_core.solvers.truck_interactive_mpc import (
    TractorTrailerInteractiveMPC,
    TruckMPCConfig,
    TruckWorldState,
)
from sicnav_core.types import AgentState, AgentType, StaticObstacle, UpperSolverMode
from sicnav_core.vehicle_models.tractor_trailer import (
    TractorTrailerEnvelope,
    TractorTrailerModel,
    TractorTrailerParams,
    TractorTrailerState,
)


@dataclass(frozen=True)
class L4ScenarioSpec:
    name: str
    description: str
    initial_world: TruckWorldState
    goal_point: np.ndarray
    goal_tolerance_m: float = 8.0
    dt: float = 0.25
    max_steps: int = 55


@dataclass
class L4EpisodeMetrics:
    scenario: str
    method: str
    reached_goal: bool
    collision: bool
    boundary_intrusion: bool
    min_agent_clearance_m: float
    min_boundary_clearance_m: float
    max_hitch_deg: float
    max_lat_accel_mps2: float
    max_offtracking_m: float
    p50_ms: float
    p95_ms: float
    filter_interventions: int
    nav_time_s: float


def build_l4_scenarios() -> Dict[str, L4ScenarioSpec]:
    scens: Dict[str, L4ScenarioSpec] = {}

    # 1. Highway merge at 60 km/h (16.7 m/s)
    xs = np.linspace(0.0, 260.0, 53)
    ys = np.where(xs < 35.0, 3.6, np.where(xs < 105.0, 3.6 * (1.0 - (xs - 35.0) / 70.0), 0.0))
    scens["highway_merge_60kph"] = L4ScenarioSpec(
        name="highway_merge_60kph",
        description="49t truck merging at 60 km/h into adjacent lane with yielding vehicle",
        initial_world=TruckWorldState(
            ego=TractorTrailerState(x1=15.0, y1=3.6, psi1=0.0, psi2=0.0, vx=16.0),
            ref_path=np.column_stack([xs, ys]),
            target_speed=16.7,
            vehicles=(
                RoadVehicleState(
                    agent_id=0, x=-10.0, y=0.0, yaw=0.0, speed=16.5, role="adjacent_merge",
                    style=DrivingStyle.CAUTIOUS, mobil=MOBILGapParams.for_style(DrivingStyle.CAUTIOUS),
                ),
            ),
            road_boundaries=(
                StaticObstacle(p1=np.array([-30.0, -2.6]), p2=np.array([280.0, -2.6])),
                StaticObstacle(p1=np.array([-30.0, 6.2]), p2=np.array([280.0, 6.2])),
            ),
        ),
        goal_point=np.array([170.0, 0.0]),
        max_steps=50,
    )

    # 2. Lead deceleration & cut-in at 70 km/h (19.4 m/s)
    xs2 = np.linspace(0.0, 280.0, 57)
    scens["lead_brake_cutin_70kph"] = L4ScenarioSpec(
        name="lead_brake_cutin_70kph",
        description="49t truck at 70 km/h handling slower lead vehicle & adjacent cut-in traffic",
        initial_world=TruckWorldState(
            ego=TractorTrailerState(x1=10.0, y1=0.0, psi1=0.0, psi2=0.0, vx=19.0),
            ref_path=np.column_stack([xs2, np.zeros_like(xs2)]),
            target_speed=19.4,
            vehicles=(
                RoadVehicleState(
                    agent_id=0, x=52.0, y=0.0, yaw=0.0, speed=12.5, target_speed=12.0,
                    role="lane_follower", style=DrivingStyle.NORMAL,
                ),
                RoadVehicleState(
                    agent_id=1, x=34.0, y=3.6, yaw=0.0, speed=15.0, target_speed=15.0,
                    role="adjacent_merge", style=DrivingStyle.NORMAL,
                ),
            ),
            road_boundaries=(
                StaticObstacle(p1=np.array([-30.0, -2.6]), p2=np.array([300.0, -2.6])),
                StaticObstacle(p1=np.array([-30.0, 6.2]), p2=np.array([300.0, 6.2])),
            ),
        ),
        goal_point=np.array([190.0, 0.0]),
        max_steps=55,
    )

    # 3. Unprotected intersection yield/assert negotiation
    xs3 = np.linspace(0.0, 140.0, 29)
    ip = IntersectionParams(conflict_point=np.array([50.0, 0.0]), has_priority=False)
    scens["unprotected_intersection"] = L4ScenarioSpec(
        name="unprotected_intersection",
        description="49t truck negotiating unprotected urban intersection with cross vehicle",
        initial_world=TruckWorldState(
            ego=TractorTrailerState(x1=10.0, y1=0.0, psi1=0.0, psi2=0.0, vx=9.0),
            ref_path=np.column_stack([xs3, np.zeros_like(xs3)]),
            target_speed=10.0,
            vehicles=(
                RoadVehicleState(
                    agent_id=0, x=50.0, y=-34.0, yaw=np.pi / 2.0, speed=9.5, target_speed=10.0,
                    role="intersection", style=DrivingStyle.NORMAL, intersection=ip,
                ),
            ),
            road_boundaries=(
                StaticObstacle(p1=np.array([-20.0, -4.5]), p2=np.array([35.0, -4.5])),
                StaticObstacle(p1=np.array([65.0, -4.5]), p2=np.array([150.0, -4.5])),
                StaticObstacle(p1=np.array([-20.0, 4.5]), p2=np.array([35.0, 4.5])),
                StaticObstacle(p1=np.array([65.0, 4.5]), p2=np.array([150.0, 4.5])),
            ),
        ),
        goal_point=np.array([95.0, 0.0]),
        max_steps=50,
    )

    # 4. 49t truck urban right turn with pedestrian & cyclist near inner-wheel off-tracking zone
    # Smooth 90-deg right turn arc of radius R = 18 m from (20, 0) -> (38, -18) -> (38, -55)
    t_pre = np.linspace(0.0, 20.0, 9)
    pre_pts = np.column_stack([t_pre, np.zeros_like(t_pre)])
    angs = np.linspace(np.pi / 2.0, 0.0, 15)[1:]
    arc_pts = np.column_stack([20.0 + 18.0 * np.cos(angs), -18.0 + 18.0 * np.sin(angs)])
    t_post = np.linspace(-18.0, -58.0, 11)[1:]
    post_pts = np.column_stack([np.full_like(t_post, 38.0), t_post])
    turn_path = np.vstack([pre_pts, arc_pts, post_pts])

    scens["truck_right_turn_vru"] = L4ScenarioSpec(
        name="truck_right_turn_vru",
        description="49t truck urban right turn with pedestrian & cyclist near inner-wheel blind spot",
        initial_world=TruckWorldState(
            ego=TractorTrailerState(x1=6.0, y1=0.0, psi1=0.0, psi2=0.0, vx=4.5),
            ref_path=turn_path,
            target_speed=5.5,
            vrus=(
                AgentState(
                    agent_id=0, x=26.0, y=-6.5, vx=0.4, vy=-0.8, gx=32.0, gy=-18.0,
                    radius=0.35, v_pref=1.1, v_max=1.3, agent_type=AgentType.PEDESTRIAN,
                ),
                AgentState(
                    agent_id=1, x=22.0, y=-9.0, vx=1.2, vy=-1.2, gx=32.0, gy=-28.0,
                    radius=0.45, v_pref=2.2, v_max=2.8, agent_type=AgentType.CYCLIST,
                ),
            ),
            road_boundaries=(
                # Outer left curb & inner right corner curb leaving realistic 10m swept turn corridor
                StaticObstacle(p1=np.array([-15.0, 6.0]), p2=np.array([46.0, 6.0])),
                StaticObstacle(p1=np.array([46.0, 6.0]), p2=np.array([46.0, -65.0])),
                StaticObstacle(p1=np.array([-15.0, -6.5]), p2=np.array([14.0, -6.5])),
                StaticObstacle(p1=np.array([25.0, -24.0]), p2=np.array([25.0, -65.0])),
            ),
        ),
        goal_point=np.array([38.0, -42.0]),
        goal_tolerance_m=9.0,
        max_steps=65,
    )

    # 5. Curved road S-bend validating 13m trailer off-tracking & road-boundary non-intrusion
    xs5 = np.linspace(0.0, 150.0, 61)
    ys5 = 4.5 * np.sin(2.0 * np.pi * xs5 / 150.0)
    # Build piecewise road boundaries +/- 4.2 m offset from S-curve centerline
    bnd5: List[StaticObstacle] = []
    for idx in range(0, len(xs5) - 6, 6):
        p_a = np.array([xs5[idx], ys5[idx]])
        p_b = np.array([xs5[idx + 6], ys5[idx + 6]])
        seg = p_b - p_a
        nrm = np.array([-seg[1], seg[0]]) / max(float(np.linalg.norm(seg)), 1e-6)
        bnd5.append(StaticObstacle(p1=p_a + 4.2 * nrm, p2=p_b + 4.2 * nrm))
        bnd5.append(StaticObstacle(p1=p_a - 4.2 * nrm, p2=p_b - 4.2 * nrm))

    scens["truck_curved_road_offtracking"] = L4ScenarioSpec(
        name="truck_curved_road_offtracking",
        description="49t truck navigating S-curve checking 13m trailer off-tracking vs curbs",
        initial_world=TruckWorldState(
            ego=TractorTrailerState(x1=12.0, y1=float(4.5 * np.sin(2.0 * np.pi * 12.0 / 150.0)), psi1=0.16, psi2=0.16, vx=10.5),
            ref_path=np.column_stack([xs5, ys5]),
            target_speed=11.5,
            road_boundaries=tuple(bnd5),
        ),
        goal_point=np.array([128.0, float(4.5 * np.sin(2.0 * np.pi * 128.0 / 150.0))]),
        goal_tolerance_m=9.0,
        max_steps=55,
    )

    # 6. Mixed urban arterial (49t truck + passenger vehicles + crossing pedestrians)
    xs6 = np.linspace(0.0, 140.0, 29)
    ip6 = IntersectionParams(conflict_point=np.array([58.0, 0.0]), has_priority=False)
    scens["mixed_urban_arterial"] = L4ScenarioSpec(
        name="mixed_urban_arterial",
        description="49t truck on mixed urban arterial with lead vehicle, cross vehicle, and crosswalk pedestrian",
        initial_world=TruckWorldState(
            ego=TractorTrailerState(x1=10.0, y1=0.0, psi1=0.0, psi2=0.0, vx=8.0),
            ref_path=np.column_stack([xs6, np.zeros_like(xs6)]),
            target_speed=9.5,
            vehicles=(
                RoadVehicleState(
                    agent_id=0, x=44.0, y=0.0, yaw=0.0, speed=7.5, target_speed=8.0,
                    role="lane_follower", style=DrivingStyle.NORMAL,
                ),
                RoadVehicleState(
                    agent_id=1, x=58.0, y=-30.0, yaw=np.pi / 2.0, speed=8.5, target_speed=9.0,
                    role="intersection", style=DrivingStyle.CAUTIOUS, intersection=ip6,
                ),
            ),
            vrus=(
                AgentState(
                    agent_id=0, x=34.0, y=-5.5, vx=0.0, vy=1.1, gx=34.0, gy=6.5,
                    radius=0.35, v_pref=1.1, v_max=1.3, agent_type=AgentType.PEDESTRIAN,
                ),
            ),
            road_boundaries=(
                StaticObstacle(p1=np.array([-20.0, -5.0]), p2=np.array([45.0, -5.0])),
                StaticObstacle(p1=np.array([72.0, -5.0]), p2=np.array([150.0, -5.0])),
                StaticObstacle(p1=np.array([-20.0, 5.0]), p2=np.array([45.0, 5.0])),
                StaticObstacle(p1=np.array([72.0, 5.0]), p2=np.array([150.0, 5.0])),
            ),
        ),
        goal_point=np.array([98.0, 0.0]),
        max_steps=55,
    )

    return scens


def run_l4_episode(method_name: str, planner: TractorTrailerInteractiveMPC, scen: L4ScenarioSpec) -> L4EpisodeMetrics:
    model = TractorTrailerModel(planner.config.truck_params)
    env = TractorTrailerEnvelope(planner.config.truck_params)
    sim_resp = HeterogeneousResponseModel()
    world = scen.initial_world
    dt = scen.dt

    times: List[float] = []
    min_ag = float("inf")
    min_bnd = float("inf")
    max_phi = 0.0
    max_ay = 0.0
    max_off = 0.0
    filt_mods = 0
    reached = False
    collided = False
    bnd_intruded = False

    for step in range(scen.max_steps):
        plan = planner.plan(world)
        times.append(plan.solve_time_ms)
        if plan.safety_audit.action_modified:
            filt_mods += 1

        # Ground-truth interactive world step
        nxt_ego = model.step(world.ego, plan.first_control, dt)
        nxt_vehs, _ = sim_resp.step_vehicles(world.vehicles, world.ego.pos, world.ego.vel_world, 20.5, dt)
        nxt_vrus = sim_resp.step_vrus(world.vrus, world.ego.pos, world.ego.vel_world, 2.2, world.road_boundaries, dt)

        # Evaluate multi-body swept clearances & stability metrics
        cl_b, _ = env.compute_swept_clearance_to_boundaries(world.ego, nxt_ego, world.road_boundaries)
        min_bnd = min(min_bnd, cl_b)
        if cl_b < 0.0:
            bnd_intruded = True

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
        max_off = max(max_off, env.offtracking_distance(nxt_ego))

        world = TruckWorldState(
            ego=nxt_ego,
            ref_path=world.ref_path,
            target_speed=world.target_speed,
            vehicles=nxt_vehs,
            vrus=nxt_vrus,
            road_boundaries=world.road_boundaries,
            timestamp=world.timestamp + dt,
        )

        if float(np.linalg.norm(nxt_ego.pos - scen.goal_point)) <= scen.goal_tolerance_m:
            reached = not collided and not bnd_intruded
            break
        if collided:
            break

    arr = np.array(times, dtype=np.float64)
    return L4EpisodeMetrics(
        scenario=scen.name,
        method=method_name,
        reached_goal=reached,
        collision=collided,
        boundary_intrusion=bnd_intruded,
        min_agent_clearance_m=float(min_ag) if np.isfinite(min_ag) else 999.0,
        min_boundary_clearance_m=float(min_bnd) if np.isfinite(min_bnd) else 999.0,
        max_hitch_deg=float(np.degrees(max_phi)),
        max_lat_accel_mps2=float(max_ay),
        max_offtracking_m=float(max_off),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        filter_interventions=filt_mods,
        nav_time_s=len(times) * dt,
    )


def evaluate_interactive_competence() -> Dict[str, float]:
    """Explicit counterfactual test: Ego merging into lane vs staying in own lane."""
    veh = RoadVehicleState(
        agent_id=0, x=0.0, y=0.0, yaw=0.0, speed=16.5, role="adjacent_merge",
        style=DrivingStyle.CAUTIOUS, mobil=MOBILGapParams.for_style(DrivingStyle.CAUTIOUS),
    )
    r_merge = compute_mobil_merge_response(veh, np.array([24.0, 0.8]), np.array([13.5, -0.4]), 20.5, 0.25)
    r_stay = compute_mobil_merge_response(veh, np.array([24.0, 4.2]), np.array([13.5, 0.0]), 20.5, 0.25)
    return {
        "adj_accel_ego_merges_mps2": round(r_merge.accel, 3),
        "adj_accel_ego_stays_mps2": round(r_stay.accel, 3),
        "counterfactual_accel_delta_mps2": round(r_stay.accel - r_merge.accel, 3),
        "yield_prob_on_merge": round(r_merge.yield_probability, 3),
    }


def main() -> None:
    scenarios = build_l4_scenarios()
    results: List[L4EpisodeMetrics] = []

    for sname, scen in scenarios.items():
        planners = {
            "NonInteractive-CVMM-TruckMPC": TractorTrailerInteractiveMPC(
                TruckMPCConfig(horizon=6, dt=scen.dt, interaction_mode="cvmm", enable_safety_filter=False)
            ),
            "Interactive-Bilevel-TruckMPC": TractorTrailerInteractiveMPC(
                TruckMPCConfig(horizon=6, dt=scen.dt, interaction_mode="interactive", enable_safety_filter=False)
            ),
            "SafetyFiltered-Interactive-TruckMPC": TractorTrailerInteractiveMPC(
                TruckMPCConfig(horizon=6, dt=scen.dt, interaction_mode="interactive", enable_safety_filter=True)
            ),
            "Cpp-Truck-Bilevel-SQP": CppTractorTrailerBilevelMPC(
                CppTruckSQPConfig(horizon=8, dt=scen.dt, upper_mode=UpperSolverMode.SQP, interaction_mode="interactive", enable_safety_filter=True)
            ),
            "Cpp-Truck-Bilevel-RTI": CppTractorTrailerBilevelMPC(
                CppTruckSQPConfig(horizon=8, dt=scen.dt, upper_mode=UpperSolverMode.SQP_RTI, interaction_mode="interactive", enable_safety_filter=True)
            ),
        }
        for mname, planner in planners.items():
            m = run_l4_episode(mname, planner, scen)
            results.append(m)
            ag_str = f"{m.min_agent_clearance_m:+.2f}m" if m.min_agent_clearance_m < 100 else "  N/A "
            print(
                f"[{sname:28s}] {mname:36s} | goal={int(m.reached_goal)} coll={int(m.collision)} "
                f"bnd_ok={int(not m.boundary_intrusion)} ag={ag_str} bnd={m.min_boundary_clearance_m:+.2f}m "
                f"phi={m.max_hitch_deg:4.1f}deg ay={m.max_lat_accel_mps2:4.2f} off={m.max_offtracking_m:4.2f}m "
                f"p50={m.p50_ms:5.2f}ms",
                flush=True,
            )

    ic = evaluate_interactive_competence()
    os.makedirs("benchmarks/results", exist_ok=True)
    lines = [
        "# Phase 5–7 L4 Road Traffic & 49t Heavy Truck Benchmark Report",
        "",
        "## Per-Scenario Results (49t Articulated Tractor-Semitrailer, 20.5m Envelope)",
        "",
        "| Scenario | Method | Goal | Coll | BndOK | MinAgClear(m) | MinBndClear(m) | MaxHitch(deg) | MaxAy(m/s²) | MaxOfftrack(m) | P50(ms) | P95(ms) | FiltMod |",
        "|---|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        ag_s = f"{r.min_agent_clearance_m:.2f}" if r.min_agent_clearance_m < 100 else "N/A"
        lines.append(
            f"| {r.scenario} | {r.method} | {'YES' if r.reached_goal else 'no'} | "
            f"{'YES' if r.collision else 'no'} | {'YES' if not r.boundary_intrusion else 'NO'} | "
            f"{ag_s} | {r.min_boundary_clearance_m:.2f} | {r.max_hitch_deg:.1f} | "
            f"{r.max_lat_accel_mps2:.2f} | {r.max_offtracking_m:.2f} | "
            f"{r.p50_ms:.2f} | {r.p95_ms:.2f} | {r.filter_interventions} |"
        )

    lines.extend(
        [
            "",
            "## Interactive Competence (Counterfactual Response Verification)",
            "",
            f"- Adjacent vehicle accel when Ego truck merges into lane: `{ic['adj_accel_ego_merges_mps2']} m/s²` (yield prob `{ic['yield_prob_on_merge']}`)",
            f"- Adjacent vehicle accel when Ego truck stays in own lane: `{ic['adj_accel_ego_stays_mps2']} m/s²`",
            f"- Counterfactual response delta: **`{ic['counterfactual_accel_delta_mps2']} m/s²`**",
        ]
    )
    md = "\n".join(lines) + "\n"
    with open("benchmarks/results/phase5_7_l4_report.md", "w", encoding="utf-8") as f:
        f.write(md)
    with open("benchmarks/results/phase5_7_l4_report.json", "w", encoding="utf-8") as f:
        json.dump({"results": [asdict(r) for r in results], "interactive_competence": ic}, f, indent=2)
    print("\n" + md)


if __name__ == "__main__":
    main()
