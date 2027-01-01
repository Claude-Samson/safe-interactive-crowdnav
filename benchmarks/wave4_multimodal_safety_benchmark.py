"""Wave 4 Benchmark: Single-Mode vs Multi-Modal Scenario/CVaR + Independent Hard Safety Filter.

Evaluates:
  1. Single-Mode Bilevel-RTI (no safety filter)
  2. Multi-Modal Scenario/CVaR Bilevel-RTI (Phase 3)
  3. Safety-Filtered Multi-Modal Bilevel-RTI (Phase 3 + Phase 4)
on standard + adversarial sudden-intent-change scenarios (pedestrian unexpectedly crosses
or hesitates), reporting collisions, min swept clearance, safety filter intervention rate,
mode calibration metrics, and P50/P95 latency.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np

from sicnav_core.adapters.crowdsim_adapter import (
    ScenarioSpec,
    StandaloneCrowdSim,
    build_standard_scenarios,
)
from sicnav_core.bilevel.orca_response_solver import (
    ConvexORCAResponseConfig,
    ConvexORCAResponseSolver,
)
from sicnav_core.prediction.scenario_mpc import MultiModalBilevelMPC, ScenarioMPCConfig
from sicnav_core.safety.geometry_and_cbf import swept_circle_pair_min_distance
from sicnav_core.safety.safety_filter import IndependentSafetyFilter, SafetyFilterConfig
from sicnav_core.solvers.cpp_bilevel_mpc import CppBilevelInteractiveMPC
from sicnav_core.solvers.structured_sqp_mpc import StructuredSQPConfig
from sicnav_core.types import (
    AgentState,
    EgoState,
    LowerLevelMode,
    UpperSolverMode,
    WorldState,
)


@dataclass
class Wave4Metrics:
    scenario: str
    method: str
    reached_goal: bool
    collision: bool
    min_swept_clearance_m: float
    nav_time_s: float
    p50_ms: float
    p95_ms: float
    filter_interventions: int
    filter_intervention_rate: float
    fallback_count: int


def build_wave4_scenarios() -> Dict[str, ScenarioSpec]:
    scens = build_standard_scenarios()
    # Add adversarial sudden-crossing scenario (human suddenly accelerates across ego path)
    scens["sudden_cross_2"] = ScenarioSpec(
        name="sudden_cross_2",
        description="Pedestrians crossing closely in front of ego with high closing speed",
        initial_world=WorldState(
            ego=EgoState(x=-2.8, y=0.0, theta=0.0, v=0.7, radius=0.25),
            ego_goal=np.array([3.0, 0.0]),
            agents=(
                AgentState(
                    agent_id=0,
                    x=0.0,
                    y=-1.8,
                    vx=0.0,
                    vy=1.05,
                    gx=0.0,
                    gy=2.2,
                    radius=0.30,
                    v_pref=1.1,
                    v_max=1.3,
                ),
                AgentState(
                    agent_id=1,
                    x=1.4,
                    y=1.6,
                    vx=-0.1,
                    vy=-0.95,
                    gx=1.0,
                    gy=-2.2,
                    radius=0.30,
                    v_pref=1.05,
                    v_max=1.3,
                ),
            ),
        ),
        max_steps=85,
    )
    return scens


def main() -> None:
    scenarios = build_wave4_scenarios()
    selected = ["head_on_1", "crossing_2", "narrow_corridor_3", "sudden_cross_2", "circle_6"]
    sim_solver = ConvexORCAResponseSolver(
        ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, qp_backend="clarabel", polygon_sides=32)
    )

    def step_humans(world: WorldState, dt: float):
        nxt = []
        for ag in world.agents:
            sol = sim_solver.solve_agent(ag, world.agents, world.ego, world.static_obstacles, dt)
            nxt.append(ag.with_pos_vel(ag.pos + dt * sol.velocity, sol.velocity))
        return tuple(nxt)

    results: List[Wave4Metrics] = []
    for sname in selected:
        scen = scenarios[sname]
        base_cfg = StructuredSQPConfig(horizon=4, dt=scen.dt, upper_mode=UpperSolverMode.SQP_RTI)

        for method in ("Cpp-Bilevel-RTI", "MultiModal-Cpp-RTI", "SafetyFiltered-MultiModal-RTI"):
            if method == "Cpp-Bilevel-RTI":
                planner = CppBilevelInteractiveMPC(base_cfg)
                sfilter = None
            elif method == "MultiModal-Cpp-RTI":
                planner = MultiModalBilevelMPC(
                    ScenarioMPCConfig(base_mpc_config=base_cfg, max_joint_scenarios=3, use_cpp_backend=True)
                )
                sfilter = None
            else:
                planner = MultiModalBilevelMPC(
                    ScenarioMPCConfig(base_mpc_config=base_cfg, max_joint_scenarios=3, use_cpp_backend=True)
                )
                sfilter = IndependentSafetyFilter(SafetyFilterConfig())

            sim = StandaloneCrowdSim(scen, step_humans)
            world = sim.reset()
            times: List[float] = []
            min_swept = float("inf")
            interventions = 0
            fb_count = 0
            done, reached, collided = False, False, False

            while not done:
                prev_world = world
                if isinstance(planner, MultiModalBilevelMPC):
                    mm_plan = planner.plan(world)
                    mpc_plan = mm_plan.selected_plan
                    preds = mm_plan.predictions
                    step_ms = mm_plan.total_solve_time_ms
                else:
                    mpc_plan = planner.plan(world)
                    preds = None
                    step_ms = mpc_plan.diagnostics.solve_time_ms

                ctrl = mpc_plan.first_control
                if sfilter is not None:
                    frep = sfilter.filter_control(ctrl, world, scen.dt, mpc_plan=mpc_plan, multimodal_preds=preds)
                    ctrl = frep.filtered_control
                    if frep.action_modified:
                        interventions += 1
                    if frep.filter_status == "VERIFIED_BRAKING_FALLBACK":
                        fb_count += 1
                elif mpc_plan.diagnostics.fallback_triggered:
                    fb_count += 1

                times.append(step_ms)
                out = sim.step(ctrl)
                for a0, a1 in zip(prev_world.agents, out.world.agents):
                    d_sw, _ = swept_circle_pair_min_distance(
                        prev_world.ego.pos, out.world.ego.pos, a0.pos, a1.pos
                    )
                    min_swept = min(min_swept, d_sw - (out.world.ego.radius + a1.radius))
                world = out.world
                done = out.done
                reached = out.reached_goal
                collided = out.agent_collision or out.wall_collision

            arr = np.array(times, dtype=np.float64)
            m = Wave4Metrics(
                scenario=sname,
                method=method,
                reached_goal=reached,
                collision=collided,
                min_swept_clearance_m=float(min_swept),
                nav_time_s=len(times) * scen.dt,
                p50_ms=float(np.percentile(arr, 50)),
                p95_ms=float(np.percentile(arr, 95)),
                filter_interventions=interventions,
                filter_intervention_rate=interventions / max(1, len(times)),
                fallback_count=fb_count,
            )
            results.append(m)
            print(
                f"[{sname:18s}] {method:30s} | goal={int(m.reached_goal)} coll={int(m.collision)} "
                f"swept={m.min_swept_clearance_m:+.3f}m p50={m.p50_ms:5.2f}ms "
                f"p95={m.p95_ms:5.2f}ms filt={m.filter_interventions} fb={m.fallback_count}",
                flush=True,
            )

    os.makedirs("benchmarks/results", exist_ok=True)
    lines = [
        "# Wave 4 Benchmark Report (C++ RTI + Phase 3 Multi-Modal + Phase 4 Safety Filter)",
        "",
        "| Scenario | Method | Goal | Coll | MinSweptClear(m) | NavT(s) | P50(ms) | P95(ms) | FilterMod | FB |",
        "|---|---|:---:|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.scenario} | {r.method} | {'YES' if r.reached_goal else 'no'} | "
            f"{'YES' if r.collision else 'no'} | {r.min_swept_clearance_m:.3f} | "
            f"{r.nav_time_s:.2f} | {r.p50_ms:.2f} | {r.p95_ms:.2f} | "
            f"{r.filter_interventions} ({100*r.filter_intervention_rate:.1f}%) | {r.fallback_count} |"
        )
    md = "\n".join(lines) + "\n"
    with open("benchmarks/results/wave4_report.md", "w", encoding="utf-8") as f:
        f.write(md)
    with open("benchmarks/results/wave4_report.json", "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print("\n" + md)


if __name__ == "__main__":
    main()
