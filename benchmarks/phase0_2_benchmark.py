"""Phase 0-2 Unified Benchmark: Monolithic KKT-IPOPT vs Structured Bilevel SQP/RTI vs CVMM.

Evaluates all 5 methods on identical deterministic closed-loop scenarios (N=1,2,3,4,6 humans,
including static walls):
  1. MPC-CVMM               (non-interactive constant-velocity baseline)
  2. Monolithic-KKT-IPOPT   (Phase 0 reference: CasADi + IPOPT monolithic KKT-NLP)
  3. Bilevel-QP-SQP         (Phase 2: polygonized QP lower-level + KKT implicit diff + SQP)
  4. Bilevel-QP-RTI         (Phase 2: real-time iteration SQP-RTI)
  5. Bilevel-SOCP-SQP       (Phase 2: exact speed-circle SOCP lower-level comparison)

Outputs P50/P95/P99 latency, worst 4-way KKT residuals, collision rate, minimum clearances,
goal success rate, fallback rate, and writes Markdown + JSON reports.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from typing import Dict, List, Tuple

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
from sicnav_core.solvers.cpp_bilevel_mpc import CppBilevelInteractiveMPC
from sicnav_core.solvers.monolithic_kkt_ipopt import (
    MonolithicKKTIPOPTBaseline,
    MonolithicKKTIPOPTConfig,
)
from sicnav_core.solvers.structured_sqp_mpc import (
    StructuredSQPConfig,
    StructuredSQPInteractiveMPC,
)
from sicnav_core.types import LowerLevelMode, UpperSolverMode, WorldState


@dataclass
class EpisodeMetrics:
    method: str
    scenario: str
    num_humans: int
    steps: int
    nav_time_s: float
    reached_goal: bool
    agent_collision: bool
    wall_collision: bool
    min_agent_clearance_m: float
    min_wall_clearance_m: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    worst_kkt_primal: float
    worst_kkt_dual: float
    worst_kkt_stat: float
    worst_kkt_comp: float
    fallback_rate: float
    safety_audit_pass_rate: float
    max_slack_used: float


def make_human_stepper() -> Tuple[ConvexORCAResponseSolver, object]:
    """Ground-truth interactive ORCA human policy for closed-loop evaluation."""
    sim_solver = ConvexORCAResponseSolver(
        ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, qp_backend="clarabel", polygon_sides=32)
    )

    def step_humans(world: WorldState, dt: float):
        next_ags = []
        for ag in world.agents:
            sol = sim_solver.solve_agent(ag, world.agents, world.ego, world.static_obstacles, dt)
            next_ags.append(ag.with_pos_vel(ag.pos + dt * sol.velocity, sol.velocity))
        return tuple(next_ags)

    return sim_solver, step_humans


def build_planners(dt: float, include_ipopt: bool = True, ipopt_max_iter: int = 80) -> Dict[str, object]:
    planners: Dict[str, object] = {
        "MPC-CVMM": StructuredSQPInteractiveMPC(
            StructuredSQPConfig(
                horizon=4,
                dt=dt,
                upper_mode=UpperSolverMode.SQP,
                interaction_mode="cvmm",
            )
        ),
        "Bilevel-QP-SQP": StructuredSQPInteractiveMPC(
            StructuredSQPConfig(
                horizon=4,
                dt=dt,
                upper_mode=UpperSolverMode.SQP,
                interaction_mode="bilevel_orca",
                lower_config=ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, qp_backend="clarabel", polygon_sides=16),
            )
        ),
        "Bilevel-QP-RTI": StructuredSQPInteractiveMPC(
            StructuredSQPConfig(
                horizon=4,
                dt=dt,
                upper_mode=UpperSolverMode.SQP_RTI,
                interaction_mode="bilevel_orca",
                lower_config=ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, qp_backend="clarabel", polygon_sides=16),
            )
        ),
        "Bilevel-SOCP-SQP": StructuredSQPInteractiveMPC(
            StructuredSQPConfig(
                horizon=4,
                dt=dt,
                upper_mode=UpperSolverMode.SQP,
                interaction_mode="bilevel_orca",
                lower_config=ConvexORCAResponseConfig(mode=LowerLevelMode.SOCP_EXACT, qp_backend="clarabel"),
            )
        ),
        "Cpp-Bilevel-QP-SQP": CppBilevelInteractiveMPC(
            StructuredSQPConfig(
                horizon=4,
                dt=dt,
                upper_mode=UpperSolverMode.SQP,
                interaction_mode="bilevel_orca",
                lower_config=ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, polygon_sides=16),
            )
        ),
        "Cpp-Bilevel-QP-RTI": CppBilevelInteractiveMPC(
            StructuredSQPConfig(
                horizon=4,
                dt=dt,
                upper_mode=UpperSolverMode.SQP_RTI,
                interaction_mode="bilevel_orca",
                lower_config=ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, polygon_sides=16),
            )
        ),
    }
    if include_ipopt:
        planners["Monolithic-KKT-IPOPT"] = MonolithicKKTIPOPTBaseline(
            MonolithicKKTIPOPTConfig(horizon=4, dt=dt, ipopt_max_iter=ipopt_max_iter)
        )
    return planners


def run_episode(method_name: str, planner: object, scen: ScenarioSpec, step_humans) -> EpisodeMetrics:
    planner.reset()
    sim = StandaloneCrowdSim(scen, step_humans)
    world = sim.reset()

    solve_times: List[float] = []
    min_ag_clear = float("inf")
    min_wall_clear = float("inf")
    worst_prim = 0.0
    worst_dual = 0.0
    worst_stat = 0.0
    worst_comp = 0.0
    fb_count = 0
    safe_pass_count = 0
    max_slack = 0.0

    done = False
    reached = False
    ag_coll = False
    wall_coll = False

    while not done:
        plan = planner.plan(world)
        diag = plan.diagnostics
        audit = plan.safety_audit

        solve_times.append(diag.solve_time_ms)
        worst_prim = max(worst_prim, diag.worst_lower_kkt.primal_inf)
        worst_dual = max(worst_dual, diag.worst_lower_kkt.dual_inf)
        worst_stat = max(worst_stat, diag.worst_lower_kkt.stationarity_inf)
        worst_comp = max(worst_comp, diag.worst_lower_kkt.complementarity_inf)
        if diag.fallback_triggered:
            fb_count += 1
        if audit.passed:
            safe_pass_count += 1
        max_slack = max(max_slack, audit.slack_used_max)

        out = sim.step(plan.first_control)
        world = out.world
        min_ag_clear = min(min_ag_clear, out.min_agent_clearance)
        min_wall_clear = min(min_wall_clear, out.min_wall_clearance)
        done = out.done
        reached = out.reached_goal
        ag_coll = out.agent_collision
        wall_coll = out.wall_collision

    times = np.array(solve_times, dtype=np.float64)
    n_steps = len(solve_times)
    return EpisodeMetrics(
        method=method_name,
        scenario=scen.name,
        num_humans=scen.initial_world.num_agents,
        steps=n_steps,
        nav_time_s=n_steps * scen.dt,
        reached_goal=reached,
        agent_collision=ag_coll,
        wall_collision=wall_coll,
        min_agent_clearance_m=min_ag_clear,
        min_wall_clearance_m=min_wall_clear if np.isfinite(min_wall_clear) else 999.0,
        p50_ms=float(np.percentile(times, 50)),
        p95_ms=float(np.percentile(times, 95)),
        p99_ms=float(np.percentile(times, 99)),
        mean_ms=float(np.mean(times)),
        worst_kkt_primal=worst_prim,
        worst_kkt_dual=worst_dual,
        worst_kkt_stat=worst_stat,
        worst_kkt_comp=worst_comp,
        fallback_rate=fb_count / max(1, n_steps),
        safety_audit_pass_rate=safe_pass_count / max(1, n_steps),
        max_slack_used=max_slack,
    )


def format_markdown_report(results: List[EpisodeMetrics]) -> str:
    lines = [
        "# Phase 0–2 Interactive MPC Benchmark Report",
        "",
        "## Per-Scenario Comparison",
        "",
        "| Scenario | N | Method | Goal | Coll | MinClear(m) | NavT(s) | P50(ms) | P95(ms) | P99(ms) | MaxKKT | FB% | AuditPass% |",
        "|---|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        max_kkt = max(r.worst_kkt_primal, r.worst_kkt_dual, r.worst_kkt_stat, r.worst_kkt_comp)
        coll_str = "YES" if (r.agent_collision or r.wall_collision) else "no"
        goal_str = "YES" if r.reached_goal else "no"
        lines.append(
            f"| {r.scenario} | {r.num_humans} | {r.method} | {goal_str} | {coll_str} | "
            f"{r.min_agent_clearance_m:.3f} | {r.nav_time_s:.2f} | "
            f"{r.p50_ms:.2f} | {r.p95_ms:.2f} | {r.p99_ms:.2f} | "
            f"{max_kkt:.2e} | {100*r.fallback_rate:.1f}% | {100*r.safety_audit_pass_rate:.1f}% |"
        )

    lines.extend(["", "## Aggregate Summary by Method", ""])
    lines.append(
        "| Method | Success | Collision | Mean P50(ms) | Max P95(ms) | Max P99(ms) | Worst KKT | Mean FB% |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

    methods = []
    for r in results:
        if r.method not in methods:
            methods.append(r.method)

    for m in methods:
        sub = [r for r in results if r.method == m]
        succ = sum(1 for r in sub if r.reached_goal)
        coll = sum(1 for r in sub if r.agent_collision or r.wall_collision)
        mean_p50 = float(np.mean([r.p50_ms for r in sub]))
        max_p95 = float(np.max([r.p95_ms for r in sub]))
        max_p99 = float(np.max([r.p99_ms for r in sub]))
        w_kkt = max(
            max(r.worst_kkt_primal, r.worst_kkt_dual, r.worst_kkt_stat, r.worst_kkt_comp)
            for r in sub
        )
        mean_fb = float(np.mean([r.fallback_rate for r in sub]))
        lines.append(
            f"| {m} | {succ}/{len(sub)} | {coll}/{len(sub)} | "
            f"{mean_p50:.2f} | {max_p95:.2f} | {max_p99:.2f} | {w_kkt:.2e} | {100*mean_fb:.1f}% |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 0-2 SICNav benchmark.")
    parser.add_argument("--scenarios", nargs="*", default=None, help="Subset of scenario names to run.")
    parser.add_argument("--no-ipopt", action="store_true", help="Skip slow monolithic IPOPT baseline.")
    parser.add_argument("--ipopt-max-humans", type=int, default=3, help="Max humans for monolithic IPOPT (MPCC scales poorly).")
    parser.add_argument("--ipopt-max-iter", type=int, default=80, help="IPOPT max iterations for monolithic baseline.")
    parser.add_argument("--out-dir", type=str, default="benchmarks/results")
    args = parser.parse_args()

    all_scenarios = build_standard_scenarios()
    selected_names = args.scenarios if args.scenarios else list(all_scenarios.keys())
    _, step_humans = make_human_stepper()

    results: List[EpisodeMetrics] = []
    for name in selected_names:
        scen = all_scenarios[name]
        include_ipopt = (not args.no_ipopt) and (scen.initial_world.num_agents <= args.ipopt_max_humans)
        planners = build_planners(scen.dt, include_ipopt=include_ipopt, ipopt_max_iter=args.ipopt_max_iter)
        for m_name, planner in planners.items():
            metrics = run_episode(m_name, planner, scen, step_humans)
            results.append(metrics)
            print(
                f"[{scen.name:18s}] {m_name:22s} | goal={int(metrics.reached_goal)} "
                f"coll={int(metrics.agent_collision or metrics.wall_collision)} "
                f"clear={metrics.min_agent_clearance_m:+.3f}m "
                f"p50={metrics.p50_ms:6.2f}ms p95={metrics.p95_ms:6.2f}ms "
                f"kkt={max(metrics.worst_kkt_primal, metrics.worst_kkt_dual, metrics.worst_kkt_stat, metrics.worst_kkt_comp):.1e}",
                flush=True,
            )

    os.makedirs(args.out_dir, exist_ok=True)
    md = format_markdown_report(results)
    md_path = os.path.join(args.out_dir, "phase0_2_report.md")
    json_path = os.path.join(args.out_dir, "phase0_2_report.json")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2)

    print("\n" + md)
    print(f"Saved report to {md_path} and {json_path}")


if __name__ == "__main__":
    main()
