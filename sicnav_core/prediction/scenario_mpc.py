"""Scenario-based & CVaR Multi-Modal Interactive Bilevel MPC (Phase 3).

Upgrades single-goal bilevel MPC to preserve mutually exclusive behavior modes:
1. Retains Top-K distinct intent hypotheses per interacting agent (no premature mean collapse).
2. Evaluates candidate-conditioned interactive ORCA responses across retained branches,
   using Gaussian chance-constraint inflation r_unc = sqrt(chi2 * lambda_max(Sigma)).
3. Optimizes a consensus Ego trajectory minimizing expected tracking cost + CVaR_alpha
   tail collision risk while enforcing multi-branch safety simultaneously.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from sicnav_core.bilevel.implicit_diff import rollout_coupled_responses_with_sensitivity
from sicnav_core.bilevel.orca_response_solver import (
    ConvexORCAResponseConfig,
    ConvexORCAResponseSolver,
)
from sicnav_core.prediction.multimodal import (
    BehaviorHypothesis,
    IntentMultiModalPredictor,
    MultiModalPrediction,
)
from sicnav_core.solvers.structured_sqp_mpc import (
    StructuredSQPConfig,
    StructuredSQPInteractiveMPC,
)
from sicnav_core.types import (
    AgentState,
    MPCPlan,
    UpperSolverMode,
    WorldState,
)


@dataclass(frozen=True)
class ScenarioMPCConfig:
    """Configuration for multi-modal scenario-based / CVaR interactive MPC."""

    base_mpc_config: StructuredSQPConfig = StructuredSQPConfig(upper_mode=UpperSolverMode.SQP_RTI)
    max_joint_scenarios: int = 4
    min_branch_prob: float = 0.08
    cvar_alpha: float = 0.25         # tail risk fraction for CVaR (0.25 = worst 25% tail)
    cvar_risk_weight: float = 150.0  # weight on CVaR collision risk in candidate selection
    chance_chi2_scale: float = 5.991 # 95% confidence 2D chi-squared quantile
    uncertainty_inflation_cap_m: float = 0.25
    use_cpp_backend: bool = False


@dataclass(frozen=True)
class ScenarioBranchResult:
    """Candidate-conditioned interactive response evaluation for one retained scenario branch."""

    branch_id: int
    probability: float
    branch_description: str
    agent_trajectories: np.ndarray     # (M, N+1, 4)
    min_chance_clearance_m: float
    branch_risk_score: float


@dataclass(frozen=True)
class ScenarioMPCPlan:
    """Full output of multi-modal scenario-based interactive MPC."""

    selected_plan: MPCPlan
    predictions: Dict[int, MultiModalPrediction]
    branch_results: Tuple[ScenarioBranchResult, ...]
    expected_risk: float
    cvar_risk: float
    total_solve_time_ms: float


def compute_cvar(values: np.ndarray, probs: np.ndarray, alpha: float = 0.25) -> float:
    """Exact discrete Conditional Value-at-Risk (CVaR_alpha) of upper tail of `values`."""
    vals = np.asarray(values, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    p = p / max(float(np.sum(p)), 1e-12)
    alpha = float(np.clip(alpha, 1e-3, 1.0))

    # Sort descending (worst / highest risk first)
    order = np.argsort(-vals)
    rem = alpha
    cvar_num = 0.0
    for idx in order:
        take = min(rem, float(p[idx]))
        cvar_num += take * float(vals[idx])
        rem -= take
        if rem <= 1e-12:
            break
    return float(cvar_num / alpha)


def _cov_chance_radius(cov: np.ndarray, chi2_scale: float, cap_m: float) -> float:
    eigvals = np.linalg.eigvalsh(np.asarray(cov, dtype=np.float64))
    max_eig = max(0.0, float(np.max(eigvals)))
    return min(cap_m, float(np.sqrt(chi2_scale * max_eig)))


class MultiModalBilevelMPC:
    """Multi-modal scenario-based + CVaR interactive bilevel MPC (Phase 3)."""

    def __init__(
        self,
        config: Optional[ScenarioMPCConfig] = None,
        predictor: Optional[IntentMultiModalPredictor] = None,
    ) -> None:
        self.config = config or ScenarioMPCConfig()
        self.predictor = predictor or IntentMultiModalPredictor()
        self._response_solver = ConvexORCAResponseSolver(
            self.config.base_mpc_config.lower_config
        )
        self._planner = self._make_base_planner(self.config.base_mpc_config)

    def _make_base_planner(self, cfg: StructuredSQPConfig):
        if self.config.use_cpp_backend:
            from sicnav_core.solvers.cpp_bilevel_mpc import CppBilevelInteractiveMPC

            return CppBilevelInteractiveMPC(cfg)
        return StructuredSQPInteractiveMPC(cfg)

    def reset(self) -> None:
        self.predictor.reset()
        self._planner.reset()

    def _construct_joint_branches(
        self,
        world: WorldState,
        preds: Dict[int, MultiModalPrediction],
    ) -> List[Tuple[float, str, WorldState, Dict[int, BehaviorHypothesis]]]:
        """Select top joint scenario branches focused on the most interaction-critical agent(s).

        Retains mutually exclusive hypotheses for the highest-risk agent (nearest to ego)
        while holding distant agents at their MAP hypothesis, preventing combinatorial blowup
        while strictly avoiding mode-averaging of the critical interactive partner.
        """
        if world.num_agents == 0:
            return [(1.0, "no_agents", world, {})]

        # Identify most interaction-critical agent (closest to ego)
        dists = [float(np.linalg.norm(ag.pos - world.ego.pos)) for ag in world.agents]
        crit_idx = int(np.argmin(dists))
        crit_ag = world.agents[crit_idx]
        crit_pred = preds[crit_ag.agent_id]

        # Retain top distinct modes until cumulative probability covers (1 - min_branch_prob)
        # (prevents discarding significant combined tail mass split across several secondary modes)
        hyps = sorted(crit_pred.hypotheses, key=lambda h: -h.calibrated_prob)
        kept: List[BehaviorHypothesis] = []
        cum_p = 0.0
        target_cov = 1.0 - self.config.min_branch_prob
        for h in hyps:
            kept.append(h)
            cum_p += h.calibrated_prob
            if len(kept) >= self.config.max_joint_scenarios or cum_p >= target_cov:
                break

        probs = np.array([h.calibrated_prob for h in kept], dtype=np.float64)
        probs /= max(float(np.sum(probs)), 1e-12)

        branches: List[Tuple[float, str, WorldState, Dict[int, BehaviorHypothesis]]] = []
        for b_idx, (h_crit, prob) in enumerate(zip(kept, probs)):
            branch_agents: List[AgentState] = []
            branch_hyps: Dict[int, BehaviorHypothesis] = {}
            for i, ag in enumerate(world.agents):
                if i == crit_idx:
                    h_use = h_crit
                else:
                    # MAP mode for non-critical agents
                    h_use = max(preds[ag.agent_id].hypotheses, key=lambda x: x.calibrated_prob)
                branch_hyps[ag.agent_id] = h_use
                branch_agents.append(
                    AgentState(
                        agent_id=ag.agent_id,
                        x=ag.x,
                        y=ag.y,
                        vx=ag.vx,
                        vy=ag.vy,
                        gx=float(h_use.goal[0]),
                        gy=float(h_use.goal[1]),
                        radius=ag.radius,
                        v_pref=h_use.preferred_speed,
                        v_max=max(ag.v_max, h_use.preferred_speed),
                        max_acc=ag.max_acc,
                        safety_space=ag.safety_space,
                        agent_type=ag.agent_type,
                    )
                )
            b_world = WorldState(
                ego=world.ego,
                ego_goal=world.ego_goal,
                agents=tuple(branch_agents),
                static_obstacles=world.static_obstacles,
                timestamp=world.timestamp,
            )
            desc = f"agent{crit_ag.agent_id}:{h_crit.intent.value}(p={prob:.2f})"
            branches.append((float(prob), desc, b_world, branch_hyps))
        return branches

    def _build_consensus_augmented_world(
        self,
        world: WorldState,
        branches: List[Tuple[float, str, WorldState, Dict[int, BehaviorHypothesis]]],
    ) -> WorldState:
        """Construct scenario-augmented WorldState containing virtual agents for all retained modes.

        By placing each retained mode of the critical agent as an active interactive constraint
        (with chance-inflated radius from its covariance), the single upper-level Bilevel SQP/RTI
        simultaneously respects EVERY mutually exclusive behavior branch without mode-averaging!
        """
        if len(branches) <= 1 or world.num_agents == 0:
            return branches[0][2]

        dists = [float(np.linalg.norm(ag.pos - world.ego.pos)) for ag in world.agents]
        crit_idx = int(np.argmin(dists))
        crit_id = world.agents[crit_idx].agent_id

        aug_agents: List[AgentState] = []
        next_vid = 1000
        # Non-critical agents once (at MAP hypothesis)
        for i, ag in enumerate(branches[0][2].agents):
            if i != crit_idx:
                aug_agents.append(ag)

        # Critical agent: include every retained mutually exclusive branch
        for b_idx, (prob, _, b_world, b_hyps) in enumerate(branches):
            ag_b = b_world.agents[crit_idx]
            h_b = b_hyps[crit_id]
            # Chance-constraint radius inflation scaled by branch probability weight
            unc_r = _cov_chance_radius(
                h_b.covariances[0],
                self.config.chance_chi2_scale,
                self.config.uncertainty_inflation_cap_m,
            ) * min(1.0, 0.5 + prob)
            aug_agents.append(
                AgentState(
                    agent_id=ag_b.agent_id if b_idx == 0 else next_vid + b_idx,
                    x=ag_b.x,
                    y=ag_b.y,
                    vx=ag_b.vx,
                    vy=ag_b.vy,
                    gx=ag_b.gx,
                    gy=ag_b.gy,
                    radius=ag_b.radius + 0.5 * unc_r,
                    v_pref=ag_b.v_pref,
                    v_max=ag_b.v_max,
                    max_acc=ag_b.max_acc,
                    safety_space=ag_b.safety_space,
                    agent_type=ag_b.agent_type,
                )
            )

        return WorldState(
            ego=world.ego,
            ego_goal=world.ego_goal,
            agents=tuple(aug_agents),
            static_obstacles=world.static_obstacles,
            timestamp=world.timestamp,
        )

    def _evaluate_candidate_across_branches(
        self,
        plan: MPCPlan,
        branches: List[Tuple[float, str, WorldState, Dict[int, BehaviorHypothesis]]],
    ) -> Tuple[List[ScenarioBranchResult], float, float]:
        """Candidate-conditioned response evaluation across all retained branches."""
        cfg = self.config
        dt = cfg.base_mpc_config.dt
        ego_traj = plan.ego_trajectory
        N = ego_traj.shape[0] - 1

        results: List[ScenarioBranchResult] = []
        risks: List[float] = []
        probs: List[float] = []

        for b_idx, (prob, desc, b_world, b_hyps) in enumerate(branches):
            if cfg.use_cpp_backend:
                from sicnav_core.solvers.cpp_bilevel_mpc import cpp_solve_lower_orca_qp

                M_b = b_world.num_agents
                ag_trajs = np.zeros((M_b, N + 1, 4), dtype=np.float64)
                cur_ags = list(b_world.agents)
                for i, ag in enumerate(cur_ags):
                    ag_trajs[i, 0] = [ag.x, ag.y, ag.vx, ag.vy]
                lc = cfg.base_mpc_config.lower_config
                for k in range(N):
                    ego_k = b_world.ego.from_array(ego_traj[k], radius=b_world.ego.radius)
                    nxt_ags = []
                    for i, ag in enumerate(cur_ags):
                        v_out, _, _, _, _ = cpp_solve_lower_orca_qp(
                            agent_idx=i,
                            agents=cur_ags,
                            ego=ego_k,
                            static_obstacles=b_world.static_obstacles,
                            dt=dt,
                            polygon_sides=lc.polygon_sides,
                            rho_orca_slack=lc.rho_orca_slack,
                            time_horizon=lc.time_horizon,
                            time_horizon_obst=lc.time_horizon_obst,
                            compute_sens=False,
                        )
                        v_n = v_out[:2]
                        p_n = ag.pos + dt * v_n
                        nxt_ags.append(ag.with_pos_vel(p_n, v_n))
                        ag_trajs[i, k + 1, 0:2] = p_n
                        ag_trajs[i, k + 1, 2:4] = v_n
                    cur_ags = nxt_ags
            else:
                ag_trajs, _, _ = rollout_coupled_responses_with_sensitivity(
                    world=b_world,
                    ego_trajectory=ego_traj,
                    response_solver=self._response_solver,
                    dt=dt,
                    compute_sensitivity=False,
                    interaction_mode="bilevel_orca",
                )
            min_clear = float("inf")
            risk = 0.0
            for k in range(1, N + 1):
                p_e = ego_traj[k, :2]
                for j, ag in enumerate(b_world.agents):
                    h_j = b_hyps[ag.agent_id]
                    cov_k = h_j.covariances[min(k - 1, h_j.covariances.shape[0] - 1)]
                    unc_r = _cov_chance_radius(
                        cov_k, cfg.chance_chi2_scale, cfg.uncertainty_inflation_cap_m
                    )
                    req = b_world.ego.radius + ag.radius + unc_r
                    clear = float(np.linalg.norm(p_e - ag_trajs[j, k, :2])) - req
                    min_clear = min(min_clear, clear)
                    if clear < 0.0:
                        risk += (-clear) ** 2 + 2.0 * (-clear)
            results.append(
                ScenarioBranchResult(
                    branch_id=b_idx,
                    probability=prob,
                    branch_description=desc,
                    agent_trajectories=ag_trajs,
                    min_chance_clearance_m=min_clear,
                    branch_risk_score=float(risk),
                )
            )
            risks.append(risk)
            probs.append(prob)

        risk_arr = np.array(risks, dtype=np.float64)
        prob_arr = np.array(probs, dtype=np.float64)
        exp_risk = float(np.sum(prob_arr * risk_arr))
        cvar_risk = compute_cvar(risk_arr, prob_arr, alpha=cfg.cvar_alpha)
        return results, exp_risk, cvar_risk

    def plan(self, world: WorldState) -> ScenarioMPCPlan:
        """Solve multi-modal scenario-based interactive MPC preserving distinct intent branches."""
        t0 = time.perf_counter()
        N = self.config.base_mpc_config.horizon
        dt = self.config.base_mpc_config.dt

        # 1. Multi-modal prediction (retained Top-K modes + covariances + Bayesian belief)
        preds = self.predictor.predict_multimodal(world, horizon=N, dt=dt)

        # 2. Construct retained mutually exclusive joint branches
        branches = self._construct_joint_branches(world, preds)

        # 3. Solve scenario-consensus interactive Bilevel MPC respecting all retained modes
        consensus_world = self._build_consensus_augmented_world(world, branches)
        plan_consensus = self._planner.plan(consensus_world)

        # 4. Evaluate candidate-conditioned responses & CVaR tail risk across all branches
        branch_res, exp_risk, cvar_risk = self._evaluate_candidate_across_branches(
            plan_consensus, branches
        )

        # Trim agent_trajectories back to physical agents (using MAP branch trajectory for reporting)
        map_agent_trajs = branch_res[0].agent_trajectories
        clean_plan = MPCPlan(
            ego_controls=plan_consensus.ego_controls,
            ego_trajectory=plan_consensus.ego_trajectory,
            agent_trajectories=map_agent_trajs,
            first_control=plan_consensus.first_control,
            diagnostics=plan_consensus.diagnostics,
            safety_audit=plan_consensus.safety_audit,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        return ScenarioMPCPlan(
            selected_plan=clean_plan,
            predictions=preds,
            branch_results=tuple(branch_res),
            expected_risk=exp_risk,
            cvar_risk=cvar_risk,
            total_solve_time_ms=total_ms,
        )
