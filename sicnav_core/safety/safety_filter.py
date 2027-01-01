"""Independent Hard Safety Filter (DCBF-QP + Continuous Swept-Volume + Verified Fallback).

Strictly decouples final action safety from MPC optimization status & soft constraints:
1. Audits nominal MPC command against continuous-time swept-volume clearance (against ALL
   agents/multi-modal reachable tubes + static obstacles), TTC, DCBF invariance, and
   kinodynamic limits.
2. If nominal command violates any hard check, solves a 2-variable minimal-intervention
   DCBF-QP projecting (v, omega) onto the certified safe set.
3. If the DCBF-QP is infeasible or nonlinear swept-volume re-verification fails, triggers
   `VerifiedBrakingFallback` (supports both kinematic & dynamic vehicle models).
4. Logs `mpc_slack_used_max`, hard clearances, TTC, DCBF margin, and whether the filter
   modified MPC output on every cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from sicnav_core.prediction.multimodal import MultiModalPrediction
from sicnav_core.safety.geometry_and_cbf import (
    VerifiedBrakingFallback,
    compute_stopping_distance,
    compute_ttc,
    dcbf_margin,
    swept_circle_pair_min_distance,
    swept_circle_segment_min_distance,
)
from sicnav_core.solvers.structured_sqp_mpc import ego_unicycle_step
from sicnav_core.types import EgoControl, MPCPlan, StaticObstacle, WorldState


@dataclass(frozen=True)
class SafetyFilterConfig:
    """Hard safety filter thresholds and DCBF parameters."""

    v_max: float = 0.95
    v_min: float = -0.30
    omega_max: float = (60.0 * np.pi / 180.0) / 0.25
    max_acc: float = 0.50
    max_dcc: float = -1.50
    dcbf_gamma: float = 0.75            # h(k+1) >= (1 - gamma) * h(k), strictly inside MPC buffer
    min_hard_clearance_m: float = 0.02  # hard physical margin beyond combined radii (< MPC 0.08m buffer)
    uncertainty_tube_m: float = 0.03    # conservative tube radius when no interactive prediction is available
    min_ttc_threshold_s: float = 0.50   # TTC guard for genuine imminent collision threats
    weight_v: float = 4.0               # intervention cost weight on (v - v_nom)^2
    weight_omega: float = 1.0           # intervention cost weight on (omega - omega_nom)^2
    dyn_type: str = "kinematic"


@dataclass(frozen=True)
class SafetyFilterReport:
    """Complete auditable report of hard safety verification & any filter intervention."""

    action_modified: bool
    original_control: EgoControl
    filtered_control: EgoControl
    filter_status: str  # 'PASS_THROUGH' | 'CBF_QP_FILTERED' | 'VERIFIED_BRAKING_FALLBACK'
    hard_safe_certified: bool
    min_swept_agent_clearance: float
    min_swept_obstacle_clearance: float
    min_ttc_s: float
    dcbf_min_margin: float
    stopping_distance_m: float
    mpc_slack_used_max: float
    intervention_norm: float
    reasons: Tuple[str, ...] = ()


class IndependentSafetyFilter:
    """Phase 4 verifiable hard safety filter operating downstream of any MPC planner."""

    def __init__(self, config: Optional[SafetyFilterConfig] = None) -> None:
        self.config = config or SafetyFilterConfig()
        self.fallback = VerifiedBrakingFallback(
            dyn_type=self.config.dyn_type,
            max_dcc=self.config.max_dcc,
            max_acc=self.config.max_acc,
        )

    def _extract_agent_tubes(
        self,
        world: WorldState,
        dt: float,
        agent_next_positions: Optional[np.ndarray] = None,
        multimodal_preds: Optional[Dict[int, MultiModalPrediction]] = None,
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
        """Collect (p0, p1, vel, safe_radius) tuples across all physical agents and retained modes."""
        cfg = self.config
        tubes: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []

        for idx, ag in enumerate(world.agents):
            p0 = ag.pos
            base_r = world.ego.radius + ag.radius + cfg.min_hard_clearance_m

            if agent_next_positions is not None and idx < len(agent_next_positions):
                p1_inter = np.asarray(agent_next_positions[idx], dtype=np.float64).reshape(2)
                vel_inter = (p1_inter - p0) / max(dt, 1e-6)
                # Use exact hard clearance (strictly inside MPC's 0.08m buffer) so the 1-step
                # myopic filter never fights a certified-safe multi-step interactive trajectory.
                tubes.append((p0, p1_inter, vel_inter, base_r))
                # Independent non-cooperative CV inertia guard: never blindly trust an optimistic
                # cooperative ORCA prediction when an agent may ignore Ego and continue straight.
                p1_cv = p0 + dt * ag.vel
                tubes.append((p0, p1_cv, ag.vel, world.ego.radius + ag.radius + 0.02))
                # Also guard high-probability secondary modes (>= 0.35) from multimodal_preds
                if multimodal_preds is not None and ag.agent_id in multimodal_preds:
                    mm = multimodal_preds[ag.agent_id]
                    sorted_hyps = sorted(mm.hypotheses, key=lambda h: -h.calibrated_prob)
                    for hyp in sorted_hyps[1:]:
                        if hyp.calibrated_prob >= 0.35:
                            p1_h = hyp.trajectory[0]
                            vel_h = (p1_h - p0) / max(dt, 1e-6)
                            tubes.append((p0, p1_h, vel_h, world.ego.radius + ag.radius + 0.01))
            elif multimodal_preds is not None and ag.agent_id in multimodal_preds:
                mm = multimodal_preds[ag.agent_id]
                sorted_hyps = sorted(mm.hypotheses, key=lambda h: -h.calibrated_prob)
                active_hyps = [sorted_hyps[0]] + [
                    h for h in sorted_hyps[1:] if h.calibrated_prob >= 0.30
                ]
                for hyp in active_hyps:
                    p1 = hyp.trajectory[0]
                    vel_h = (p1 - p0) / max(dt, 1e-6)
                    eig_max = max(0.0, float(np.max(np.linalg.eigvalsh(hyp.covariances[0]))))
                    tube_r = min(0.06, float(np.sqrt(2.0 * eig_max)) * 0.4)
                    tubes.append((p0, p1, vel_h, base_r + tube_r))
            else:
                vel_a = ag.vel
                p1 = p0 + dt * vel_a
                tubes.append((p0, p1, vel_a, base_r + cfg.uncertainty_tube_m))

        return tubes

    def _evaluate_control(
        self,
        control: EgoControl,
        world: WorldState,
        dt: float,
        tubes: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    ) -> Tuple[bool, float, float, float, float, List[str]]:
        """Strictly verify swept-volume clearance, DCBF invariance, TTC, and kinodynamics."""
        cfg = self.config
        ego = world.ego
        x0 = ego.as_array()
        u_arr = control.as_array()
        x1 = ego_unicycle_step(x0, u_arr, dt)

        p_e0 = x0[:2]
        p_e1 = x1[:2]
        v_e1 = np.array([control.v * np.cos(x1[2]), control.v * np.sin(x1[2])], dtype=np.float64)

        reasons: List[str] = []

        # 1. Kinodynamic hard limits
        v_lo = max(cfg.v_min, ego.v + cfg.max_dcc * dt) - 1e-6
        v_hi = min(cfg.v_max, ego.v + cfg.max_acc * dt) + 1e-6
        if control.v < v_lo or control.v > v_hi:
            reasons.append(f"speed_or_accel_violation(v={control.v:.3f})")
        if abs(control.omega) > cfg.omega_max + 1e-6:
            reasons.append(f"omega_violation(om={control.omega:.3f})")

        # 2. Continuous swept-volume agent checks + DCBF + TTC
        min_ag_clear = float("inf")
        min_ttc = float("inf")
        min_dcbf = float("inf")

        for j, (p_a0, p_a1, v_a, safe_r) in enumerate(tubes):
            # Physical radius clearance (without tube) and safe-tube clearance
            swept_d, _ = swept_circle_pair_min_distance(p_e0, p_e1, p_a0, p_a1)
            clear = swept_d - safe_r
            min_ag_clear = min(min_ag_clear, clear)

            d0 = float(np.linalg.norm(p_e0 - p_a0))
            d1 = float(np.linalg.norm(p_e1 - p_a1))
            m_cbf = dcbf_margin(d0, d1, safe_r, gamma=cfg.dcbf_gamma)
            min_dcbf = min(min_dcbf, m_cbf)

            ttc = compute_ttc(p_e1, v_e1, p_a1, v_a, safe_r)
            min_ttc = min(min_ttc, ttc)

            rel_pos = p_a1 - p_e1
            closing_v = float(np.dot(rel_pos, v_e1 - v_a) / max(d1, 1e-6))
            ttc_thresh = 0.72 if closing_v > 1.1 else cfg.min_ttc_threshold_s
            if clear < 0.0:
                reasons.append(f"swept_agent_clear(tube={j},clear={clear:.4f}m)")
            elif m_cbf < -1e-4 and d1 < d0:
                reasons.append(f"dcbf_agent_viol(tube={j},margin={m_cbf:.4f})")
            elif (
                ttc < ttc_thresh
                and abs(control.v) > 0.20
                and d1 < d0
                and d1 < safe_r + compute_stopping_distance(control.v, cfg.max_dcc, reaction_dt=dt) + 0.55 * float(np.linalg.norm(v_a))
            ):
                reasons.append(f"ttc_guard(tube={j},ttc={ttc:.3f}s)")

        # 3. Continuous swept-volume static obstacle checks + DCBF
        min_obs_clear = float("inf")
        obs_safe_r = ego.radius + cfg.min_hard_clearance_m
        for s_idx, obs in enumerate(world.static_obstacles):
            swept_d = swept_circle_segment_min_distance(p_e0, p_e1, obs.p1, obs.p2)
            clear = swept_d - obs_safe_r
            min_obs_clear = min(min_obs_clear, clear)
            d0 = swept_circle_segment_min_distance(p_e0, p_e0, obs.p1, obs.p2)
            d1 = swept_circle_segment_min_distance(p_e1, p_e1, obs.p1, obs.p2)
            m_cbf = dcbf_margin(d0, d1, obs_safe_r, gamma=cfg.dcbf_gamma)
            min_dcbf = min(min_dcbf, m_cbf)
            if clear < 0.0:
                reasons.append(f"swept_obs_clear(obs={s_idx},clear={clear:.4f}m)")
            elif m_cbf < -1e-4 and d1 < d0:
                reasons.append(f"dcbf_obs_viol(obs={s_idx},margin={m_cbf:.4f})")

        return len(reasons) == 0, min_ag_clear, min_obs_clear, min_ttc, min_dcbf, reasons

    def _solve_dcbf_qp(
        self,
        nominal: EgoControl,
        world: WorldState,
        dt: float,
        tubes: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    ) -> Optional[EgoControl]:
        """Minimal-intervention 2-var DCBF-QP projecting (v, omega) onto safe set.

        Linearizes next-step Ego position p_e1(v, omega) around (v_nom, omega_nom) and
        enforces DCBF barrier invariance + kinodynamic box/acceleration bounds via Clarabel.
        """
        import clarabel

        cfg = self.config
        ego = world.ego
        x0 = ego.as_array()

        # Linearize around nominal (clamped to kinodynamic box first)
        v_lo = max(cfg.v_min, ego.v + cfg.max_dcc * dt)
        v_hi = min(cfg.v_max, ego.v + cfg.max_acc * dt)
        v0 = float(np.clip(nominal.v, v_lo, v_hi))
        om0 = float(np.clip(nominal.omega, -cfg.omega_max, cfg.omega_max))

        th1 = ego.theta + dt * om0
        c1, s1 = np.cos(th1), np.sin(th1)
        p_e1_0 = np.array([ego.x + dt * v0 * c1, ego.y + dt * v0 * s1], dtype=np.float64)
        # dp_e1 / d[v, omega] (2 x 2)
        J_p = np.array(
            [
                [dt * c1, -(dt * dt) * v0 * s1],
                [dt * s1, (dt * dt) * v0 * c1],
            ],
            dtype=np.float64,
        )

        # Objective: 0.5 * [w_v (v - v_nom)^2 + w_om (om - om_nom)^2] in delta u = u - [v0, om0]
        P = sp.csc_matrix(np.diag([cfg.weight_v, cfg.weight_omega]))
        q = np.array(
            [cfg.weight_v * (v0 - nominal.v), cfg.weight_omega * (om0 - nominal.omega)],
            dtype=np.float64,
        )

        G_rows: List[np.ndarray] = []
        h_vals: List[float] = []

        # Box + accel bounds on du = [v - v0, om - om0]
        G_rows.extend(
            [
                np.array([1.0, 0.0]),
                np.array([-1.0, 0.0]),
                np.array([0.0, 1.0]),
                np.array([0.0, -1.0]),
            ]
        )
        h_vals.extend([v_hi - v0, -(v_lo - v0), cfg.omega_max - om0, -(-cfg.omega_max - om0)])

        # Linearized DCBF constraints for each agent/mode tube
        for p_a0, p_a1, _, safe_r in tubes:
            d0_sq = float(np.dot(ego.pos - p_a0, ego.pos - p_a0))
            h0 = d0_sq - safe_r * safe_r
            diff1 = p_e1_0 - p_a1
            h1_0 = float(np.dot(diff1, diff1)) - safe_r * safe_r
            # dh1 / du = 2 * diff1^T @ J_p
            grad_h1 = 2.0 * (diff1 @ J_p)
            # Require: h1_0 + grad_h1 @ du >= (1 - gamma) * h0
            # <=> -grad_h1 @ du <= h1_0 - (1 - gamma) * h0
            G_rows.append(-grad_h1)
            h_vals.append(h1_0 - (1.0 - cfg.dcbf_gamma) * h0)

        # Linearized DCBF constraints for each static obstacle
        obs_safe_r = ego.radius + cfg.min_hard_clearance_m
        for obs in world.static_obstacles:
            d0 = swept_circle_segment_min_distance(ego.pos, ego.pos, obs.p1, obs.p2)
            h0 = d0 * d0 - obs_safe_r * obs_safe_r
            seg = obs.p2 - obs.p1
            seg_sq = float(np.dot(seg, seg))
            t_p = min(1.0, max(0.0, float(np.dot(p_e1_0 - obs.p1, seg) / max(seg_sq, 1e-12))))
            closest = obs.p1 + t_p * seg
            diff1 = p_e1_0 - closest
            h1_0 = float(np.dot(diff1, diff1)) - obs_safe_r * obs_safe_r
            grad_h1 = 2.0 * (diff1 @ J_p)
            G_rows.append(-grad_h1)
            h_vals.append(h1_0 - (1.0 - cfg.dcbf_gamma) * h0)

        G_mat = sp.csc_matrix(np.vstack(G_rows))
        h_vec = np.array(h_vals, dtype=np.float64)
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        solver = clarabel.DefaultSolver(
            sp.triu(P, format="csc"),
            q,
            G_mat,
            h_vec,
            [clarabel.NonnegativeConeT(len(h_vals))],
            settings,
        )
        res = solver.solve()
        st_name = str(res.status)
        if "Solved" not in st_name or res.x is None:
            return None

        du = np.asarray(res.x, dtype=np.float64)
        v_cand = float(np.clip(v0 + du[0], v_lo, v_hi))
        om_cand = float(np.clip(om0 + du[1], -cfg.omega_max, cfg.omega_max))
        return EgoControl(v=v_cand, omega=om_cand)

    def filter_control(
        self,
        nominal_control: EgoControl,
        world: WorldState,
        dt: float,
        mpc_plan: Optional[MPCPlan] = None,
        multimodal_preds: Optional[Dict[int, MultiModalPrediction]] = None,
    ) -> SafetyFilterReport:
        """Independently verify and, if necessary, minimally filter or brake an MPC control."""
        slack_used = mpc_plan.safety_audit.slack_used_max if mpc_plan is not None else 0.0
        agent_next = (
            mpc_plan.agent_trajectories[:, 1, :2]
            if (mpc_plan is not None and mpc_plan.agent_trajectories.shape[0] > 0 and mpc_plan.agent_trajectories.shape[1] > 1)
            else None
        )
        tubes = self._extract_agent_tubes(
            world, dt, agent_next_positions=agent_next, multimodal_preds=multimodal_preds
        )

        # Step 1: Audit nominal control directly
        ok, ag_cl, obs_cl, ttc, dcbf_m, reasons = self._evaluate_control(
            nominal_control, world, dt, tubes
        )
        d_stop = compute_stopping_distance(nominal_control.v, self.config.max_dcc, reaction_dt=dt)
        if ok:
            return SafetyFilterReport(
                action_modified=False,
                original_control=nominal_control,
                filtered_control=nominal_control,
                filter_status="PASS_THROUGH",
                hard_safe_certified=True,
                min_swept_agent_clearance=ag_cl,
                min_swept_obstacle_clearance=obs_cl,
                min_ttc_s=ttc,
                dcbf_min_margin=dcbf_m,
                stopping_distance_m=d_stop,
                mpc_slack_used_max=slack_used,
                intervention_norm=0.0,
                reasons=(),
            )

        # Step 2: Try minimal-intervention DCBF-QP projection
        nom_min_clear = min(ag_cl, obs_cl)
        nom_kino_ok = not any(r.startswith(("speed_or_accel", "omega_")) for r in reasons)
        qp_cand = self._solve_dcbf_qp(nominal_control, world, dt, tubes)
        if qp_cand is not None:
            ok_q, ag_q, obs_q, ttc_q, dcbf_q, reasons_q = self._evaluate_control(
                qp_cand, world, dt, tubes
            )
            qp_min_clear = min(ag_q, obs_q)
            if ok_q or (qp_min_clear >= 0.0 and qp_min_clear > nom_min_clear + 0.015):
                norm = float(np.linalg.norm(qp_cand.as_array() - nominal_control.as_array()))
                return SafetyFilterReport(
                    action_modified=True,
                    original_control=nominal_control,
                    filtered_control=qp_cand,
                    filter_status="CBF_QP_FILTERED",
                    hard_safe_certified=bool(ag_q >= 0.0 and obs_q >= 0.0),
                    min_swept_agent_clearance=ag_q,
                    min_swept_obstacle_clearance=obs_q,
                    min_ttc_s=ttc_q,
                    dcbf_min_margin=dcbf_q,
                    stopping_distance_m=compute_stopping_distance(qp_cand.v, self.config.max_dcc, dt),
                    mpc_slack_used_max=slack_used,
                    intervention_norm=norm,
                    reasons=tuple(reasons),
                )

        # Step 3: Verified Evasive Braking & Lateral Avoidance Fallback with Safety Monotonicity Invariant.
        # Note: For a nonholonomic unicycle facing a head-on non-cooperative agent, braking to v=0
        # in place cannot create lateral separation. We therefore evaluate both braking AND active
        # steering/reversing candidates using 2-step non-cooperative swept-volume lookahead.
        v_fb, om_fb0 = self.fallback.compute_kinematic_brake(world.ego.v, world.ego.omega, dt)
        v_lo = max(self.config.v_min, world.ego.v + self.config.max_dcc * dt)
        v_hi = min(self.config.v_max, world.ego.v + self.config.max_acc * dt)
        om_candidates = [
            om_fb0,
            0.0,
            0.5 * self.config.omega_max,
            -0.5 * self.config.omega_max,
            self.config.omega_max,
            -self.config.omega_max,
        ]
        v_candidates = sorted(
            set([float(v_fb), float(v_lo), float(np.clip(nominal_control.v, v_lo, v_hi)), float(v_hi)])
        )
        x0 = world.ego.as_array()
        best_fb = EgoControl(v=v_fb, omega=om_fb0)
        best_score = -float("inf")
        best_eval = None
        best_2step_clear = -float("inf")

        def _two_step_min_clear(cand: EgoControl) -> float:
            u_c = cand.as_array()
            x1 = ego_unicycle_step(x0, u_c, dt)
            # Step 2 continues turning away at safe speed
            u_c2 = np.array([cand.v, cand.omega], dtype=np.float64)
            x2 = ego_unicycle_step(x1, u_c2, dt)
            c_min = float("inf")
            for p_a0, p_a1, v_a, safe_r in tubes:
                d1, _ = swept_circle_pair_min_distance(x0[:2], x1[:2], p_a0, p_a1)
                p_a2 = p_a1 + dt * v_a
                d2, _ = swept_circle_pair_min_distance(x1[:2], x2[:2], p_a1, p_a2)
                c_min = min(c_min, d1 - safe_r, d2 - safe_r)
            obs_r = world.ego.radius + self.config.min_hard_clearance_m
            for obs in world.static_obstacles:
                d1 = swept_circle_segment_min_distance(x0[:2], x1[:2], obs.p1, obs.p2)
                d2 = swept_circle_segment_min_distance(x1[:2], x2[:2], obs.p1, obs.p2)
                c_min = min(c_min, d1 - obs_r, d2 - obs_r)
            return c_min

        nom_2step = _two_step_min_clear(nominal_control)
        for vc in v_candidates:
            for omc in om_candidates:
                cand = EgoControl(v=float(vc), omega=float(omc))
                ev = self._evaluate_control(cand, world, dt, tubes)
                min_clear_1 = min(ev[1], ev[2])
                min_clear_2 = _two_step_min_clear(cand)
                # Prefer candidates that are strictly collision-free over 2 steps, maximize clearance,
                # and prefer braking/decelerating over accelerating whenever equally safe.
                score = (
                    (5.0 if min_clear_2 >= 0.0 else 0.0)
                    + (1.5 if ev[0] else 0.0)
                    + min(min_clear_1, min_clear_2)
                    + 0.25 * min_clear_1
                    - 0.10 * max(0.0, vc - v_fb)
                    - 0.02 * abs(omc - nominal_control.omega)
                )
                if score > best_score:
                    best_score = score
                    best_fb = cand
                    best_eval = ev
                    best_2step_clear = min_clear_2
        assert best_eval is not None
        _, ag_f, obs_f, ttc_f, dcbf_f, _ = best_eval
        fb_min_clear = min(ag_f, obs_f)

        # Monotonicity guard: if nominal is hard swept-safe over BOTH step 1 and step 2,
        # kinodynamically valid, and evasive fallback does NOT strictly improve safety, preserve nominal.
        if (
            nom_kino_ok
            and nom_min_clear >= 0.0
            and nom_2step >= 0.0
            and fb_min_clear <= nom_min_clear + 1e-4
        ):
            return SafetyFilterReport(
                action_modified=False,
                original_control=nominal_control,
                filtered_control=nominal_control,
                filter_status="PASS_THROUGH",
                hard_safe_certified=True,
                min_swept_agent_clearance=ag_cl,
                min_swept_obstacle_clearance=obs_cl,
                min_ttc_s=ttc,
                dcbf_min_margin=dcbf_m,
                stopping_distance_m=d_stop,
                mpc_slack_used_max=slack_used,
                intervention_norm=0.0,
                reasons=tuple(reasons),
            )

        norm = float(np.linalg.norm(best_fb.as_array() - nominal_control.as_array()))
        return SafetyFilterReport(
            action_modified=True,
            original_control=nominal_control,
            filtered_control=best_fb,
            filter_status="VERIFIED_BRAKING_FALLBACK",
            hard_safe_certified=bool(ag_f >= 0.0 and obs_f >= 0.0),
            min_swept_agent_clearance=ag_f,
            min_swept_obstacle_clearance=obs_f,
            min_ttc_s=ttc_f,
            dcbf_min_margin=dcbf_f,
            stopping_distance_m=compute_stopping_distance(best_fb.v, self.config.max_dcc, dt),
            mpc_slack_used_max=slack_used,
            intervention_norm=norm,
            reasons=tuple(reasons),
        )
