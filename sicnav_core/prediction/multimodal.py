"""Multi-modal behavior hypothesis retention, calibration, and Bayesian belief updates (Phase 3).

Addresses Roadmap Section 3.3 & Phase 3:
- Preserves mutually exclusive behavior modes (CONTINUE, CROSS_LEFT, CROSS_RIGHT, YIELD, WAIT)
  instead of collapsing conflicting modes into a single mean trajectory.
- Outputs Top-K hypotheses with per-step 2x2 covariances, raw model scores, and calibrated
  probabilities.
- Provides temperature calibration, online Bayesian belief updates, ECE / Brier / NLL
  reliability metrics, and minADE / minFDE / mode coverage metrics.
- Includes `MIDSampleClusterPredictor` to cluster raw diffusion sample clouds (e.g. JMID/MID
  15-sample outputs) into distinct modes with empirical covariances.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from sicnav_core.types import AgentState, PredictionOutput, WorldState


class IntentMode(str, Enum):
    CONTINUE = "continue"
    YIELD = "yield"
    CROSS_LEFT = "cross_left"
    CROSS_RIGHT = "cross_right"
    WAIT = "wait"


@dataclass(frozen=True)
class BehaviorHypothesis:
    """One distinct, retained behavioral mode for a surrounding agent."""

    mode_id: int
    intent: IntentMode
    goal: np.ndarray            # (2,) mode-specific goal
    preferred_speed: float      # m/s
    trajectory: np.ndarray      # (H, 2) nominal future positions
    covariances: np.ndarray     # (H, 2, 2) PSD position uncertainty per step
    raw_score: float            # uncalibrated model score / log-likelihood
    calibrated_prob: float      # calibrated probability in [0, 1]


@dataclass(frozen=True)
class MultiModalPrediction:
    """Retained Top-K multi-modal hypotheses for a single agent."""

    agent_id: int
    hypotheses: Tuple[BehaviorHypothesis, ...]
    entropy: float
    effective_modes: float  # exp(entropy)

    def to_prediction_output(self) -> PredictionOutput:
        """Convert to Phase 1 `PredictionOutput` protocol container."""
        trajs = np.stack([h.trajectory for h in self.hypotheses], axis=0)
        weights = np.array([h.calibrated_prob for h in self.hypotheses], dtype=np.float64)
        covs = np.stack([h.covariances for h in self.hypotheses], axis=0)
        return PredictionOutput(
            agent_id=self.agent_id,
            trajectories=trajs,
            weights=weights,
            covariances=covs,
        )


@dataclass(frozen=True)
class CalibrationReport:
    """Reliability and accuracy evaluation separating probability quality from ADE/FDE."""

    ece: float               # Expected Calibration Error
    brier_score: float       # Multi-class Brier score
    nll: float               # Negative Log-Likelihood
    min_ade: float           # Best-of-K Average Displacement Error (m)
    min_fde: float           # Best-of-K Final Displacement Error (m)
    mode_coverage_rate: float  # Fraction of ground-truth trajectories within threshold of some mode


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(float(temperature), 1e-4)
    scaled = np.asarray(logits, dtype=np.float64) / t
    scaled = scaled - np.max(scaled)
    ex = np.exp(scaled)
    s = float(np.sum(ex))
    return ex / max(s, 1e-12)


def _shannon_entropy(probs: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)))


class TemperatureCalibrator:
    """Post-hoc temperature scaling separating raw model scores from calibrated probabilities."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(max(temperature, 1e-4))

    def calibrate(self, raw_scores: np.ndarray) -> np.ndarray:
        return _softmax(raw_scores, temperature=self.temperature)

    def fit(self, raw_scores_list: Sequence[np.ndarray], true_mode_indices: Sequence[int]) -> float:
        """Fit optimal temperature T > 0 by minimizing NLL over validation samples."""
        if len(raw_scores_list) == 0:
            return self.temperature
        best_t = self.temperature
        best_nll = float("inf")
        # Coarse-to-fine 1D grid search (fast, deterministic, zero scipy.optimize failure risk)
        candidates = np.geomspace(0.1, 10.0, 60)
        for t in candidates:
            nll = 0.0
            for scores, idx in zip(raw_scores_list, true_mode_indices):
                p = _softmax(scores, temperature=float(t))
                nll -= float(np.log(max(p[idx], 1e-12)))
            nll /= len(raw_scores_list)
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)
        # Fine search around best_t
        fine = np.linspace(max(0.05, best_t * 0.7), best_t * 1.3, 40)
        for t in fine:
            nll = 0.0
            for scores, idx in zip(raw_scores_list, true_mode_indices):
                p = _softmax(scores, temperature=float(t))
                nll -= float(np.log(max(p[idx], 1e-12)))
            nll /= len(raw_scores_list)
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)
        self.temperature = best_t
        return self.temperature


def bayesian_update_mode_weights(
    prior_probs: np.ndarray,
    observed_pos: np.ndarray,
    predicted_means: np.ndarray,
    predicted_covs: np.ndarray,
    min_prob_floor: float = 1e-3,
) -> np.ndarray:
    """Bayesian posterior update over discrete behavior modes given new position observation.

    Args:
        prior_probs: (K,) prior probabilities summing to 1.
        observed_pos: (2,) newly observed agent position.
        predicted_means: (K, 2) 1-step predicted positions for each mode.
        predicted_covs: (K, 2, 2) 1-step position covariances for each mode.
        min_prob_floor: small probability floor preventing permanent mode starvation.
    """
    prior = np.clip(np.asarray(prior_probs, dtype=np.float64), min_prob_floor, 1.0)
    prior /= np.sum(prior)
    obs = np.asarray(observed_pos, dtype=np.float64).reshape(2)
    K = prior.shape[0]
    log_post = np.zeros(K, dtype=np.float64)

    for m in range(K):
        diff = obs - predicted_means[m]
        cov = np.asarray(predicted_covs[m], dtype=np.float64) + 1e-4 * np.eye(2)
        det_c = max(float(np.linalg.det(cov)), 1e-12)
        inv_c = np.linalg.inv(cov)
        maha_sq = float(diff @ inv_c @ diff)
        log_lik = -0.5 * (maha_sq + np.log(det_c))
        log_post[m] = np.log(prior[m]) + log_lik

    post = _softmax(log_post, temperature=1.0)
    post = np.maximum(post, min_prob_floor)
    post /= np.sum(post)
    return post


def compute_min_ade_fde(
    pred_trajs: np.ndarray,
    gt_traj: np.ndarray,
) -> Tuple[float, float, int]:
    """Compute best-of-K minADE, minFDE, and best mode index.

    Args:
        pred_trajs: (K, H, 2) predicted mode trajectories.
        gt_traj: (H, 2) ground-truth trajectory.
    """
    dists = np.linalg.norm(pred_trajs - gt_traj[None, :, :], axis=-1)  # (K, H)
    ades = np.mean(dists, axis=-1)  # (K,)
    fdes = dists[:, -1]  # (K,)
    best_idx = int(np.argmin(ades))
    return float(ades[best_idx]), float(fdes[best_idx]), best_idx


def compute_calibration_metrics(
    predictions: Sequence[MultiModalPrediction],
    gt_trajectories: Sequence[np.ndarray],
    coverage_radius_m: float = 0.50,
    num_bins: int = 10,
) -> CalibrationReport:
    """Evaluate ECE, Brier score, NLL, minADE, minFDE, and mode coverage."""
    if len(predictions) == 0:
        return CalibrationReport(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    confs: List[float] = []
    corrects: List[float] = []
    briers: List[float] = []
    nlls: List[float] = []
    ades: List[float] = []
    fdes: List[float] = []
    covered = 0

    for pred, gt in zip(predictions, gt_trajectories):
        trajs = np.stack([h.trajectory for h in pred.hypotheses], axis=0)
        probs = np.array([h.calibrated_prob for h in pred.hypotheses], dtype=np.float64)
        ade, fde, best_m = compute_min_ade_fde(trajs, gt)
        ades.append(ade)
        fdes.append(fde)
        if fde <= coverage_radius_m:
            covered += 1

        top_m = int(np.argmax(probs))
        confs.append(float(probs[top_m]))
        corrects.append(1.0 if top_m == best_m else 0.0)

        one_hot = np.zeros_like(probs)
        one_hot[best_m] = 1.0
        briers.append(float(np.sum((probs - one_hot) ** 2)))
        nlls.append(float(-np.log(max(probs[best_m], 1e-12))))

    # Expected Calibration Error (ECE)
    conf_arr = np.array(confs, dtype=np.float64)
    corr_arr = np.array(corrects, dtype=np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    for b in range(num_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (conf_arr >= lo) & (conf_arr <= hi if b == num_bins - 1 else conf_arr < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / len(confs)) * abs(
                float(np.mean(corr_arr[mask])) - float(np.mean(conf_arr[mask]))
            )

    return CalibrationReport(
        ece=float(ece),
        brier_score=float(np.mean(briers)),
        nll=float(np.mean(nlls)),
        min_ade=float(np.mean(ades)),
        min_fde=float(np.mean(fdes)),
        mode_coverage_rate=float(covered / len(predictions)),
    )


class IntentMultiModalPredictor:
    """Physically grounded Top-K multi-modal predictor with online Bayesian belief tracking.

    Retains mutually exclusive behavioral hypotheses (e.g., CONTINUE vs YIELD/WAIT vs
    lateral CROSS_LEFT/CROSS_RIGHT) with growing anisotropic covariances.
    """

    def __init__(
        self,
        calibrator: Optional[TemperatureCalibrator] = None,
        base_pos_std: float = 0.05,
        growth_pos_std_per_s: float = 0.14,
        lateral_offset_m: float = 1.1,
        include_lateral_modes: bool = True,
    ) -> None:
        self.calibrator = calibrator or TemperatureCalibrator(temperature=1.0)
        self.base_pos_std = float(base_pos_std)
        self.growth_pos_std_per_s = float(growth_pos_std_per_s)
        self.lateral_offset_m = float(lateral_offset_m)
        self.include_lateral_modes = bool(include_lateral_modes)
        self._belief_probs: Dict[int, np.ndarray] = {}
        self._last_step1_pred: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def reset(self) -> None:
        self._belief_probs.clear()
        self._last_step1_pred.clear()

    def predict_multimodal(
        self,
        world: WorldState,
        horizon: int,
        dt: float,
    ) -> Dict[int, MultiModalPrediction]:
        out: Dict[int, MultiModalPrediction] = {}
        ego_pos = world.ego.pos
        ego_vel = world.ego.vel

        for ag in world.agents:
            pos = ag.pos
            vel = ag.vel
            speed = float(np.linalg.norm(vel))
            goal_vec = ag.goal - pos
            goal_dist = float(np.linalg.norm(goal_vec))
            if goal_dist > 1e-3:
                fwd = goal_vec / goal_dist
            elif speed > 1e-3:
                fwd = vel / speed
            else:
                fwd = np.array([1.0, 0.0], dtype=np.float64)
            left = np.array([-fwd[1], fwd[0]], dtype=np.float64)

            # Relative closing geometry to ego modulates intent priors (candidate-aware!)
            rel_to_ego = ego_pos - pos
            dist_ego = float(np.linalg.norm(rel_to_ego))
            closing_speed = float(np.dot(vel - ego_vel, rel_to_ego) / max(dist_ego, 1e-3))
            close_factor = float(np.clip((3.0 - dist_ego) / 2.5, 0.0, 1.0))

            # Build distinct mutually exclusive behavioral modes
            modes_spec: List[Tuple[IntentMode, np.ndarray, float, float]] = []
            # Mode 0: CONTINUE toward nominal goal
            v_cont = max(0.3, min(ag.v_max, speed if speed > 0.2 else ag.v_pref))
            score_cont = 1.2 - 0.3 * close_factor * max(0.0, closing_speed)
            modes_spec.append((IntentMode.CONTINUE, ag.goal.copy(), v_cont, score_cont))

            # Mode 1: YIELD / slow down in front of ego
            v_yield = 0.25 * v_cont
            goal_yield = pos + 0.6 * fwd
            score_yield = 0.3 + 0.7 * close_factor * max(0.0, closing_speed)
            modes_spec.append((IntentMode.YIELD, goal_yield, v_yield, score_yield))

            if self.include_lateral_modes:
                # Mode 2: CROSS_LEFT (sidestep left around interaction zone)
                goal_left = pos + min(max(goal_dist, 2.0), 4.0) * fwd + self.lateral_offset_m * left
                score_left = 0.35 + 0.35 * close_factor
                modes_spec.append((IntentMode.CROSS_LEFT, goal_left, v_cont * 0.9, score_left))

                # Mode 3: CROSS_RIGHT (sidestep right around interaction zone)
                goal_right = pos + min(max(goal_dist, 2.0), 4.0) * fwd - self.lateral_offset_m * left
                score_right = 0.35 + 0.35 * close_factor
                modes_spec.append((IntentMode.CROSS_RIGHT, goal_right, v_cont * 0.9, score_right))

            raw_scores = np.array([m[3] for m in modes_spec], dtype=np.float64)
            prior_probs = self.calibrator.calibrate(raw_scores)

            # Online Bayesian belief update if we have a previous step-1 prediction for this agent
            if ag.agent_id in self._belief_probs and ag.agent_id in self._last_step1_pred:
                prev_probs = self._belief_probs[ag.agent_id]
                prev_means, prev_covs = self._last_step1_pred[ag.agent_id]
                if prev_probs.shape == prior_probs.shape:
                    post = bayesian_update_mode_weights(prev_probs, pos, prev_means, prev_covs)
                    # Blend 70% Bayesian posterior + 30% fresh context prior to stay responsive
                    probs = 0.7 * post + 0.3 * prior_probs
                    probs /= np.sum(probs)
                else:
                    probs = prior_probs
            else:
                probs = prior_probs

            hypotheses: List[BehaviorHypothesis] = []
            step1_means = np.zeros((len(modes_spec), 2), dtype=np.float64)
            step1_covs = np.zeros((len(modes_spec), 2, 2), dtype=np.float64)

            for m_idx, (intent, m_goal, m_speed, raw_sc) in enumerate(modes_spec):
                traj = np.zeros((horizon, 2), dtype=np.float64)
                covs = np.zeros((horizon, 2, 2), dtype=np.float64)
                p_cur = pos.copy()
                for k in range(horizon):
                    g_dir = m_goal - p_cur
                    g_norm = float(np.linalg.norm(g_dir))
                    if g_norm > 1e-4:
                        v_step = (g_dir / g_norm) * min(m_speed, g_norm / dt)
                    else:
                        v_step = np.zeros(2)
                    p_cur = p_cur + dt * v_step
                    traj[k] = p_cur
                    t_sec = (k + 1) * dt
                    std_lon = self.base_pos_std + self.growth_pos_std_per_s * t_sec
                    std_lat = self.base_pos_std + 0.7 * self.growth_pos_std_per_s * t_sec
                    # Orient covariance along motion heading
                    ang = float(np.arctan2(v_step[1], v_step[0])) if np.linalg.norm(v_step) > 1e-3 else 0.0
                    c_a, s_a = np.cos(ang), np.sin(ang)
                    R = np.array([[c_a, -s_a], [s_a, c_a]], dtype=np.float64)
                    covs[k] = R @ np.diag([std_lon ** 2, std_lat ** 2]) @ R.T

                step1_means[m_idx] = traj[0]
                step1_covs[m_idx] = covs[0]
                hypotheses.append(
                    BehaviorHypothesis(
                        mode_id=m_idx,
                        intent=intent,
                        goal=m_goal,
                        preferred_speed=float(m_speed),
                        trajectory=traj,
                        covariances=covs,
                        raw_score=float(raw_sc),
                        calibrated_prob=float(probs[m_idx]),
                    )
                )

            self._belief_probs[ag.agent_id] = probs.copy()
            self._last_step1_pred[ag.agent_id] = (step1_means, step1_covs)
            ent = _shannon_entropy(probs)
            out[ag.agent_id] = MultiModalPrediction(
                agent_id=ag.agent_id,
                hypotheses=tuple(hypotheses),
                entropy=ent,
                effective_modes=float(np.exp(ent)),
            )

        return out

    def predict(
        self,
        world: WorldState,
        horizon: int,
        dt: float,
    ) -> Dict[int, PredictionOutput]:
        """Implement Phase 1 `PredictionProvider` protocol."""
        mm = self.predict_multimodal(world, horizon, dt)
        return {aid: pred.to_prediction_output() for aid, pred in mm.items()}


class MIDSampleClusterPredictor:
    """Clusters raw multi-sample diffusion clouds (e.g. MID/JMID S=15 samples) into Top-K modes.

    Avoids upstream's premature single-mean collapse by preserving up to K distinct clusters
    with empirical per-step covariances and calibrated cluster probabilities.
    """

    def __init__(self, num_modes: int = 3, min_cov_var: float = 0.01) -> None:
        self.num_modes = int(max(1, num_modes))
        self.min_cov_var = float(min_cov_var)

    def cluster_samples(
        self,
        agent_id: int,
        samples: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> MultiModalPrediction:
        """Cluster (S, H, 2) trajectory samples into Top-K retained modes.

        Deterministic farthest-point initialization + Lloyd refinement on endpoints & trajectories.
        """
        samples = np.asarray(samples, dtype=np.float64)
        S, H, _ = samples.shape
        if sample_weights is None:
            w = np.full(S, 1.0 / S, dtype=np.float64)
        else:
            w = np.asarray(sample_weights, dtype=np.float64)
            w = np.maximum(w, 0.0)
            w = w / max(float(np.sum(w)), 1e-12)

        K = min(self.num_modes, S)
        flat = samples.reshape(S, 2 * H)

        # Deterministic farthest-point seeding (seeded at highest-weight sample)
        centers = [int(np.argmax(w))]
        while len(centers) < K:
            dists = np.min(
                np.stack([np.linalg.norm(flat - flat[c], axis=1) for c in centers], axis=0),
                axis=0,
            )
            nxt = int(np.argmax(dists))
            if nxt in centers:
                break
            centers.append(nxt)
        K = len(centers)
        centroids = flat[centers].copy()

        # 8 Lloyd iterations
        assign = np.zeros(S, dtype=int)
        for _ in range(8):
            dist_mat = np.stack([np.linalg.norm(flat - centroids[k], axis=1) for k in range(K)], axis=0)
            assign = np.argmin(dist_mat, axis=0)
            for k in range(K):
                mask = assign == k
                if np.any(mask):
                    wk = w[mask]
                    wk_sum = float(np.sum(wk))
                    if wk_sum > 1e-12:
                        centroids[k] = np.sum(flat[mask] * (wk[:, None] / wk_sum), axis=0)

        hypotheses: List[BehaviorHypothesis] = []
        mode_probs: List[float] = []
        for k in range(K):
            mask = assign == k
            if not np.any(mask):
                continue
            wk = w[mask]
            prob_k = float(np.sum(wk))
            wk_norm = wk / max(prob_k, 1e-12)
            sub = samples[mask]  # (Sk, H, 2)
            mean_traj = np.sum(sub * wk_norm[:, None, None], axis=0)  # (H, 2)
            covs = np.zeros((H, 2, 2), dtype=np.float64)
            for t in range(H):
                diff = sub[:, t, :] - mean_traj[t]
                cov = (diff * wk_norm[:, None]).T @ diff + self.min_cov_var * np.eye(2)
                covs[t] = cov
            # Infer approximate speed & endpoint goal
            disp = mean_traj[-1] - mean_traj[0]
            est_speed = float(np.linalg.norm(disp) / max(0.25 * max(H - 1, 1), 0.25))
            hypotheses.append(
                BehaviorHypothesis(
                    mode_id=len(hypotheses),
                    intent=IntentMode.CONTINUE if k == 0 else (IntentMode.CROSS_LEFT if k == 1 else IntentMode.YIELD),
                    goal=mean_traj[-1].copy(),
                    preferred_speed=est_speed,
                    trajectory=mean_traj,
                    covariances=covs,
                    raw_score=float(np.log(max(prob_k, 1e-12))),
                    calibrated_prob=prob_k,
                )
            )
            mode_probs.append(prob_k)

        p_arr = np.array(mode_probs, dtype=np.float64)
        p_arr /= max(float(np.sum(p_arr)), 1e-12)
        norm_hyps = tuple(
            BehaviorHypothesis(
                mode_id=h.mode_id,
                intent=h.intent,
                goal=h.goal,
                preferred_speed=h.preferred_speed,
                trajectory=h.trajectory,
                covariances=h.covariances,
                raw_score=h.raw_score,
                calibrated_prob=float(p_arr[i]),
            )
            for i, h in enumerate(hypotheses)
        )
        ent = _shannon_entropy(p_arr)
        return MultiModalPrediction(
            agent_id=agent_id,
            hypotheses=norm_hyps,
            entropy=ent,
            effective_modes=float(np.exp(ent)),
        )
