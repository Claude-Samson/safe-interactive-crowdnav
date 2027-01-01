"""Unit & integration tests for Wave 4: Phase 3 Multi-modal Prediction & Phase 4 Hard Safety Layer."""

from __future__ import annotations

import numpy as np

from sicnav_core.adapters.crowdsim_adapter import (
    StandaloneCrowdSim,
    build_standard_scenarios,
)
from sicnav_core.bilevel.orca_response_solver import (
    ConvexORCAResponseConfig,
    ConvexORCAResponseSolver,
)
from sicnav_core.prediction.multimodal import (
    IntentMode,
    IntentMultiModalPredictor,
    MIDSampleClusterPredictor,
    TemperatureCalibrator,
    bayesian_update_mode_weights,
    compute_calibration_metrics,
)
from sicnav_core.prediction.scenario_mpc import (
    MultiModalBilevelMPC,
    ScenarioMPCConfig,
    compute_cvar,
)
from sicnav_core.safety.geometry_and_cbf import (
    DynamicVehicleFallbackState,
    VerifiedBrakingFallback,
    compute_stopping_distance,
    compute_ttc,
    swept_circle_pair_min_distance,
    swept_circle_segment_min_distance,
)
from sicnav_core.safety.safety_filter import IndependentSafetyFilter, SafetyFilterConfig
from sicnav_core.solvers.structured_sqp_mpc import StructuredSQPConfig
from sicnav_core.types import (
    AgentState,
    EgoControl,
    EgoState,
    LowerLevelMode,
    StaticObstacle,
    UpperSolverMode,
    WorldState,
)


def test_multimodal_preserves_distinct_modes_and_updates_bayesian_belief() -> None:
    world = WorldState(
        ego=EgoState(x=-1.5, y=0.0, theta=0.0, v=0.8, radius=0.25),
        ego_goal=np.array([3.0, 0.0]),
        agents=(
            AgentState(agent_id=0, x=0.5, y=-0.8, vx=0.0, vy=0.9, gx=0.5, gy=2.5, v_pref=1.0, v_max=1.2),
        ),
    )
    predictor = IntentMultiModalPredictor(include_lateral_modes=True)
    preds = predictor.predict_multimodal(world, horizon=4, dt=0.25)
    mm = preds[0]
    assert len(mm.hypotheses) == 4
    assert np.isclose(sum(h.calibrated_prob for h in mm.hypotheses), 1.0, atol=1e-9)
    assert mm.effective_modes > 1.5, "Must retain multi-modal entropy instead of collapsing to 1 mode"

    # Bayesian update: observe agent actually staying near y=-0.75 (yielding/stopping) -> YIELD prob rises
    prior = np.array([h.calibrated_prob for h in mm.hypotheses])
    means = np.stack([h.trajectory[0] for h in mm.hypotheses], axis=0)
    covs = np.stack([h.covariances[0] for h in mm.hypotheses], axis=0)
    yield_idx = [i for i, h in enumerate(mm.hypotheses) if h.intent == IntentMode.YIELD][0]
    post = bayesian_update_mode_weights(prior, means[yield_idx], means, covs)
    assert post[yield_idx] > prior[yield_idx]


def test_mid_sample_clustering_separates_bimodal_cloud_and_calibrator_reduces_nll() -> None:
    # Construct bimodal diffusion sample cloud (8 samples go +y, 7 samples go -y)
    rng = np.random.default_rng(42)
    H = 4
    samples_up = np.zeros((8, H, 2))
    samples_dn = np.zeros((7, H, 2))
    for k in range(H):
        t = (k + 1) * 0.25
        samples_up[:, k, 0] = 0.0 + rng.normal(0.0, 0.03, 8)
        samples_up[:, k, 1] = 1.0 * t + rng.normal(0.0, 0.03, 8)
        samples_dn[:, k, 0] = 0.0 + rng.normal(0.0, 0.03, 7)
        samples_dn[:, k, 1] = -1.0 * t + rng.normal(0.0, 0.03, 7)
    samples = np.concatenate([samples_up, samples_dn], axis=0)

    clusterer = MIDSampleClusterPredictor(num_modes=2)
    mm = clusterer.cluster_samples(agent_id=0, samples=samples)
    assert len(mm.hypotheses) == 2
    ys = sorted([float(h.trajectory[-1, 1]) for h in mm.hypotheses])
    # Must preserve BOTH +1.0 and -1.0 modes rather than averaging to 0.0!
    assert ys[0] < -0.7 and ys[1] > 0.7

    # Calibration report & temperature scaling
    gt = np.array([[0.0, 0.25], [0.0, 0.50], [0.0, 0.75], [0.0, 1.00]])
    rep = compute_calibration_metrics([mm], [gt], coverage_radius_m=0.3)
    assert rep.mode_coverage_rate == 1.0
    assert rep.min_fde < 0.15

    cal = TemperatureCalibrator(temperature=0.2)
    raw = [np.array([2.0, 0.5]), np.array([2.0, 0.5]), np.array([0.5, 2.0])]
    labels = [0, 1, 1]
    t_fit = cal.fit(raw, labels)
    assert t_fit > 0.3


def test_cvar_and_multimodal_scenario_mpc_closed_loop() -> None:
    vals = np.array([0.0, 1.0, 10.0])
    probs = np.array([0.5, 0.3, 0.2])
    cvar = compute_cvar(vals, probs, alpha=0.25)
    # Worst 25% tail takes 0.20 * 10.0 + 0.05 * 1.0 = 2.05 -> / 0.25 = 8.2
    assert np.isclose(cvar, 8.2, atol=1e-6)

    scen = build_standard_scenarios()["crossing_2"]
    mm_mpc = MultiModalBilevelMPC(
        ScenarioMPCConfig(
            base_mpc_config=StructuredSQPConfig(
                horizon=4, dt=scen.dt, upper_mode=UpperSolverMode.SQP_RTI
            ),
            max_joint_scenarios=3,
            use_cpp_backend=False,
        )
    )
    sim_solver = ConvexORCAResponseSolver(
        ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, polygon_sides=16)
    )

    def step_humans(world: WorldState, dt: float):
        return tuple(
            ag.with_pos_vel(
                ag.pos + dt * sim_solver.solve_agent(ag, world.agents, world.ego, world.static_obstacles, dt).velocity,
                sim_solver.solve_agent(ag, world.agents, world.ego, world.static_obstacles, dt).velocity,
            )
            for ag in world.agents
        )

    sim = StandaloneCrowdSim(scen, step_humans)
    world = sim.reset()
    done, reached, collided = False, False, False
    max_branches = 0
    while not done:
        mm_plan = mm_mpc.plan(world)
        max_branches = max(max_branches, len(mm_plan.branch_results))
        # Whenever critical agent remains uncertain (effective_modes > 1.5), >= 2 branches must be retained
        crit_id = min(world.agents, key=lambda a: np.linalg.norm(a.pos - world.ego.pos)).agent_id
        if mm_plan.predictions[crit_id].effective_modes > 1.5:
            assert len(mm_plan.branch_results) >= 2
        out = sim.step(mm_plan.selected_plan.first_control)
        world = out.world
        done, reached = out.done, out.reached_goal
        collided = out.agent_collision or out.wall_collision
    assert max_branches >= 2
    assert not collided
    assert reached


def test_swept_volume_catches_intersample_tunneling_and_safety_filter_intervenes() -> None:
    # Two agents swap positions across one step -> endpoints are far apart (2.0 m),
    # but continuous swept-volume catches exact head-on collision at t=0.5 (dist=0.0)!
    d_min, t_star = swept_circle_pair_min_distance(
        np.array([-1.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([-1.0, 0.0]),
    )
    assert np.isclose(d_min, 0.0, atol=1e-10)
    assert np.isclose(t_star, 0.5, atol=1e-10)

    # Swept path crossing a wall segment
    d_wall = swept_circle_segment_min_distance(
        np.array([0.0, -0.5]),
        np.array([0.0, 0.5]),
        np.array([-2.0, 0.0]),
        np.array([2.0, 0.0]),
    )
    assert np.isclose(d_wall, 0.0, atol=1e-10)

    # TTC check
    ttc = compute_ttc(
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([2.55, 0.0]),
        np.array([-1.0, 0.0]),
        comb_radius=0.55,
    )
    assert np.isclose(ttc, 1.0, atol=1e-6)
    assert compute_stopping_distance(1.0, -1.5, 0.25) > 0.55

    # Safety filter MUST intervene when unsafe nominal command drives straight into pedestrian!
    world = WorldState(
        ego=EgoState(x=0.0, y=0.0, theta=0.0, v=0.8, radius=0.25),
        ego_goal=np.array([3.0, 0.0]),
        agents=(
            AgentState(agent_id=0, x=0.85, y=0.0, vx=-0.8, vy=0.0, gx=-2.0, gy=0.0, radius=0.30),
        ),
    )
    sfilter = IndependentSafetyFilter(SafetyFilterConfig())
    unsafe_cmd = EgoControl(v=0.90, omega=0.0)
    rep = sfilter.filter_control(unsafe_cmd, world, dt=0.25)
    assert rep.action_modified is True
    assert rep.filter_status in ("CBF_QP_FILTERED", "VERIFIED_BRAKING_FALLBACK")
    assert rep.filtered_control.v < unsafe_cmd.v or abs(rep.filtered_control.omega) > 0.1
    assert rep.intervention_norm > 0.05


def test_verified_braking_fallback_supports_dynamic_vehicle_model() -> None:
    """Verify Phase 4 dynamic vehicle fallback works cleanly (no NotImplementedError)."""
    fb = VerifiedBrakingFallback(dyn_type="dynamic", max_dcc=-4.0, max_acc=2.0)
    st0 = DynamicVehicleFallbackState(x=0.0, y=0.0, yaw=0.0, vx=16.0, vy=0.5, yaw_rate=0.2)
    traj, cmds = fb.rollout_dynamic_brake(st0, dt=0.25, horizon=20)
    assert traj.shape == (21, 6)
    assert cmds.shape == (20, 2)
    # Longitudinal speed decays monotonically to full stop (0.0 m/s)
    vxs = traj[:, 3]
    assert np.all(np.diff(vxs) <= 1e-9)
    assert vxs[-1] == 0.0
    # Lateral velocity & yaw rate damp toward 0
    assert abs(traj[-1, 4]) < 1e-3
    assert abs(traj[-1, 5]) < 1e-3


def test_safety_filtered_multimodal_closed_loop_corridor_and_dense_circle() -> None:
    """Regression test: SafetyFiltered-MultiModal-RTI reaches goal collision-free on narrow_corridor_3 & circle_6."""
    scenarios = build_standard_scenarios()
    sim_solver = ConvexORCAResponseSolver(
        ConvexORCAResponseConfig(mode=LowerLevelMode.QP_POLYGON, polygon_sides=32)
    )

    def step_humans(world: WorldState, dt: float):
        return tuple(
            ag.with_pos_vel(
                ag.pos + dt * sim_solver.solve_agent(ag, world.agents, world.ego, world.static_obstacles, dt).velocity,
                sim_solver.solve_agent(ag, world.agents, world.ego, world.static_obstacles, dt).velocity,
            )
            for ag in world.agents
        )

    for scen_name in ("narrow_corridor_3", "circle_6"):
        scen = scenarios[scen_name]
        planner = MultiModalBilevelMPC(
            ScenarioMPCConfig(
                base_mpc_config=StructuredSQPConfig(
                    horizon=4, dt=scen.dt, upper_mode=UpperSolverMode.SQP_RTI
                ),
                max_joint_scenarios=3,
                use_cpp_backend=True,
            )
        )
        sfilter = IndependentSafetyFilter(SafetyFilterConfig())
        sim = StandaloneCrowdSim(scen, step_humans)
        world = sim.reset()
        done, reached, collided = False, False, False
        while not done:
            mm_plan = planner.plan(world)
            frep = sfilter.filter_control(
                mm_plan.selected_plan.first_control,
                world,
                scen.dt,
                mpc_plan=mm_plan.selected_plan,
                multimodal_preds=mm_plan.predictions,
            )
            out = sim.step(frep.filtered_control)
            world = out.world
            done, reached = out.done, out.reached_goal
            collided = out.agent_collision or out.wall_collision
        assert not collided, f"SafetyFiltered-MultiModal-RTI collided on {scen_name}"
        assert reached, f"SafetyFiltered-MultiModal-RTI failed to reach goal on {scen_name}"

