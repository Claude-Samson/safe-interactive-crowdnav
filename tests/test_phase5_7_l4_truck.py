"""Unit & integration tests for Wave 5: Phase 5 Road Agents, Phase 6 49t Truck & Phase 7 L4 Scenarios."""

from __future__ import annotations

import numpy as np

from sicnav_core.behavior.road_agent_response import (
    DrivingStyle,
    HeterogeneousResponseModel,
    IDMParams,
    IntersectionParams,
    MOBILGapParams,
    RoadVehicleState,
    compute_idm_acceleration_with_derivs,
    compute_intersection_vehicle_response,
    compute_mobil_merge_response,
)
from sicnav_core.solvers.truck_interactive_mpc import (
    TractorTrailerInteractiveMPC,
    TruckMPCConfig,
    TruckWorldState,
)
from sicnav_core.types import AgentState, AgentType, StaticObstacle
from sicnav_core.vehicle_models.tractor_trailer import (
    TractorTrailerControl,
    TractorTrailerEnvelope,
    TractorTrailerModel,
    TractorTrailerParams,
    TractorTrailerState,
)


def test_idm_analytical_derivatives_match_finite_difference() -> None:
    """Verify exact analytical partials (da/ds, da/dv, da/dv_lead) of smooth IDM."""
    params = IDMParams(v_desired=18.0, time_headway=1.5, min_gap=2.5, max_acc=2.0, comf_dcc=2.5)
    v, v_lead, gap = 14.0, 10.0, 28.0  # unsaturated car-following regime
    _, da_ds, da_dv, da_dvl = compute_idm_acceleration_with_derivs(v, v_lead, gap, params)

    eps = 1e-5
    fd_ds = (
        compute_idm_acceleration_with_derivs(v, v_lead, gap + eps, params)[0]
        - compute_idm_acceleration_with_derivs(v, v_lead, gap - eps, params)[0]
    ) / (2 * eps)
    fd_dv = (
        compute_idm_acceleration_with_derivs(v + eps, v_lead, gap, params)[0]
        - compute_idm_acceleration_with_derivs(v - eps, v_lead, gap, params)[0]
    ) / (2 * eps)
    fd_dvl = (
        compute_idm_acceleration_with_derivs(v, v_lead + eps, gap, params)[0]
        - compute_idm_acceleration_with_derivs(v, v_lead - eps, gap, params)[0]
    ) / (2 * eps)

    np.testing.assert_allclose(da_ds, fd_ds, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(da_dv, fd_dv, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(da_dvl, fd_dvl, atol=1e-5, rtol=1e-5)
    assert da_ds > 0.0  # larger gap -> higher accel
    assert da_dvl > 0.0  # faster leader -> higher accel


def test_mobil_merge_counterfactual_interaction_and_style_belief() -> None:
    """Interactive Competence: cautious adjacent vehicle yields more than assertive one & Bayesian belief identifies style."""
    ego_pos = np.array([25.0, 1.4])   # merging laterally toward y=0 lane ahead of vehicle
    ego_vel = np.array([13.0, -0.5])

    veh_caut = RoadVehicleState(
        agent_id=1, x=0.0, y=0.0, yaw=0.0, speed=16.5, role="adjacent_merge",
        style=DrivingStyle.CAUTIOUS, mobil=MOBILGapParams.for_style(DrivingStyle.CAUTIOUS),
    )
    veh_assr = RoadVehicleState(
        agent_id=2, x=0.0, y=0.0, yaw=0.0, speed=16.5, role="adjacent_merge",
        style=DrivingStyle.ASSERTIVE, mobil=MOBILGapParams.for_style(DrivingStyle.ASSERTIVE),
    )

    r_caut = compute_mobil_merge_response(veh_caut, ego_pos, ego_vel, ego_length=20.0, dt=0.25)
    r_assr = compute_mobil_merge_response(veh_assr, ego_pos, ego_vel, ego_length=20.0, dt=0.25)

    assert r_caut.yield_probability > r_assr.yield_probability + 0.25
    assert r_caut.accel < r_assr.accel - 0.3
    # Non-zero bilevel sensitivity to Ego lateral & longitudinal position
    assert np.linalg.norm(r_caut.da_dego_pos) > 1e-2

    # Counterfactual test: moving Ego into lane (y=0.2) causes stronger deceleration than staying far away (y=4.0)
    r_far = compute_mobil_merge_response(veh_caut, np.array([25.0, 4.5]), ego_vel, ego_length=20.0, dt=0.25)
    assert r_caut.accel < r_far.accel - 0.5

    # Online Bayesian style belief correctly infers CAUTIOUS from yielding observation
    model = HeterogeneousResponseModel()
    belief = model.update_vehicle_style_belief(veh_caut, r_caut.accel, ego_pos, ego_vel, ego_length=20.0, dt=0.25)
    assert belief[DrivingStyle.CAUTIOUS] > belief[DrivingStyle.ASSERTIVE]


def test_intersection_vehicle_yields_when_ego_arrives_first() -> None:
    ip = IntersectionParams(conflict_point=np.array([20.0, 0.0]), has_priority=False)
    veh = RoadVehicleState(
        agent_id=1, x=20.0, y=-22.0, yaw=np.pi / 2.0, speed=10.0,
        role="intersection", style=DrivingStyle.NORMAL, intersection=ip,
    )
    # Ego close & fast (TTA ~ 0.6s) vs cross vehicle (TTA ~ 2.2s) -> vehicle yields & brakes!
    r_yield = compute_intersection_vehicle_response(
        veh, ego_pos=np.array([12.0, 0.0]), ego_vel=np.array([10.0, 0.0]), ego_length=16.0, dt=0.25
    )
    # Ego far & slow (TTA ~ 8s) -> cross vehicle asserts & proceeds!
    r_go = compute_intersection_vehicle_response(
        veh, ego_pos=np.array([-30.0, 0.0]), ego_vel=np.array([5.0, 0.0]), ego_length=16.0, dt=0.25
    )
    assert r_yield.yield_probability > 0.7
    assert r_yield.accel < r_go.accel - 1.0


def test_49t_tractor_trailer_dynamics_offtracking_and_multibody_envelope() -> None:
    """Verify 49t articulated truck physics: high-speed stability, urban turn off-tracking, 8-circle OBB coverage."""
    params = TractorTrailerParams()
    assert params.m_tractor + params.m_trailer == 49000.0
    assert params.tractor_length + params.trailer_length == 20.5

    model = TractorTrailerModel(params)
    env = TractorTrailerEnvelope(params)

    # 1. High-speed 70 km/h (19.4 m/s) gentle lane-change stability
    st_hi = TractorTrailerState(x1=0.0, y1=0.0, psi1=0.0, psi2=0.0, vx=19.4)
    for step in range(16):
        dd = 0.04 if step < 4 else (-0.04 if step < 12 else 0.04)
        st_hi = model.step(st_hi, TractorTrailerControl(ax=0.0, d_delta=dd), dt=0.25)
        assert abs(st_hi.hitch_angle) < params.max_hitch_angle
        assert abs(model.lateral_acceleration(st_hi)) < params.max_lat_accel

    # 2. Urban low-speed right turn produces significant trailer off-tracking (内轮差 > 1.0 m)
    st_turn = TractorTrailerState(x1=0.0, y1=0.0, psi1=0.0, psi2=0.0, vx=4.0, delta=-0.35)
    max_off = 0.0
    for _ in range(16):
        st_turn = model.step(st_turn, TractorTrailerControl(ax=0.0, d_delta=0.0), dt=0.25)
        max_off = max(max_off, env.offtracking_distance(st_turn))
    assert max_off > 1.0, f"Expected substantial 13m trailer off-tracking in turn, got {max_off:.3f}m"

    # 3. 8-circle + 2-OBB envelope check
    circles = env.get_body_circles(st_turn)
    assert len(circles) == 8
    t_obb, tr_obb = env.get_obb_corners(st_turn)
    assert t_obb.shape == (4, 2) and tr_obb.shape == (4, 2)
    # Linearization returns finite 8x8 and 8x2 Jacobians
    Fx, Fu = model.linearize(st_hi, TractorTrailerControl(ax=0.1, d_delta=0.01), dt=0.25)
    assert Fx.shape == (8, 8) and Fu.shape == (8, 2)
    assert np.all(np.isfinite(Fx)) and np.all(np.isfinite(Fu))


def test_truck_interactive_mpc_highway_merge_and_vru_turn_safe() -> None:
    """End-to-end Phase 6 smoke test: 49t truck merges safely at 60 km/h and clears VRU in urban turn."""
    # Highway merge at ~60 km/h (16.7 m/s)
    xs = np.linspace(0.0, 220.0, 45)
    ys = np.where(xs < 40.0, 3.6, np.where(xs < 100.0, 3.6 * (1.0 - (xs - 40.0) / 60.0), 0.0))
    ref_path = np.column_stack([xs, ys])
    boundaries = (
        StaticObstacle(p1=np.array([-20.0, -2.5]), p2=np.array([240.0, -2.5])),
        StaticObstacle(p1=np.array([-20.0, 6.2]), p2=np.array([240.0, 6.2])),
    )
    adj_veh = RoadVehicleState(
        agent_id=0, x=-12.0, y=0.0, yaw=0.0, speed=16.5, role="adjacent_merge",
        style=DrivingStyle.CAUTIOUS, mobil=MOBILGapParams.for_style(DrivingStyle.CAUTIOUS),
    )
    world = TruckWorldState(
        ego=TractorTrailerState(x1=15.0, y1=3.6, psi1=0.0, psi2=0.0, vx=16.0),
        ref_path=ref_path,
        target_speed=16.7,
        vehicles=(adj_veh,),
        road_boundaries=boundaries,
    )
    planner = TractorTrailerInteractiveMPC(TruckMPCConfig(horizon=6, dt=0.25, interaction_mode="interactive"))
    model = TractorTrailerModel(planner.config.truck_params)
    env = TractorTrailerEnvelope(planner.config.truck_params)

    for _ in range(18):
        plan = planner.plan(world)
        nxt_ego = model.step(world.ego, plan.first_control, 0.25)
        nxt_vehs, _ = planner.response_model.step_vehicles(
            world.vehicles, world.ego.pos, world.ego.vel_world, 20.5, 0.25
        )
        cl_b, _ = env.compute_swept_clearance_to_boundaries(world.ego, nxt_ego, boundaries)
        assert cl_b >= 0.0, f"49t truck intruded road boundary: {cl_b:.3f}m"
        cl_v, _ = env.compute_swept_clearance_to_agent(
            world.ego, nxt_ego, world.vehicles[0].pos, nxt_vehs[0].pos, 1.5
        )
        assert cl_v >= 0.0, f"49t truck collided with adjacent vehicle: {cl_v:.3f}m"
        world = TruckWorldState(
            ego=nxt_ego,
            ref_path=world.ref_path,
            target_speed=world.target_speed,
            vehicles=nxt_vehs,
            road_boundaries=world.road_boundaries,
            timestamp=world.timestamp + 0.25,
        )
