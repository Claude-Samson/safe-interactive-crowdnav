// Clean C ABI wrapper for sicnav_core C++17 Bilevel Interactive MPC kernel.
// Loaded from Python via ctypes with zero pybind11/Cython build dependencies.

#include "bilevel_orca_kernel.hpp"

#include <cmath>
#include <cstring>
#include <vector>

extern "C" {

// Solve single-agent lower-level convex ORCA QP + KKT residuals + analytical sensitivity.
// agents_flat: M * 9 doubles [x, y, vx, vy, gx, gy, radius, v_max, safety_space]
// static_obs_flat: S * 4 doubles [p1x, p1y, p2x, p2y]
// out_vel: 3 doubles [vx, vy, xi]
// out_kkt: 4 doubles [primal, dual, stat, comp]
// out_dv_dego: 8 doubles (2x4) or nullptr
// out_dv_dself: 8 doubles (2x4) or nullptr
int sicnav_solve_lower_orca_qp(
    int agent_idx,
    int num_agents,
    const double* agents_flat,
    double ego_px, double ego_py, double ego_vx, double ego_vy, double ego_rad,
    int num_static_obs,
    const double* static_obs_flat,
    double dt,
    int polygon_sides,
    double rho_orca_slack,
    double time_horizon,
    double time_horizon_obst,
    int compute_sens,
    double* out_vel,
    double* out_kkt,
    double* out_dv_dego,
    double* out_dv_dself
) {
    sicnav::BilevelConfig cfg;
    cfg.dt = dt;
    cfg.polygon_sides = polygon_sides;
    cfg.rho_orca_slack = rho_orca_slack;
    cfg.time_horizon = time_horizon;
    cfg.time_horizon_obst = time_horizon_obst;

    std::vector<sicnav::AgentInput> agents(num_agents);
    for (int i = 0; i < num_agents; ++i) {
        const double* p = agents_flat + i * 9;
        agents[i] = {p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]};
    }
    std::vector<sicnav::StaticObsInput> obs(num_static_obs);
    for (int s = 0; s < num_static_obs; ++s) {
        const double* p = static_obs_flat + s * 4;
        obs[s] = {p[0], p[1], p[2], p[3]};
    }

    constexpr double PI = 3.14159265358979323846;
    std::vector<double> pcos(polygon_sides), psin(polygon_sides);
    double pscale = std::cos(PI / polygon_sides);
    for (int p = 0; p < polygon_sides; ++p) {
        double a = (2.0 * PI * p) / polygon_sides;
        pcos[p] = std::cos(a);
        psin[p] = std::sin(a);
    }

    sicnav::LowerSolveResultCpp r = sicnav::solve_agent_orca_and_sensitivity(
        agent_idx, agents, ego_px, ego_py, ego_vx, ego_vy, ego_rad, obs,
        cfg, pcos, psin, pscale, compute_sens != 0
    );

    out_vel[0] = r.vx;
    out_vel[1] = r.vy;
    out_vel[2] = r.xi;
    out_kkt[0] = r.kkt_primal;
    out_kkt[1] = r.kkt_dual;
    out_kkt[2] = r.kkt_stat;
    out_kkt[3] = r.kkt_comp;
    if (out_dv_dego != nullptr) std::memcpy(out_dv_dego, r.dv_dego, 8 * sizeof(double));
    if (out_dv_dself != nullptr) std::memcpy(out_dv_dself, r.dv_dself, 8 * sizeof(double));
    return r.status;
}

// Solve full receding-horizon Bilevel Interactive MPC (SQP / SQP-RTI / CVMM) in C++17.
// cfg_ints: [horizon, upper_mode(0=SQP,1=RTI), interaction_mode(0=CVMM,1=ORCA), polygon_sides, max_sqp_iters, enable_fallback]
// cfg_doubles: [dt, rho_orca_slack, time_horizon, time_horizon_obst, pref_speed, v_max, v_min, omega_max,
//               max_acc, max_dcc, collision_buffer, static_obs_buffer, q_pos, q_theta, q_v, r_v, r_omega,
//               w_dv, w_domega, term_q_pos, term_q_theta, step_tol, reg_init, trust_v, trust_om, slack_l1, slack_l2, merit_w]
// out_stats: 16 doubles [status, sqp_iters, qp_iters, solve_ms, lower_ms, sens_ms, upper_qp_ms,
//                        upper_prim, upper_dual, kkt_prim, kkt_dual, kkt_stat, kkt_comp, slack_max, fb_flag, 0.0]
int sicnav_solve_bilevel_mpc(
    const double* ego_x0,
    double ego_radius,
    const double* ego_goal,
    int num_agents,
    const double* agents_flat,
    int num_static_obs,
    const double* static_obs_flat,
    const double* prev_controls, // nullptr if no warmstart
    const int* cfg_ints,
    const double* cfg_doubles,
    double* out_controls,      // N * 2
    double* out_ego_traj,      // (N+1) * 4
    double* out_agent_trajs,   // M * (N+1) * 4
    double* out_stats          // 16 doubles
) {
    sicnav::BilevelConfig cfg;
    cfg.horizon = cfg_ints[0];
    cfg.upper_mode = cfg_ints[1];
    cfg.interaction_mode = cfg_ints[2];
    cfg.polygon_sides = cfg_ints[3];
    cfg.max_sqp_iters = cfg_ints[4];
    cfg.enable_safety_fallback = cfg_ints[5];

    cfg.dt = cfg_doubles[0];
    cfg.rho_orca_slack = cfg_doubles[1];
    cfg.time_horizon = cfg_doubles[2];
    cfg.time_horizon_obst = cfg_doubles[3];
    cfg.pref_speed = cfg_doubles[4];
    cfg.v_max = cfg_doubles[5];
    cfg.v_min = cfg_doubles[6];
    cfg.omega_max = cfg_doubles[7];
    cfg.max_acc = cfg_doubles[8];
    cfg.max_dcc = cfg_doubles[9];
    cfg.collision_buffer = cfg_doubles[10];
    cfg.static_obs_buffer = cfg_doubles[11];
    cfg.q_pos = cfg_doubles[12];
    cfg.q_theta = cfg_doubles[13];
    cfg.q_v = cfg_doubles[14];
    cfg.r_v = cfg_doubles[15];
    cfg.r_omega = cfg_doubles[16];
    cfg.w_dv = cfg_doubles[17];
    cfg.w_domega = cfg_doubles[18];
    cfg.term_q_pos = cfg_doubles[19];
    cfg.term_q_theta = cfg_doubles[20];
    cfg.step_tol = cfg_doubles[21];
    cfg.reg_init = cfg_doubles[22];
    cfg.trust_step_v = cfg_doubles[23];
    cfg.trust_step_omega = cfg_doubles[24];
    cfg.slack_l1_weight = cfg_doubles[25];
    cfg.slack_l2_weight = cfg_doubles[26];
    cfg.merit_weight = cfg_doubles[27];

    std::vector<sicnav::AgentInput> agents(num_agents);
    for (int i = 0; i < num_agents; ++i) {
        const double* p = agents_flat + i * 9;
        agents[i] = {p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]};
    }
    std::vector<sicnav::StaticObsInput> obs(num_static_obs);
    for (int s = 0; s < num_static_obs; ++s) {
        const double* p = static_obs_flat + s * 4;
        obs[s] = {p[0], p[1], p[2], p[3]};
    }

    sicnav::MPCOutputCpp r = sicnav::solve_bilevel_mpc_cpp(
        ego_x0, ego_radius, ego_goal, agents, obs, prev_controls, cfg
    );

    std::memcpy(out_controls, r.ego_controls.data(), r.ego_controls.size() * sizeof(double));
    std::memcpy(out_ego_traj, r.ego_trajectory.data(), r.ego_trajectory.size() * sizeof(double));
    if (!r.agent_trajectories.empty()) {
        std::memcpy(out_agent_trajs, r.agent_trajectories.data(), r.agent_trajectories.size() * sizeof(double));
    }

    out_stats[0] = static_cast<double>(r.status);
    out_stats[1] = static_cast<double>(r.sqp_iters);
    out_stats[2] = static_cast<double>(r.qp_iters_total);
    out_stats[3] = r.solve_time_ms;
    out_stats[4] = r.lower_time_ms;
    out_stats[5] = r.sens_time_ms;
    out_stats[6] = r.upper_qp_time_ms;
    out_stats[7] = r.upper_primal_res;
    out_stats[8] = r.upper_dual_res;
    out_stats[9] = r.worst_kkt_primal;
    out_stats[10] = r.worst_kkt_dual;
    out_stats[11] = r.worst_kkt_stat;
    out_stats[12] = r.worst_kkt_comp;
    out_stats[13] = r.slack_used_max;
    out_stats[14] = static_cast<double>(r.fallback_triggered);
    out_stats[15] = 0.0;
    return r.status;
}

}  // extern "C"
