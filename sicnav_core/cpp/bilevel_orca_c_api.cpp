// Clean C ABI wrapper for sicnav_core C++17 Bilevel Interactive MPC kernel.
// Loaded from Python via ctypes with zero pybind11/Cython build dependencies.

#include "bilevel_orca_kernel.hpp"
#include "sparse_riccati_ocp.hpp"
#include "truck_bilevel_sqp.hpp"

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

// Single RK4 step of 49t 8D articulated tractor-trailer model (for exact C++ vs Python parity).
void sicnav_truck_step_rk4(
    const double* x_in,
    const double* u_in,
    double dt,
    int substeps,
    double* x_out
) {
    sicnav::TruckParamsCpp p;
    sicnav::truck_step_rk4(x_in, u_in, dt, p, x_out, substeps);
}

// Full-stack C++17 49t Tractor-Trailer Continuous Bilevel SQP / SQP-RTI solver.
// vehs_flat: V * 22 doubles per vehicle
// vrus_flat: U * 9 doubles per VRU
// boundaries_flat: B * 4 doubles
// cfg_ints: [horizon, upper_mode(0=SQP,1=RTI), interaction_mode(0=CVMM,1=INTERACTIVE), max_sqp_iters, enable_safety_filter, qp_backend(0=AUTO,1=FC,2=SPARSE)]
// cfg_doubles: [dt, veh_buffer, vru_buffer, bnd_buffer, w_lat, w_yaw, w_speed, w_hitch, w_ax, w_ddelta]
// out_stats: 16 doubles
int sicnav_solve_truck_bilevel_mpc(
    const double* ego_x0,
    const double* ref_path_xy,
    int n_path_pts,
    double target_speed,
    int num_vehs,
    const double* vehs_flat,
    int num_vrus,
    const double* vrus_flat,
    int num_boundaries,
    const double* boundaries_flat,
    const double* prev_controls,
    const int* cfg_ints,
    const double* cfg_doubles,
    double* out_controls,   // N * 2
    double* out_ego_traj,   // (N+1) * 8
    double* out_veh_trajs,  // V * (N+1) * 4
    double* out_vru_trajs,  // U * (N+1) * 4
    double* out_stats       // 16 doubles
) {
    sicnav::TruckSQPConfigCpp cfg;
    cfg.horizon = cfg_ints[0];
    cfg.upper_mode = cfg_ints[1];
    cfg.interaction_mode = cfg_ints[2];
    cfg.max_sqp_iters = cfg_ints[3];
    cfg.enable_safety_filter = cfg_ints[4];
    cfg.qp_backend = cfg_ints[5];

    cfg.dt = cfg_doubles[0];
    cfg.veh_buffer = cfg_doubles[1];
    cfg.vru_buffer = cfg_doubles[2];
    cfg.bnd_buffer = cfg_doubles[3];
    cfg.w_lat = cfg_doubles[4];
    cfg.w_yaw = cfg_doubles[5];
    cfg.w_speed = cfg_doubles[6];
    cfg.w_hitch = cfg_doubles[7];
    cfg.w_ax = cfg_doubles[8];
    cfg.w_ddelta = cfg_doubles[9];

    std::vector<sicnav::RoadVehicleInputCpp> vehs(num_vehs);
    for (int i = 0; i < num_vehs; ++i) {
        const double* p = vehs_flat + i * 22;
        vehs[i].agent_id = static_cast<int>(p[0]);
        vehs[i].x = p[1]; vehs[i].y = p[2]; vehs[i].yaw = p[3]; vehs[i].speed = p[4];
        vehs[i].length = p[5]; vehs[i].width = p[6]; vehs[i].target_speed = p[7];
        vehs[i].role = static_cast<int>(p[8]); vehs[i].style = static_cast<int>(p[9]);
        vehs[i].time_headway = p[10]; vehs[i].min_gap = p[11]; vehs[i].max_acc = p[12];
        vehs[i].comf_dcc = p[13]; vehs[i].max_dcc = p[14];
        vehs[i].politeness = p[15]; vehs[i].crit_time_gap = p[16]; vehs[i].min_spatial_gap = p[17];
        vehs[i].conf_x = p[18]; vehs[i].conf_y = p[19];
        vehs[i].stop_line_dist = p[20]; vehs[i].has_priority = static_cast<int>(p[21]);
    }
    std::vector<sicnav::AgentInput> vrus(num_vrus);
    for (int i = 0; i < num_vrus; ++i) {
        const double* p = vrus_flat + i * 9;
        vrus[i] = {p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]};
    }
    std::vector<sicnav::StaticObsInput> bnds(num_boundaries);
    for (int s = 0; s < num_boundaries; ++s) {
        const double* p = boundaries_flat + s * 4;
        bnds[s] = {p[0], p[1], p[2], p[3]};
    }

    sicnav::TruckMPCOutputCpp r = sicnav::solve_truck_bilevel_sqp_cpp(
        ego_x0, ref_path_xy, n_path_pts, target_speed, vehs, vrus, bnds, prev_controls, cfg
    );

    std::memcpy(out_controls, r.controls.data(), r.controls.size() * sizeof(double));
    std::memcpy(out_ego_traj, r.ego_traj.data(), r.ego_traj.size() * sizeof(double));
    if (!r.veh_trajs.empty()) std::memcpy(out_veh_trajs, r.veh_trajs.data(), r.veh_trajs.size() * sizeof(double));
    if (!r.vru_trajs.empty()) std::memcpy(out_vru_trajs, r.vru_trajs.data(), r.vru_trajs.size() * sizeof(double));

    out_stats[0] = static_cast<double>(r.status);
    out_stats[1] = static_cast<double>(r.sqp_iters);
    out_stats[2] = static_cast<double>(r.qp_iters_total);
    out_stats[3] = r.solve_time_ms;
    out_stats[4] = r.min_veh_clear;
    out_stats[5] = r.min_vru_clear;
    out_stats[6] = r.min_bnd_clear;
    out_stats[7] = r.max_hitch_rad;
    out_stats[8] = r.max_lat_accel;
    out_stats[9] = r.max_offtracking;
    out_stats[10] = r.slack_used_max;
    out_stats[11] = static_cast<double>(r.action_modified);
    out_stats[12] = static_cast<double>(r.fallback_triggered);
    out_stats[13] = static_cast<double>(r.used_sparse_backend);
    out_stats[14] = r.qp_solve_time_ms;
    out_stats[15] = 0.0;
    return r.status;
}

// Helper to unpack stage-wise OCP arrays into std::vector<sicnav::SparseOCPStage>.
static std::vector<sicnav::SparseOCPStage> unpack_ocp_stages(
    int N, int nx, int nu,
    const double* A_flat, const double* B_flat, const double* d_flat,
    const double* Q_flat, const double* q_flat,
    const double* R_flat, const double* r_flat, const double* S_flat,
    const double* x_min_flat, const double* x_max_flat,
    const double* u_min_flat, const double* u_max_flat,
    const int* m_per_stage,
    const double* C_flat, const double* D_flat, const double* h_flat
) {
    std::vector<sicnav::SparseOCPStage> stages(N + 1);
    int c_off = 0, d_off = 0;
    for (int k = 0; k <= N; ++k) {
        auto& st = stages[k];
        st.Q.assign(Q_flat + static_cast<size_t>(k) * nx * nx, Q_flat + static_cast<size_t>(k + 1) * nx * nx);
        st.q.assign(q_flat + static_cast<size_t>(k) * nx, q_flat + static_cast<size_t>(k + 1) * nx);
        st.x_min.assign(x_min_flat + static_cast<size_t>(k) * nx, x_min_flat + static_cast<size_t>(k + 1) * nx);
        st.x_max.assign(x_max_flat + static_cast<size_t>(k) * nx, x_max_flat + static_cast<size_t>(k + 1) * nx);
        if (k < N) {
            st.A.assign(A_flat + static_cast<size_t>(k) * nx * nx, A_flat + static_cast<size_t>(k + 1) * nx * nx);
            st.B.assign(B_flat + static_cast<size_t>(k) * nx * nu, B_flat + static_cast<size_t>(k + 1) * nx * nu);
            st.d.assign(d_flat + static_cast<size_t>(k) * nx, d_flat + static_cast<size_t>(k + 1) * nx);
            st.R.assign(R_flat + static_cast<size_t>(k) * nu * nu, R_flat + static_cast<size_t>(k + 1) * nu * nu);
            st.r.assign(r_flat + static_cast<size_t>(k) * nu, r_flat + static_cast<size_t>(k + 1) * nu);
            if (S_flat != nullptr) {
                st.S.assign(S_flat + static_cast<size_t>(k) * nx * nu, S_flat + static_cast<size_t>(k + 1) * nx * nu);
            } else {
                st.S.assign(static_cast<size_t>(nx) * nu, 0.0);
            }
            st.u_min.assign(u_min_flat + static_cast<size_t>(k) * nu, u_min_flat + static_cast<size_t>(k + 1) * nu);
            st.u_max.assign(u_max_flat + static_cast<size_t>(k) * nu, u_max_flat + static_cast<size_t>(k + 1) * nu);
        }
        int mk = m_per_stage ? m_per_stage[k] : 0;
        st.m = mk;
        if (mk > 0) {
            st.C.assign(C_flat + static_cast<size_t>(c_off) * nx, C_flat + static_cast<size_t>(c_off + mk) * nx);
            st.h.assign(h_flat + c_off, h_flat + c_off + mk);
            if (k < N && D_flat != nullptr) {
                st.D.assign(D_flat + static_cast<size_t>(d_off) * nu, D_flat + static_cast<size_t>(d_off + mk) * nu);
                d_off += mk;
            }
            c_off += mk;
        }
    }
    return stages;
}

// Native C++17 O(N) Sparse Stage-Wise Riccati-ADMM OCP Solver.
int sicnav_solve_sparse_riccati_ocp(
    int N, int nx, int nu,
    const double* x_init,
    const double* A_flat, const double* B_flat, const double* d_flat,
    const double* Q_flat, const double* q_flat,
    const double* R_flat, const double* r_flat, const double* S_flat,
    const double* x_min_flat, const double* x_max_flat,
    const double* u_min_flat, const double* u_max_flat,
    const int* m_per_stage,
    const double* C_flat, const double* D_flat, const double* h_flat,
    const int* cfg_ints,       // [max_iters, check_interval, rho_adapt_interval]
    const double* cfg_doubles, // [eps_abs, eps_rel, rho_init, alpha]
    double* out_x,             // (N+1) * nx
    double* out_u,             // N * nu
    double* out_stats          // 10 doubles
) {
    auto stages = unpack_ocp_stages(
        N, nx, nu, A_flat, B_flat, d_flat, Q_flat, q_flat, R_flat, r_flat, S_flat,
        x_min_flat, x_max_flat, u_min_flat, u_max_flat, m_per_stage, C_flat, D_flat, h_flat
    );
    sicnav::SparseOCPConfig cfg;
    if (cfg_ints != nullptr) {
        cfg.max_iters = cfg_ints[0];
        cfg.check_interval = cfg_ints[1];
        cfg.rho_adapt_interval = cfg_ints[2];
    }
    if (cfg_doubles != nullptr) {
        cfg.eps_abs = cfg_doubles[0];
        cfg.eps_rel = cfg_doubles[1];
        cfg.rho_init = cfg_doubles[2];
        cfg.alpha = cfg_doubles[3];
    }
    sicnav::SparseOCPSolution sol = sicnav::solve_sparse_riccati_ocp(N, nx, nu, x_init, stages, cfg);
    std::memcpy(out_x, sol.x.data(), sol.x.size() * sizeof(double));
    std::memcpy(out_u, sol.u.data(), sol.u.size() * sizeof(double));
    out_stats[0] = static_cast<double>(sol.status);
    out_stats[1] = static_cast<double>(sol.iterations);
    out_stats[2] = static_cast<double>(sol.factorizations);
    out_stats[3] = sol.solve_time_ms;
    out_stats[4] = sol.factor_time_ms;
    out_stats[5] = sol.kkt_primal;
    out_stats[6] = sol.kkt_dual;
    out_stats[7] = sol.kkt_stationarity;
    out_stats[8] = sol.kkt_complementarity;
    out_stats[9] = sol.objective;
    return sol.status;
}

// Native C++17 Full-Condensing O(N^3) + Goldfarb-Idnani OCP Solver on the exact same LTV-OCP input
// (for head-to-head apples-to-apples scaling benchmark against O(N) Riccati-ADMM & HPIPM).
int sicnav_solve_full_condensing_ocp(
    int N, int nx, int nu,
    const double* x_init,
    const double* A_flat, const double* B_flat, const double* d_flat,
    const double* Q_flat, const double* q_flat,
    const double* R_flat, const double* r_flat, const double* S_flat,
    const double* x_min_flat, const double* x_max_flat,
    const double* u_min_flat, const double* u_max_flat,
    const int* m_per_stage,
    const double* C_flat, const double* D_flat, const double* h_flat,
    double* out_x,             // (N+1) * nx
    double* out_u,             // N * nu
    double* out_stats          // 10 doubles
) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    auto stages = unpack_ocp_stages(
        N, nx, nu, A_flat, B_flat, d_flat, Q_flat, q_flat, R_flat, r_flat, S_flat,
        x_min_flat, x_max_flat, u_min_flat, u_max_flat, m_per_stage, C_flat, D_flat, h_flat
    );

    const int n_u = N * nu;
    // Condense x_k = c_k + M_k * U, where M_k is (nx x n_u)
    std::vector<double> c_vec(static_cast<size_t>(N + 1) * nx, 0.0);
    std::vector<double> M_mat(static_cast<size_t>(N + 1) * nx * n_u, 0.0);
    for (int i = 0; i < nx; ++i) c_vec[i] = x_init[i];

    for (int k = 0; k < N; ++k) {
        const double* Ak = stages[k].A.data();
        const double* Bk = stages[k].B.data();
        const double* dk = stages[k].d.data();
        const double* ck = &c_vec[static_cast<size_t>(k) * nx];
        double* cn = &c_vec[static_cast<size_t>(k + 1) * nx];
        for (int i = 0; i < nx; ++i) {
            double s = dk[i];
            for (int j = 0; j < nx; ++j) s += Ak[i * nx + j] * ck[j];
            cn[i] = s;
        }
        const double* Mk = &M_mat[static_cast<size_t>(k) * nx * n_u];
        double* Mn = &M_mat[static_cast<size_t>(k + 1) * nx * n_u];
        int active_cols = k * nu;
        for (int i = 0; i < nx; ++i) {
            for (int col = 0; col < active_cols; ++col) {
                double s = 0.0;
                for (int j = 0; j < nx; ++j) s += Ak[i * nx + j] * Mk[j * n_u + col];
                Mn[i * n_u + col] = s;
            }
            for (int j = 0; j < nu; ++j) {
                Mn[i * n_u + active_cols + j] = Bk[i * nu + j];
            }
        }
    }

    // Assemble dense condensed Hessian H (n_u x n_u) and gradient g (n_u)
    std::vector<double> H(static_cast<size_t>(n_u) * n_u, 0.0);
    std::vector<double> g(n_u, 0.0);
    std::vector<double> QM(static_cast<size_t>(nx) * n_u, 0.0);

    for (int k = 0; k <= N; ++k) {
        const double* Qk = stages[k].Q.data();
        const double* qk = stages[k].q.data();
        const double* ck = &c_vec[static_cast<size_t>(k) * nx];
        const double* Mk = &M_mat[static_cast<size_t>(k) * nx * n_u];
        int cols = std::min(k, N) * nu;

        if (cols > 0) {
            // QM = Q_k * M_k (nx x cols)
            for (int i = 0; i < nx; ++i) {
                for (int col = 0; col < cols; ++col) {
                    double s = 0.0;
                    for (int j = 0; j < nx; ++j) s += Qk[i * nx + j] * Mk[j * n_u + col];
                    QM[i * n_u + col] = s;
                }
            }
            // H += M_k^T * QM
            for (int r = 0; r < cols; ++r) {
                for (int c = r; c < cols; ++c) {
                    double s = 0.0;
                    for (int i = 0; i < nx; ++i) s += Mk[i * n_u + r] * QM[i * n_u + c];
                    H[r * n_u + c] += s;
                }
            }
            // g += M_k^T * (Q_k c_k + q_k)
            std::vector<double> Qck(nx, 0.0);
            for (int i = 0; i < nx; ++i) {
                double s = qk[i];
                for (int j = 0; j < nx; ++j) s += Qk[i * nx + j] * ck[j];
                Qck[i] = s;
            }
            for (int r = 0; r < cols; ++r) {
                double s = 0.0;
                for (int i = 0; i < nx; ++i) s += Mk[i * n_u + r] * Qck[i];
                g[r] += s;
            }
        }
        if (k < N) {
            const double* Rk = stages[k].R.data();
            const double* rk = stages[k].r.data();
            const double* Sk = stages[k].S.data();
            int u0 = k * nu;
            for (int i = 0; i < nu; ++i) {
                g[u0 + i] += rk[i];
                for (int j = 0; j < nu; ++j) {
                    if (u0 + j >= u0 + i) H[(u0 + i) * n_u + (u0 + j)] += Rk[i * nu + j];
                }
                // Cross term x_k^T S_k u_k
                for (int lx = 0; lx < nx; ++lx) {
                    double s_val = Sk[lx * nu + i];
                    if (s_val == 0.0) continue;
                    g[u0 + i] += s_val * ck[lx];
                    for (int col = 0; col < cols; ++col) {
                        H[col * n_u + (u0 + i)] += Mk[lx * n_u + col] * s_val;
                    }
                }
            }
        }
    }
    for (int i = 0; i < n_u; ++i) {
        for (int j = 0; j < i; ++j) H[i * n_u + j] = H[j * n_u + i];
    }

    // Build condensed inequalities G U <= h_rhs
    constexpr double INF_THRESH = 1e15;
    std::vector<double> G_rows;
    std::vector<double> h_rhs;
    std::vector<double> row(n_u, 0.0);
    auto push_ineq = [&](const std::vector<double>& r, double rhs) {
        G_rows.insert(G_rows.end(), r.begin(), r.end());
        h_rhs.push_back(rhs);
    };

    for (int k = 0; k <= N; ++k) {
        const double* ck = &c_vec[static_cast<size_t>(k) * nx];
        const double* Mk = &M_mat[static_cast<size_t>(k) * nx * n_u];
        int cols = std::min(k, N) * nu;

        if (k < N) {
            for (int j = 0; j < nu; ++j) {
                if (stages[k].u_max[j] < INF_THRESH) {
                    std::fill(row.begin(), row.end(), 0.0);
                    row[k * nu + j] = 1.0;
                    push_ineq(row, stages[k].u_max[j]);
                }
                if (stages[k].u_min[j] > -INF_THRESH) {
                    std::fill(row.begin(), row.end(), 0.0);
                    row[k * nu + j] = -1.0;
                    push_ineq(row, -stages[k].u_min[j]);
                }
            }
        }
        if (cols > 0) {
            for (int i = 0; i < nx; ++i) {
                if (stages[k].x_max[i] < INF_THRESH) {
                    std::fill(row.begin(), row.end(), 0.0);
                    for (int c = 0; c < cols; ++c) row[c] = Mk[i * n_u + c];
                    push_ineq(row, stages[k].x_max[i] - ck[i]);
                }
                if (stages[k].x_min[i] > -INF_THRESH) {
                    std::fill(row.begin(), row.end(), 0.0);
                    for (int c = 0; c < cols; ++c) row[c] = -Mk[i * n_u + c];
                    push_ineq(row, -(stages[k].x_min[i] - ck[i]));
                }
            }
        }
        int mk = stages[k].m;
        if (mk > 0) {
            const double* Ck = stages[k].C.data();
            const double* Dk = (k < N && !stages[k].D.empty()) ? stages[k].D.data() : nullptr;
            for (int r_idx = 0; r_idx < mk; ++r_idx) {
                const double* cr = Ck + r_idx * nx;
                double c_dot = 0.0;
                for (int i = 0; i < nx; ++i) c_dot += cr[i] * ck[i];
                std::fill(row.begin(), row.end(), 0.0);
                for (int c = 0; c < cols; ++c) {
                    double s = 0.0;
                    for (int i = 0; i < nx; ++i) s += cr[i] * Mk[i * n_u + c];
                    row[c] = s;
                }
                if (Dk) {
                    const double* dr = Dk + r_idx * nu;
                    for (int j = 0; j < nu; ++j) row[k * nu + j] += dr[j];
                }
                push_ineq(row, stages[k].h[r_idx] - c_dot);
            }
        }
    }

    auto tf_end = Clock::now();
    int m_tot = static_cast<int>(h_rhs.size());
    sicnav::QPSolution qp = sicnav::solve_dual_active_set_qp(H.data(), g.data(), G_rows.data(), h_rhs.data(), n_u, m_tot, 1000);

    // Recover x trajectory via forward dynamics rollout
    std::vector<double> x_traj(static_cast<size_t>(N + 1) * nx, 0.0);
    for (int i = 0; i < nx; ++i) x_traj[i] = x_init[i];
    for (int k = 0; k < N; ++k) {
        const double* Ak = stages[k].A.data();
        const double* Bk = stages[k].B.data();
        const double* dk = stages[k].d.data();
        const double* xk = &x_traj[static_cast<size_t>(k) * nx];
        const double* uk = &qp.z[static_cast<size_t>(k) * nu];
        double* xn = &x_traj[static_cast<size_t>(k + 1) * nx];
        for (int i = 0; i < nx; ++i) {
            double s = dk[i];
            for (int j = 0; j < nx; ++j) s += Ak[i * nx + j] * xk[j];
            for (int j = 0; j < nu; ++j) s += Bk[i * nu + j] * uk[j];
            xn[i] = s;
        }
    }

    double solve_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    double condense_ms = std::chrono::duration<double, std::milli>(tf_end - t0).count();
    std::memcpy(out_x, x_traj.data(), x_traj.size() * sizeof(double));
    std::memcpy(out_u, qp.z.data(), qp.z.size() * sizeof(double));
    out_stats[0] = static_cast<double>(qp.status);
    out_stats[1] = static_cast<double>(qp.iterations);
    out_stats[2] = 1.0;
    out_stats[3] = solve_ms;
    out_stats[4] = condense_ms;
    out_stats[5] = qp.kkt_primal;
    out_stats[6] = qp.kkt_dual;
    out_stats[7] = qp.kkt_stat;
    out_stats[8] = qp.kkt_comp;
    double qp_obj = 0.0;
    for (int i = 0; i < n_u; ++i) {
        double Hz = 0.0;
        for (int j = 0; j < n_u; ++j) Hz += H[i * n_u + j] * qp.z[j];
        qp_obj += 0.5 * qp.z[i] * Hz + g[i] * qp.z[i];
    }
    out_stats[9] = qp_obj;
    return static_cast<int>(qp.status);
}

}  // extern "C"
