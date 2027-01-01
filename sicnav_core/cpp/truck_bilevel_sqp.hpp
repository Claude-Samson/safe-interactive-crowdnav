#pragma once
// Native C++17 49-Ton Articulated Tractor-Semitrailer Continuous Bilevel SQP / SQP-RTI Kernel.
//
// Full-stack C++17 implementation:
//  1. 8D dual-regime dynamic single-track + articulated semitrailer model (RK4, 49t, 20.5m)
//     matching `sicnav_core/vehicle_models/tractor_trailer.py` to machine precision.
//  2. Analytical 8-circle multi-body envelope (3 tractor + 5 trailer) with exact Jacobians
//     w.r.t. BOTH tractor heading psi1 AND trailer heading psi2 (explicit off-tracking control).
//  3. Coupled heterogeneous road-agent responses & sensitivities:
//       - Road vehicles: smooth IDM + MOBIL/Gap Acceptance + Intersection TTA negotiation
//       - VRUs (pedestrians & cyclists): reused C++17 Goldfarb-Idnani ORCA + KKT implicit diff
//  4. Full-condensed continuous SQP / SQP-RTI QP over truck controls du in R^{2N}
//     (hard-first 2N-dim QP via Goldfarb-Idnani + minimal-slack elastic feasibility recovery)
//     enforcing multi-body swept clearance, hitch jackknife guard, and rollover lat-accel guard.
//  5. Independent native C++17 multi-body swept-volume hard safety filter + stabilizing brake.

#include "bilevel_orca_kernel.hpp"
#include "dual_active_set_qp.hpp"
#include "sparse_riccati_ocp.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace sicnav {

struct TruckParamsCpp {
    // Geometry (49t articulated: 7.5m tractor + 13.0m semitrailer = 20.5m)
    double tractor_length = 7.5;
    double tractor_width = 2.55;
    double tractor_wheelbase = 4.5;
    double tractor_front_overhang = 1.5;
    double tractor_rear_overhang = 1.5;
    double hitch_offset = 0.2;

    double trailer_length = 13.0;
    double trailer_width = 2.55;
    double trailer_wheelbase = 9.0;
    double trailer_front_overhang = 1.0;
    double trailer_rear_overhang = 3.0;

    // Mass & tires (49,000 kg)
    double m_tractor = 9000.0;
    double m_trailer = 40000.0;
    double iz_tractor = 35000.0;
    double lf1 = 2.0;
    double lr1 = 2.5;
    double cf1 = 2.2e5;
    double cr1 = 4.0e5;
    double mu_tire = 0.70;
    double gravity = 9.81;

    // Operational & stability limits
    double v_max = 22.5;
    double v_min = 0.0;
    double max_acc = 1.2;
    double max_dcc = -4.0;
    double max_steer = 0.52;
    double max_steer_rate = 0.35;
    double max_hitch_angle = 0.785;
    double max_lat_accel = 2.5;
    double v_dyn_blend = 3.5;
};

struct TruckSQPConfigCpp {
    int horizon = 8;
    double dt = 0.25;
    int upper_mode = 1;       // 0 = SQP, 1 = SQP_RTI
    int interaction_mode = 1; // 0 = CVMM, 1 = INTERACTIVE
    int max_sqp_iters = 6;
    int enable_safety_filter = 1;
    int qp_backend = 0;           // 0 = AUTO, 1 = FULL_CONDENSING_GI, 2 = SPARSE_RICCATI_IPM
    int auto_sparse_horizon = 45; // Data-calibrated end-to-end crossover: O(N) Sparse Riccati-IPM for N >= 45

    // Buffers (m)
    double veh_buffer = 1.1;
    double vru_buffer = 0.9;
    double bnd_buffer = 0.25;

    // Cost weights
    double w_lat = 2.2;
    double w_yaw = 8.0;
    double w_speed = 1.2;
    double w_hitch = 0.6;
    double w_ax = 0.4;
    double w_ddelta = 6.0;
    double w_dax = 0.6;
    double w_dddelta = 2.0;
    double term_scale = 3.5;

    // SQP globalization
    double step_tol = 1e-3;
    double reg_init = 0.08;
    double reg_min = 1e-4;
    double reg_max = 1e3;
    double trust_ax = 1.8;
    double trust_ddelta = 0.22;
    double slack_l1 = 3000.0;
    double slack_l2 = 30000.0;
    double merit_w = 5000.0;
    int ls_max_steps = 5;

    TruckParamsCpp params;
};

struct RoadVehicleInputCpp {
    int agent_id = 0;
    double x = 0.0, y = 0.0, yaw = 0.0, speed = 0.0;
    double length = 4.6, width = 1.9;
    double target_speed = 16.0;
    int role = 0;  // 0=lane_follower, 1=adjacent_merge, 2=intersection
    int style = 1; // 0=CAUTIOUS, 1=NORMAL, 2=ASSERTIVE
    // IDM
    double time_headway = 1.5;
    double min_gap = 2.5;
    double max_acc = 2.0;
    double comf_dcc = 2.5;
    double max_dcc = -6.0;
    // MOBIL / Gap
    double politeness = 0.35;
    double crit_time_gap = 1.4;
    double min_spatial_gap = 4.0;
    double lat_influence_w = 2.6;
    double yield_sharpness = 2.5;
    // Intersection
    double conf_x = 0.0, conf_y = 0.0;
    double stop_line_dist = 5.0;
    int has_priority = 0;
    double tta_margin = 0.8;
};

inline double sigmoid_cpp(double x) {
    x = std::max(-40.0, std::min(40.0, x));
    return 1.0 / (1.0 + std::exp(-x));
}

inline double softplus_cpp(double x, double beta = 4.0) {
    double bx = beta * x;
    if (bx > 30.0) return x;
    if (bx < -30.0) return 0.0;
    return std::log1p(std::exp(bx)) / beta;
}

// --- 8D Articulated Tractor-Trailer Dynamics ---
inline double truck_lat_accel(const double x[8], const TruckParamsCpp& p) {
    double vx = x[4], r1 = x[6], delta = x[7];
    double ay_kin = (vx * vx / p.tractor_wheelbase) * std::tan(delta);
    double ay_dyn = vx * r1;
    double alpha = std::max(0.0, std::min(1.0, (vx - 1.5) / std::max(p.v_dyn_blend, 1.0)));
    return (1.0 - alpha) * ay_kin + alpha * ay_dyn;
}

inline void truck_rhs(const double x[8], const double u[2], const TruckParamsCpp& p, double dx[8]) {
    double psi1 = x[2], psi2 = x[3], vx = x[4], vy1 = x[5], r1 = x[6], delta = x[7];
    double ax = u[0], d_delta = u[1];

    double vx_pos = std::max(0.0, vx);
    double phi = wrap_angle(psi1 - psi2);
    double r1_kin = (vx_pos / p.tractor_wheelbase) * std::tan(delta);
    double psi2_dot_kin = (vx_pos * std::sin(phi) - p.hitch_offset * r1 * std::cos(phi)) / p.trailer_wheelbase;

    double alpha_blend = std::max(0.0, std::min(1.0, (vx_pos - 1.5) / std::max(p.v_dyn_blend, 1.0)));
    double vy1_dot = 0.0, r1_dot = 0.0, psi1_dot = 0.0;

    if (alpha_blend > 1e-4) {
        double vx_safe = std::max(vx_pos, 2.0);
        double alpha_f = delta - std::atan2(vy1 + p.lf1 * r1, vx_safe);
        double alpha_r = -std::atan2(vy1 - p.lr1 * r1, vx_safe);

        double fz_f = p.m_tractor * p.gravity * (p.lr1 / p.tractor_wheelbase);
        double fz_r = (p.m_tractor * (p.lf1 / p.tractor_wheelbase) + 0.35 * p.m_trailer) * p.gravity;
        double fy_f_max = p.mu_tire * fz_f;
        double fy_r_max = p.mu_tire * fz_r;

        double fy_f = fy_f_max * std::tanh((p.cf1 * alpha_f) / std::max(fy_f_max, 1.0));
        double fy_r = fy_r_max * std::tanh((p.cr1 * alpha_r) / std::max(fy_r_max, 1.0));

        double m_eff = p.m_tractor + 0.30 * p.m_trailer;
        double vy1_dot_dyn = (fy_f + fy_r) / m_eff - vx_safe * r1;
        double r1_dot_dyn = (p.lf1 * fy_f - p.lr1 * fy_r) / p.iz_tractor;

        double vy1_dot_kin = -vy1 / 0.25;
        double r1_dot_kin = (r1_kin - r1) / 0.25;

        vy1_dot = (1.0 - alpha_blend) * vy1_dot_kin + alpha_blend * vy1_dot_dyn;
        r1_dot = (1.0 - alpha_blend) * r1_dot_kin + alpha_blend * r1_dot_dyn;
        psi1_dot = (1.0 - alpha_blend) * r1_kin + alpha_blend * r1;
    } else {
        vy1_dot = -vy1 / 0.20;
        r1_dot = (r1_kin - r1) / 0.20;
        psi1_dot = r1_kin;
    }

    double vy_hitch = vy1 + p.hitch_offset * r1;
    double psi2_dot_dyn = (vx_pos * std::sin(phi) - vy_hitch * std::cos(phi)) / p.trailer_wheelbase;
    double psi2_dot = (1.0 - alpha_blend) * psi2_dot_kin + alpha_blend * psi2_dot_dyn;

    double c1 = std::cos(psi1), s1 = std::sin(psi1);
    dx[0] = vx_pos * c1 - vy1 * s1;
    dx[1] = vx_pos * s1 + vy1 * c1;
    dx[2] = psi1_dot;
    dx[3] = psi2_dot;
    dx[4] = ax;
    dx[5] = vy1_dot;
    dx[6] = r1_dot;
    dx[7] = d_delta;
}

inline void truck_step_rk4(
    const double x_in[8],
    const double u_in[2],
    double dt,
    const TruckParamsCpp& p,
    double x_out[8],
    int substeps = 2
) {
    double u[2] = {
        std::max(p.max_dcc, std::min(p.max_acc, u_in[0])),
        std::max(-p.max_steer_rate, std::min(p.max_steer_rate, u_in[1]))
    };
    double x[8];
    for (int i = 0; i < 8; ++i) x[i] = x_in[i];
    double h = dt / std::max(1, substeps);

    double k1[8], k2[8], k3[8], k4[8], xt[8];
    for (int s = 0; s < std::max(1, substeps); ++s) {
        truck_rhs(x, u, p, k1);
        for (int i = 0; i < 8; ++i) xt[i] = x[i] + 0.5 * h * k1[i];
        truck_rhs(xt, u, p, k2);
        for (int i = 0; i < 8; ++i) xt[i] = x[i] + 0.5 * h * k2[i];
        truck_rhs(xt, u, p, k3);
        for (int i = 0; i < 8; ++i) xt[i] = x[i] + h * k3[i];
        truck_rhs(xt, u, p, k4);
        for (int i = 0; i < 8; ++i) x[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        x[4] = std::max(p.v_min, std::min(p.v_max, x[4]));
        x[7] = std::max(-p.max_steer, std::min(p.max_steer, x[7]));
    }
    for (int i = 0; i < 8; ++i) x_out[i] = x[i];
}

inline void truck_linearize(
    const double x[8],
    const double u[2],
    double dt,
    const TruckParamsCpp& p,
    double Fx[64],
    double Fu[16]
) {
    constexpr double eps = 1e-5;
    double xp[8], xm[8], x_pert[8], u_pert[2];
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 8; ++i) x_pert[i] = x[i];
        x_pert[j] = x[j] + eps;
        truck_step_rk4(x_pert, u, dt, p, xp, 1);
        x_pert[j] = x[j] - eps;
        truck_step_rk4(x_pert, u, dt, p, xm, 1);
        for (int i = 0; i < 8; ++i) Fx[i * 8 + j] = (xp[i] - xm[i]) / (2.0 * eps);
    }
    for (int j = 0; j < 2; ++j) {
        u_pert[0] = u[0]; u_pert[1] = u[1];
        u_pert[j] = u[j] + eps;
        truck_step_rk4(x, u_pert, dt, p, xp, 1);
        u_pert[j] = u[j] - eps;
        truck_step_rk4(x, u_pert, dt, p, xm, 1);
        for (int i = 0; i < 8; ++i) Fu[i * 2 + j] = (xp[i] - xm[i]) / (2.0 * eps);
    }
}

// --- 8-Circle Multi-Body Geometry & Exact Analytical Jacobians ---
struct TruckBodyGeometry {
    static constexpr double TRACTOR_OFF[3] = {-0.25, 2.25, 4.75};
    static constexpr double TRAILER_OFF[5] = {-10.7, -8.1, -5.5, -2.9, -0.3};

    static inline void body_radii(const TruckParamsCpp& p, double radii[8]) {
        double r_t = std::hypot(0.5 * p.tractor_width, 1.25);
        double r_tr = std::hypot(0.5 * p.trailer_width, 1.30);
        for (int i = 0; i < 3; ++i) radii[i] = r_t;
        for (int i = 3; i < 8; ++i) radii[i] = r_tr;
    }

    static inline void body_centers(const double x[8], const TruckParamsCpp& p, double c_xy[16]) {
        double c1 = std::cos(x[2]), s1 = std::sin(x[2]);
        double c2 = std::cos(x[3]), s2 = std::sin(x[3]);
        double hx = x[0] + p.hitch_offset * c1;
        double hy = x[1] + p.hitch_offset * s1;
        for (int i = 0; i < 3; ++i) {
            c_xy[2 * i + 0] = x[0] + TRACTOR_OFF[i] * c1;
            c_xy[2 * i + 1] = x[1] + TRACTOR_OFF[i] * s1;
        }
        for (int i = 0; i < 5; ++i) {
            c_xy[2 * (3 + i) + 0] = hx + TRAILER_OFF[i] * c2;
            c_xy[2 * (3 + i) + 1] = hy + TRAILER_OFF[i] * s2;
        }
    }

    // Exact Jacobian dc_b / d[x1, y1, psi1, psi2] (2 x 4) for circle b in 0..7
    static inline void circle_jacobian_4(int b, const double x[8], const TruckParamsCpp& p, double J2x4[8]) {
        double c1 = std::cos(x[2]), s1 = std::sin(x[2]);
        double c2 = std::cos(x[3]), s2 = std::sin(x[3]);
        J2x4[0] = 1.0; J2x4[1] = 0.0;
        J2x4[4] = 0.0; J2x4[5] = 1.0;
        if (b < 3) {
            double d = TRACTOR_OFF[b];
            J2x4[2] = -d * s1; J2x4[3] = 0.0;
            J2x4[6] =  d * c1; J2x4[7] = 0.0;
        } else {
            double d = TRAILER_OFF[b - 3];
            J2x4[2] = -p.hitch_offset * s1; J2x4[3] = -d * s2;
            J2x4[6] =  p.hitch_offset * c1; J2x4[7] =  d * c2;
        }
    }

    static inline double offtracking(const double x[8], const TruckParamsCpp& p) {
        double c1 = std::cos(x[2]), s1 = std::sin(x[2]);
        double c2 = std::cos(x[3]), s2 = std::sin(x[3]);
        double tax = x[0] + p.hitch_offset * c1 - p.trailer_wheelbase * c2;
        double tay = x[1] + p.hitch_offset * s1 - p.trailer_wheelbase * s2;
        return std::abs((tax - x[0]) * (-s1) + (tay - x[1]) * c1);
    }
};

constexpr double TruckBodyGeometry::TRACTOR_OFF[3];
constexpr double TruckBodyGeometry::TRAILER_OFF[5];

// --- Road Vehicle Interactive Responses (IDM + MOBIL + Intersection) ---
inline double eval_idm_accel_cpp(double v, double v_lead, double gap, const RoadVehicleInputCpp& veh) {
    double v_pos = std::max(0.0, v);
    double s_safe = std::max(0.5, gap);
    double dv = v_pos - v_lead;
    double v0 = std::max(0.5, veh.target_speed);
    double sqrt_ab = 2.0 * std::sqrt(veh.max_acc * std::max(0.2, veh.comf_dcc));
    double s_star = veh.min_gap + softplus_cpp(v_pos * veh.time_headway + (v_pos * dv) / sqrt_ab, 4.0);
    double fr = std::pow(v_pos / v0, 4.0);
    double ir = (s_star / s_safe) * (s_star / s_safe);
    double a = veh.max_acc * (1.0 - fr - ir);
    return std::max(veh.max_dcc, std::min(veh.max_acc, a));
}

inline double eval_vehicle_accel_cpp(
    int v_idx,
    const std::vector<RoadVehicleInputCpp>& vehs,
    double ego_px, double ego_py, double ego_vx, double ego_vy,
    double ego_len
) {
    const RoadVehicleInputCpp& v = vehs[v_idx];
    double hx = std::cos(v.yaw), hy = std::sin(v.yaw);
    double nx = -hy, ny = hx;

    if (v.role == 2) {
        // Intersection TTA negotiation
        double dist_v = (v.conf_x - v.x) * hx + (v.conf_y - v.y) * hy;
        if (dist_v < -0.5 * v.length) {
            return eval_idm_accel_cpp(v.speed, v.target_speed, 200.0, v);
        }
        double ex = v.conf_x - ego_px, ey = v.conf_y - ego_py;
        double dist_e = std::hypot(ex, ey);
        double e_spd = (ego_vx * ex + ego_vy * ey) / std::max(dist_e, 1e-3);
        double e_app = sigmoid_cpp(2.0 * (e_spd + 0.5)) * sigmoid_cpp(0.5 * (28.0 - dist_e));
        double tta_v = std::max(0.0, dist_v) / std::max(v.speed, 1.5);
        double tta_e = std::max(0.0, dist_e - 0.5 * ego_len) / std::max(e_spd, 1.5);
        double style_bias = (v.style == 0) ? 0.8 : ((v.style == 2) ? -0.8 : 0.0);
        double prio_bias = (v.has_priority != 0) ? -1.2 : 0.6;
        double e_in_box = sigmoid_cpp(2.5 * (0.6 * ego_len + 3.0 - dist_e));
        double p_y_tta = sigmoid_cpp(2.2 * ((tta_v - tta_e) + style_bias + prio_bias - v.tta_margin));
        double p_y = std::max(e_in_box, e_app * p_y_tta);

        double a_free = eval_idm_accel_cpp(v.speed, v.target_speed, 200.0, v);
        double gap_stop = std::max(0.5, dist_v - v.stop_line_dist - 0.5 * v.length);
        double a_stop = eval_idm_accel_cpp(v.speed, 0.0, gap_stop, v);
        return std::max(v.max_dcc, std::min(v.max_acc, a_free + p_y * std::min(0.0, a_stop - a_free)));
    }

    // Lane follower or adjacent merge (IDM + MOBIL/Gap)
    int lead_idx = -1;
    double best_lon = std::numeric_limits<double>::infinity();
    for (int j = 0; j < static_cast<int>(vehs.size()); ++j) {
        if (j == v_idx) continue;
        double rx = vehs[j].x - v.x, ry = vehs[j].y - v.y;
        double lon = rx * hx + ry * hy;
        double lat = std::abs(rx * nx + ry * ny);
        if (lon > 0.0 && lat < 1.8 && lon < best_lon) {
            best_lon = lon;
            lead_idx = j;
        }
    }
    double a_base;
    if (lead_idx >= 0) {
        const auto& lv = vehs[lead_idx];
        double gap_l = std::max(0.5, best_lon - 0.5 * (v.length + lv.length));
        double vl_proj = lv.speed * (std::cos(lv.yaw) * hx + std::sin(lv.yaw) * hy);
        a_base = eval_idm_accel_cpp(v.speed, vl_proj, gap_l, v);
    } else {
        a_base = eval_idm_accel_cpp(v.speed, v.target_speed, 200.0, v);
    }

    double rx = ego_px - v.x, ry = ego_py - v.y;
    double lon_e = rx * hx + ry * hy;
    double lat_e = std::abs(rx * nx + ry * ny);
    double net_gap = lon_e - 0.5 * (v.length + ego_len);
    double v_ego_lon = ego_vx * hx + ego_vy * hy;

    double ahead_gate = sigmoid_cpp(1.2 * (lon_e + 0.3 * ego_len));
    double lat_norm = lat_e / std::max(v.lat_influence_w, 0.5);
    double w_lat = std::exp(-1.5 * lat_norm * lat_norm);
    double time_gap = net_gap / std::max(v.speed, 1.5);
    double gap_margin = (time_gap - v.crit_time_gap) + 0.15 * (net_gap - v.min_spatial_gap);
    double pol_bias = 1.5 * (v.politeness - 0.25);
    double same_lane = sigmoid_cpp(4.0 * (1.35 - lat_e));
    double p_y_m = sigmoid_cpp(v.yield_sharpness * (gap_margin + pol_bias));
    double p_y = std::max(same_lane, p_y_m);

    double a_yield = eval_idm_accel_cpp(v.speed, v_ego_lon, std::max(0.5, net_gap), v);
    double a_eff = a_base + (ahead_gate * w_lat * p_y) * std::min(0.0, a_yield - a_base);
    return std::max(v.max_dcc, std::min(v.max_acc, a_eff));
}

// --- Polyline projection & lookahead helpers ---
struct PolyProj {
    int seg_idx = 0;
    double cx = 0.0, cy = 0.0;
    double tx = 1.0, ty = 0.0;
    double lat_err = 0.0;
};

inline PolyProj project_polyline_cpp(double px, double py, const double* path_xy, int n_pts) {
    PolyProj best;
    double best_d2 = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n_pts - 1; ++i) {
        double x1 = path_xy[2 * i], y1 = path_xy[2 * i + 1];
        double sx = path_xy[2 * (i + 1)] - x1, sy = path_xy[2 * (i + 1) + 1] - y1;
        double s2 = sx * sx + sy * sy;
        if (s2 <= 1e-12) continue;
        double t = std::max(0.0, std::min(1.0, ((px - x1) * sx + (py - y1) * sy) / s2));
        double cx = x1 + t * sx, cy = y1 + t * sy;
        double d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
        if (d2 < best_d2) {
            best_d2 = d2;
            best.seg_idx = i;
            best.cx = cx;
            best.cy = cy;
            double sl = std::sqrt(s2);
            best.tx = sx / sl;
            best.ty = sy / sl;
        }
    }
    best.lat_err = (px - best.cx) * (-best.ty) + (py - best.cy) * best.tx;
    return best;
}

inline void lookahead_polyline_cpp(
    double px, double py, const double* path_xy, int n_pts, double lh_dist,
    double& out_x, double& out_y, double& out_yaw
) {
    PolyProj pr = project_polyline_cpp(px, py, path_xy, n_pts);
    double rem = lh_dist;
    double cx = pr.cx, cy = pr.cy, tx = pr.tx, ty = pr.ty;
    for (int i = pr.seg_idx; i < n_pts - 1; ++i) {
        double ex = path_xy[2 * (i + 1)], ey = path_xy[2 * (i + 1) + 1];
        double sx = ex - cx, sy = ey - cy;
        double sl = std::hypot(sx, sy);
        if (sl >= rem && sl > 1e-6) {
            tx = sx / sl; ty = sy / sl;
            cx += rem * tx; cy += rem * ty;
            rem = 0.0;
            break;
        }
        rem -= sl;
        cx = ex; cy = ey;
        if (sl > 1e-6) { tx = sx / sl; ty = sy / sl; }
    }
    out_x = cx; out_y = cy; out_yaw = std::atan2(ty, tx);
}

inline double swept_pair_dist_cpp(double a0x, double a0y, double a1x, double a1y,
                                  double b0x, double b0y, double b1x, double b1y) {
    double p0x = a0x - b0x, p0y = a0y - b0y;
    double dpx = (a1x - a0x) - (b1x - b0x), dpy = (a1y - a0y) - (b1y - b0y);
    double a = dpx * dpx + dpy * dpy;
    if (a <= 1e-14) return std::hypot(p0x, p0y);
    double t = std::max(0.0, std::min(1.0, -(p0x * dpx + p0y * dpy) / a));
    return std::hypot(p0x + t * dpx, p0y + t * dpy);
}

struct TruckMPCOutputCpp {
    std::vector<double> controls;       // N * 2
    std::vector<double> ego_traj;       // (N+1) * 8
    std::vector<double> veh_trajs;      // V * (N+1) * 4  [x, y, yaw, speed]
    std::vector<double> vru_trajs;      // U * (N+1) * 4  [x, y, vx, vy]
    int status = 0;
    int sqp_iters = 0;
    int qp_iters_total = 0;
    double solve_time_ms = 0.0;
    double min_veh_clear = 999.0;
    double min_vru_clear = 999.0;
    double min_bnd_clear = 999.0;
    double max_hitch_rad = 0.0;
    double max_lat_accel = 0.0;
    double max_offtracking = 0.0;
    double slack_used_max = 0.0;
    int action_modified = 0;
    int fallback_triggered = 0;
    int used_sparse_backend = 0;
    double qp_solve_time_ms = 0.0;
};

inline TruckMPCOutputCpp solve_truck_bilevel_sqp_cpp(
    const double ego_x0[8],
    const double* ref_path_xy,
    int n_path_pts,
    double target_speed,
    const std::vector<RoadVehicleInputCpp>& vehs_init,
    const std::vector<AgentInput>& vrus_init,
    const std::vector<StaticObsInput>& boundaries_all,
    const double* prev_controls,
    const TruckSQPConfigCpp& cfg
) {
    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();

    TruckMPCOutputCpp out;
    const TruckParamsCpp& p = cfg.params;
    const int N = cfg.horizon;
    const double dt = cfg.dt;
    const int nu_tot = 2 * N;
    const int V = static_cast<int>(vehs_init.size());
    const int U = static_cast<int>(vrus_init.size());
    const double ego_len_tot = p.tractor_length + p.trailer_length;
    const double hw_truck = 0.5 * p.tractor_width;
    double body_rad[8];
    TruckBodyGeometry::body_radii(p, body_rad);

    // Local boundary culling once per cycle
    double cull_r = std::max(45.0, N * dt * std::max(ego_x0[4], target_speed) + 30.0);
    std::vector<StaticObsInput> boundaries;
    boundaries.reserve(boundaries_all.size());
    for (const auto& o : boundaries_all) {
        double d1 = std::hypot(o.p1x - ego_x0[0], o.p1y - ego_x0[1]);
        double d2 = std::hypot(o.p2x - ego_x0[0], o.p2y - ego_x0[1]);
        double dm = std::hypot(0.5 * (o.p1x + o.p2x) - ego_x0[0], 0.5 * (o.p1y + o.p2y) - ego_x0[1]);
        double slen = std::hypot(o.p2x - o.p1x, o.p2y - o.p1y);
        if (std::min({d1, d2, dm}) <= cull_r || slen > 50.0) {
            boundaries.push_back(o);
        }
    }
    const int B = static_cast<int>(boundaries.size());

    // Precompute ORCA polygon normals for VRUs
    BilevelConfig orca_cfg;
    orca_cfg.dt = dt;
    orca_cfg.polygon_sides = 16;
    constexpr double PI = 3.14159265358979323846;
    std::vector<double> pcos(16), psin(16);
    double pscale = std::cos(PI / 16.0);
    for (int i = 0; i < 16; ++i) {
        double a = (2.0 * PI * i) / 16.0;
        pcos[i] = std::cos(a);
        psin[i] = std::sin(a);
    }

    // Helper: rollout ego truck controls -> (N+1) x 8
    auto rollout_ego = [&](const std::vector<double>& u_seq, std::vector<double>& x_seq) {
        x_seq.assign(static_cast<size_t>(N + 1) * 8, 0.0);
        for (int i = 0; i < 8; ++i) x_seq[i] = ego_x0[i];
        for (int k = 0; k < N; ++k) {
            truck_step_rk4(&x_seq[k * 8], &u_seq[k * 2], dt, p, &x_seq[(k + 1) * 8], 1);
        }
    };

    // Build curvature-safe pure-pursuit warm-start controls (blended with shifted prev_controls if available)
    std::vector<double> u(nu_tot, 0.0);
    {
        double xc[8];
        for (int i = 0; i < 8; ++i) xc[i] = ego_x0[i];
        for (int k = 0; k < N; ++k) {
            double lh = std::max(7.5, std::min(20.0, 1.3 * xc[4] + 6.5));
            double tx, ty, tyaw;
            lookahead_polyline_cpp(xc[0], xc[1], ref_path_xy, n_path_pts, lh, tx, ty, tyaw);
            double alpha = wrap_angle(std::atan2(ty - xc[1], tx - xc[0]) - xc[2]);
            double ld = std::max(3.5, std::hypot(tx - xc[0], ty - xc[1]));
            double delta_des = std::atan2(2.0 * p.tractor_wheelbase * std::sin(alpha), ld);
            if (xc[4] > 3.0) {
                double mt = (0.85 * p.max_lat_accel * p.tractor_wheelbase) / (xc[4] * xc[4]);
                double md = std::atan(mt);
                delta_des = std::max(-md, std::min(md, delta_des));
            }
            delta_des = std::max(-p.max_steer, std::min(p.max_steer, delta_des));
            double dd = std::max(-p.max_steer_rate, std::min(p.max_steer_rate, (delta_des - xc[7]) / dt));

            double v_cap = target_speed;
            if (std::abs(delta_des) > 0.07) {
                v_cap = std::min(v_cap, std::sqrt(0.75 * p.max_lat_accel * p.tractor_wheelbase / std::max(std::abs(std::tan(delta_des)), 1e-3)));
            }
            double ax = std::max(p.max_dcc, std::min(p.max_acc, (v_cap - xc[4]) / std::max(0.75, dt * 3.0)));
            if (prev_controls != nullptr) {
                int src = std::min(k + 1, N - 1);
                // Blend warm-start with tracker to remain stable under sharp curvature transitions
                ax = 0.65 * prev_controls[src * 2 + 0] + 0.35 * ax;
                dd = 0.50 * prev_controls[src * 2 + 1] + 0.50 * dd;
            }
            ax = std::max(p.max_dcc, std::min(p.max_acc, ax));
            dd = std::max(-p.max_steer_rate, std::min(p.max_steer_rate, dd));
            u[k * 2 + 0] = ax;
            u[k * 2 + 1] = dd;
            double xn[8];
            truck_step_rk4(xc, &u[k * 2], dt, p, xn, 1);
            for (int i = 0; i < 8; ++i) xc[i] = xn[i];
        }
    }

    std::vector<double> ego_traj;
    rollout_ego(u, ego_traj);

    // Helper: coupled heterogeneous rollout + sensitivities d_veh[k][2*V][t][4] and d_vru[k][2*U][t][4]
    // where Ego sensitivity cols are [x1, y1, psi1, vx] (indices 0, 1, 2, 4 of 8D state!)
    auto rollout_agents = [&](
        const std::vector<double>& x_e,
        bool compute_sens,
        std::vector<double>& v_trajs,
        std::vector<double>& u_trajs,
        std::vector<double>& d_veh_p,  // [k * (2*V) + 2*j + xy] * (N+1)*4 + t*4 + c
        std::vector<double>& d_vru_p   // [k * (2*U) + 2*i + xy] * (N+1)*4 + t*4 + c
    ) {
        v_trajs.assign(static_cast<size_t>(V) * (N + 1) * 4, 0.0);
        u_trajs.assign(static_cast<size_t>(U) * (N + 1) * 4, 0.0);
        if (compute_sens) {
            d_veh_p.assign(static_cast<size_t>(N + 1) * (2 * V) * (N + 1) * 4, 0.0);
            d_vru_p.assign(static_cast<size_t>(N + 1) * (2 * U) * (N + 1) * 4, 0.0);
        }

        std::vector<RoadVehicleInputCpp> cur_v = vehs_init;
        std::vector<AgentInput> cur_u = vrus_init;
        for (int j = 0; j < V; ++j) {
            v_trajs[(j * (N + 1) + 0) * 4 + 0] = cur_v[j].x;
            v_trajs[(j * (N + 1) + 0) * 4 + 1] = cur_v[j].y;
            v_trajs[(j * (N + 1) + 0) * 4 + 2] = cur_v[j].yaw;
            v_trajs[(j * (N + 1) + 0) * 4 + 3] = cur_v[j].speed;
        }
        for (int i = 0; i < U; ++i) {
            u_trajs[(i * (N + 1) + 0) * 4 + 0] = cur_u[i].x;
            u_trajs[(i * (N + 1) + 0) * 4 + 1] = cur_u[i].y;
            u_trajs[(i * (N + 1) + 0) * 4 + 2] = cur_u[i].vx;
            u_trajs[(i * (N + 1) + 0) * 4 + 3] = cur_u[i].vy;
        }

        // Track full 1D vehicle speed sensitivity d(v_j_k)/d(ego_t) for multi-step propagation
        std::vector<double> d_veh_spd(static_cast<size_t>(N + 1) * V * (N + 1) * 4, 0.0);

        for (int k = 0; k < N; ++k) {
            double ex = x_e[k * 8 + 0], ey = x_e[k * 8 + 1];
            double epsi = x_e[k * 8 + 2], evx = x_e[k * 8 + 4], evy = x_e[k * 8 + 5];
            double c1 = std::cos(epsi), s1 = std::sin(epsi);
            double ev_wx = evx * c1 - evy * s1;
            double ev_wy = evx * s1 + evy * c1;

            // 1. Road vehicles
            std::vector<RoadVehicleInputCpp> nxt_v = cur_v;
            for (int j = 0; j < V; ++j) {
                double a_j = 0.0;
                if (cfg.interaction_mode == 1) {
                    a_j = eval_vehicle_accel_cpp(j, cur_v, ex, ey, ev_wx, ev_wy, ego_len_tot);
                }
                double v_n = std::max(0.0, cur_v[j].speed + a_j * dt);
                double ds = 0.5 * (cur_v[j].speed + v_n) * dt;
                double hx = std::cos(cur_v[j].yaw), hy = std::sin(cur_v[j].yaw);
                nxt_v[j].x = cur_v[j].x + ds * hx;
                nxt_v[j].y = cur_v[j].y + ds * hy;
                nxt_v[j].speed = v_n;
                v_trajs[(j * (N + 1) + (k + 1)) * 4 + 0] = nxt_v[j].x;
                v_trajs[(j * (N + 1) + (k + 1)) * 4 + 1] = nxt_v[j].y;
                v_trajs[(j * (N + 1) + (k + 1)) * 4 + 2] = nxt_v[j].yaw;
                v_trajs[(j * (N + 1) + (k + 1)) * 4 + 3] = nxt_v[j].speed;

                if (compute_sens && cfg.interaction_mode == 1) {
                    // Direct sensitivity da_j / d[ex, ey, epsi, evx]
                    constexpr double eps = 1e-3;
                    double da_de[4];
                    da_de[0] = (eval_vehicle_accel_cpp(j, cur_v, ex + eps, ey, ev_wx, ev_wy, ego_len_tot)
                              - eval_vehicle_accel_cpp(j, cur_v, ex - eps, ey, ev_wx, ev_wy, ego_len_tot)) / (2.0 * eps);
                    da_de[1] = (eval_vehicle_accel_cpp(j, cur_v, ex, ey + eps, ev_wx, ev_wy, ego_len_tot)
                              - eval_vehicle_accel_cpp(j, cur_v, ex, ey - eps, ev_wx, ev_wy, ego_len_tot)) / (2.0 * eps);
                    double cp = std::cos(epsi + eps), sp = std::sin(epsi + eps);
                    double cm = std::cos(epsi - eps), sm = std::sin(epsi - eps);
                    da_de[2] = (eval_vehicle_accel_cpp(j, cur_v, ex, ey, evx * cp - evy * sp, evx * sp + evy * cp, ego_len_tot)
                              - eval_vehicle_accel_cpp(j, cur_v, ex, ey, evx * cm - evy * sm, evx * sm + evy * cm, ego_len_tot)) / (2.0 * eps);
                    da_de[3] = (eval_vehicle_accel_cpp(j, cur_v, ex, ey, (evx + eps) * c1 - evy * s1, (evx + eps) * s1 + evy * c1, ego_len_tot)
                              - eval_vehicle_accel_cpp(j, cur_v, ex, ey, (evx - eps) * c1 - evy * s1, (evx - eps) * s1 + evy * c1, ego_len_tot)) / (2.0 * eps);

                    for (int t = 0; t < k; ++t) {
                        for (int c = 0; c < 4; ++c) {
                            double dv_prev = d_veh_spd[((k * V + j) * (N + 1) + t) * 4 + c];
                            d_veh_spd[(((k + 1) * V + j) * (N + 1) + t) * 4 + c] = dv_prev;
                            double dp_x = d_veh_p[((k * (2 * V) + 2 * j + 0) * (N + 1) + t) * 4 + c] + dt * dv_prev * hx;
                            double dp_y = d_veh_p[((k * (2 * V) + 2 * j + 1) * (N + 1) + t) * 4 + c] + dt * dv_prev * hy;
                            d_veh_p[(((k + 1) * (2 * V) + 2 * j + 0) * (N + 1) + t) * 4 + c] = dp_x;
                            d_veh_p[(((k + 1) * (2 * V) + 2 * j + 1) * (N + 1) + t) * 4 + c] = dp_y;
                        }
                    }
                    for (int c = 0; c < 4; ++c) {
                        double da_c = std::max(-8.0, std::min(8.0, da_de[c]));
                        d_veh_spd[(((k + 1) * V + j) * (N + 1) + k) * 4 + c] = dt * da_c;
                        d_veh_p[(((k + 1) * (2 * V) + 2 * j + 0) * (N + 1) + k) * 4 + c] = 0.5 * dt * dt * da_c * hx;
                        d_veh_p[(((k + 1) * (2 * V) + 2 * j + 1) * (N + 1) + k) * 4 + c] = 0.5 * dt * dt * da_c * hy;
                    }
                }
            }
            cur_v = std::move(nxt_v);

            // 2. VRUs via C++17 ORCA + KKT implicit differentiation
            std::vector<AgentInput> nxt_u = cur_u;
            for (int i = 0; i < U; ++i) {
                if (cfg.interaction_mode == 1) {
                    LowerSolveResultCpp r_i = solve_agent_orca_and_sensitivity(
                        i, cur_u, ex, ey, ev_wx, ev_wy, 2.2, boundaries,
                        orca_cfg, pcos, psin, pscale, compute_sens
                    );
                    nxt_u[i].x = cur_u[i].x + dt * r_i.vx;
                    nxt_u[i].y = cur_u[i].y + dt * r_i.vy;
                    nxt_u[i].vx = r_i.vx;
                    nxt_u[i].vy = r_i.vy;
                    if (compute_sens) {
                        // J_ego_cart w.r.t. [x1, y1, psi1, vx]
                        double J4[16] = {
                            1.0, 0.0, 0.0, 0.0,
                            0.0, 1.0, 0.0, 0.0,
                            0.0, 0.0, -evx * s1 - evy * c1, c1,
                            0.0, 0.0,  evx * c1 - evy * s1, s1
                        };
                        for (int t = 0; t < k; ++t) {
                            for (int c = 0; c < 4; ++c) {
                                d_vru_p[(((k + 1) * (2 * U) + 2 * i + 0) * (N + 1) + t) * 4 + c] =
                                    d_vru_p[((k * (2 * U) + 2 * i + 0) * (N + 1) + t) * 4 + c];
                                d_vru_p[(((k + 1) * (2 * U) + 2 * i + 1) * (N + 1) + t) * 4 + c] =
                                    d_vru_p[((k * (2 * U) + 2 * i + 1) * (N + 1) + t) * 4 + c];
                            }
                        }
                        for (int rv = 0; rv < 2; ++rv) {
                            for (int c = 0; c < 4; ++c) {
                                double s_v = 0.0;
                                for (int q = 0; q < 4; ++q) s_v += r_i.dv_dego[rv * 4 + q] * J4[q * 4 + c];
                                s_v = std::max(-8.0, std::min(8.0, s_v));
                                d_vru_p[(((k + 1) * (2 * U) + 2 * i + rv) * (N + 1) + k) * 4 + c] = dt * s_v;
                            }
                        }
                    }
                } else {
                    nxt_u[i].x = cur_u[i].x + dt * cur_u[i].vx;
                    nxt_u[i].y = cur_u[i].y + dt * cur_u[i].vy;
                }
                u_trajs[(i * (N + 1) + (k + 1)) * 4 + 0] = nxt_u[i].x;
                u_trajs[(i * (N + 1) + (k + 1)) * 4 + 1] = nxt_u[i].y;
                u_trajs[(i * (N + 1) + (k + 1)) * 4 + 2] = nxt_u[i].vx;
                u_trajs[(i * (N + 1) + (k + 1)) * 4 + 3] = nxt_u[i].vy;
            }
            cur_u = std::move(nxt_u);
        }
    };

    // Helper: evaluate exact L1 merit function (tracking + comfort + multi-body constraint violation)
    auto eval_merit = [&](
        const std::vector<double>& x_e,
        const std::vector<double>& u_c,
        const std::vector<double>& v_t,
        const std::vector<double>& u_t
    ) -> double {
        double cost = 0.0;
        double viol = 0.0;
        for (int k = 1; k <= N; ++k) {
            const double* xk = &x_e[k * 8];
            const double* xkm1 = &x_e[(k - 1) * 8];
            PolyProj pr = project_polyline_cpp(xk[0], xk[1], ref_path_xy, n_path_pts);
            double yaw_ref = std::atan2(pr.ty, pr.tx);
            double eyaw = wrap_angle(xk[2] - yaw_ref);
            double phi = wrap_angle(xk[2] - xk[3]);
            double v_cap = target_speed;
            if (std::abs(xk[7]) > 0.07) {
                v_cap = std::min(v_cap, std::sqrt(0.75 * p.max_lat_accel * p.tractor_wheelbase / std::max(std::abs(std::tan(xk[7])), 1e-3)));
            }
            double w_mult = (k == N) ? cfg.term_scale : 1.0;
            cost += 0.5 * w_mult * (
                cfg.w_lat * pr.lat_err * pr.lat_err
                + cfg.w_yaw * eyaw * eyaw
                + cfg.w_speed * (xk[4] - v_cap) * (xk[4] - v_cap)
                + cfg.w_hitch * phi * phi
            );
            double ax = u_c[(k - 1) * 2 + 0], dd = u_c[(k - 1) * 2 + 1];
            cost += 0.5 * (cfg.w_ax * ax * ax + cfg.w_ddelta * dd * dd);
            if (k >= 2) {
                double dax = ax - u_c[(k - 2) * 2 + 0];
                double ddd = dd - u_c[(k - 2) * 2 + 1];
                cost += 0.5 * (cfg.w_dax * dax * dax + cfg.w_dddelta * ddd * ddd);
            }

            // Stability & multi-body swept violations
            if (std::abs(phi) > p.max_hitch_angle) viol += (std::abs(phi) - p.max_hitch_angle) * 5.0;
            double ay = std::abs(truck_lat_accel(xk, p));
            if (ay > p.max_lat_accel) viol += (ay - p.max_lat_accel) * 2.0;

            double c0[16], c1[16];
            TruckBodyGeometry::body_centers(xkm1, p, c0);
            TruckBodyGeometry::body_centers(xk, p, c1);
            for (int b = 0; b < 8; ++b) {
                for (int s = 0; s < B; ++s) {
                    double qx, qy;
                    double d = point_to_segment_dist(c1[2 * b], c1[2 * b + 1], boundaries[s], qx, qy);
                    double req = hw_truck + cfg.bnd_buffer;
                    if (d < req) viol += (req - d);
                }
            }
            for (int j = 0; j < V; ++j) {
                double vx0 = v_t[(j * (N + 1) + (k - 1)) * 4 + 0], vy0 = v_t[(j * (N + 1) + (k - 1)) * 4 + 1];
                double vx1 = v_t[(j * (N + 1) + k) * 4 + 0], vy1 = v_t[(j * (N + 1) + k) * 4 + 1];
                double v_rad = 0.5 * std::hypot(vehs_init[j].length * 0.6, vehs_init[j].width);
                for (int b = 0; b < 8; ++b) {
                    double d = swept_pair_dist_cpp(c0[2 * b], c0[2 * b + 1], c1[2 * b], c1[2 * b + 1], vx0, vy0, vx1, vy1);
                    double req = body_rad[b] + v_rad + cfg.veh_buffer;
                    if (d < req) viol += (req - d);
                }
            }
            for (int i = 0; i < U; ++i) {
                double ux0 = u_t[(i * (N + 1) + (k - 1)) * 4 + 0], uy0 = u_t[(i * (N + 1) + (k - 1)) * 4 + 1];
                double ux1 = u_t[(i * (N + 1) + k) * 4 + 0], uy1 = u_t[(i * (N + 1) + k) * 4 + 1];
                for (int b = 0; b < 8; ++b) {
                    double d = swept_pair_dist_cpp(c0[2 * b], c0[2 * b + 1], c1[2 * b], c1[2 * b + 1], ux0, uy0, ux1, uy1);
                    double req = body_rad[b] + vrus_init[i].radius + cfg.vru_buffer;
                    if (d < req) viol += (req - d);
                }
            }
        }
        return cost + cfg.merit_w * viol;
    };

    // Condensed SQP QP solver over du (size 2N)
    auto solve_condensed_truck_qp = [&](
        const std::vector<double>& x_e,
        const std::vector<double>& u_c,
        const std::vector<double>& v_t,
        const std::vector<double>& u_t,
        const std::vector<double>& d_veh_p,
        const std::vector<double>& d_vru_p,
        double reg_val,
        std::vector<double>& du_out,
        double& slack_max_out,
        QPStatus& qp_st_out
    ) {
        // 1. Condense 8D dynamics: S[k] (8 x 2N)
        std::vector<double> S_mat(static_cast<size_t>(N + 1) * 8 * nu_tot, 0.0);
        for (int k = 0; k < N; ++k) {
            double Fx[64], Fu[16];
            truck_linearize(&x_e[k * 8], &u_c[k * 2], dt, p, Fx, Fu);
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < nu_tot; ++c) {
                    double sum = 0.0;
                    for (int q = 0; q < 8; ++q) {
                        double fv = Fx[r * 8 + q];
                        if (fv != 0.0) sum += fv * S_mat[(k * 8 + q) * nu_tot + c];
                    }
                    S_mat[((k + 1) * 8 + r) * nu_tot + c] = sum;
                }
                S_mat[((k + 1) * 8 + r) * nu_tot + (2 * k + 0)] += Fu[r * 2 + 0];
                S_mat[((k + 1) * 8 + r) * nu_tot + (2 * k + 1)] += Fu[r * 2 + 1];
            }
        }

        // 2. Assemble condensed Hessian H_u (2N x 2N) and gradient g_u (2N)
        std::vector<double> H_u(static_cast<size_t>(nu_tot) * nu_tot, 0.0);
        std::vector<double> g_u(nu_tot, 0.0);
        auto add_quad = [&](const double* row, double w, double res) {
            for (int i = 0; i < nu_tot; ++i) {
                double ri = row[i];
                if (ri == 0.0) continue;
                g_u[i] += w * ri * res;
                for (int j = i; j < nu_tot; ++j) {
                    double rj = row[j];
                    if (rj != 0.0) H_u[i * nu_tot + j] += w * ri * rj;
                }
            }
        };

        std::vector<double> row_tmp(nu_tot, 0.0);
        for (int k = 1; k <= N; ++k) {
            const double* xk = &x_e[k * 8];
            PolyProj pr = project_polyline_cpp(xk[0], xk[1], ref_path_xy, n_path_pts);
            double yaw_ref = std::atan2(pr.ty, pr.tx);
            double eyaw = wrap_angle(xk[2] - yaw_ref);
            double phi = wrap_angle(xk[2] - xk[3]);
            double v_cap = target_speed;
            if (std::abs(xk[7]) > 0.07) {
                v_cap = std::min(v_cap, std::sqrt(0.75 * p.max_lat_accel * p.tractor_wheelbase / std::max(std::abs(std::tan(xk[7])), 1e-3)));
            }
            double wm = (k == N) ? cfg.term_scale : 1.0;

            // Lateral error: (-ty) * dx + tx * dy
            for (int c = 0; c < nu_tot; ++c) {
                row_tmp[c] = (-pr.ty) * S_mat[(k * 8 + 0) * nu_tot + c] + pr.tx * S_mat[(k * 8 + 1) * nu_tot + c];
            }
            add_quad(row_tmp.data(), wm * cfg.w_lat, pr.lat_err);
            // Yaw error
            add_quad(&S_mat[(k * 8 + 2) * nu_tot], wm * cfg.w_yaw, eyaw);
            // Speed tracking
            add_quad(&S_mat[(k * 8 + 4) * nu_tot], wm * cfg.w_speed, xk[4] - v_cap);
            // Hitch alignment
            for (int c = 0; c < nu_tot; ++c) {
                row_tmp[c] = S_mat[(k * 8 + 2) * nu_tot + c] - S_mat[(k * 8 + 3) * nu_tot + c];
            }
            add_quad(row_tmp.data(), wm * cfg.w_hitch, phi);

            // Control cost & smoothness
            int ku = k - 1;
            H_u[(2 * ku + 0) * nu_tot + (2 * ku + 0)] += cfg.w_ax + reg_val;
            g_u[2 * ku + 0] += cfg.w_ax * u_c[2 * ku + 0];
            H_u[(2 * ku + 1) * nu_tot + (2 * ku + 1)] += cfg.w_ddelta + reg_val;
            g_u[2 * ku + 1] += cfg.w_ddelta * u_c[2 * ku + 1];

            if (ku > 0) {
                std::fill(row_tmp.begin(), row_tmp.end(), 0.0);
                row_tmp[2 * ku] = 1.0; row_tmp[2 * (ku - 1)] = -1.0;
                add_quad(row_tmp.data(), cfg.w_dax, u_c[2 * ku] - u_c[2 * (ku - 1)]);
                std::fill(row_tmp.begin(), row_tmp.end(), 0.0);
                row_tmp[2 * ku + 1] = 1.0; row_tmp[2 * (ku - 1) + 1] = -1.0;
                add_quad(row_tmp.data(), cfg.w_dddelta, u_c[2 * ku + 1] - u_c[2 * (ku - 1) + 1]);
            }
        }
        for (int i = 0; i < nu_tot; ++i) {
            for (int j = 0; j < i; ++j) H_u[i * nu_tot + j] = H_u[j * nu_tot + i];
        }

        // 3. Build hard actuator/state inequalities + slacked safety/stability inequalities
        std::vector<double> G_hard, h_hard, G_soft, h_soft;
        auto push_r = [&](std::vector<double>& Gv, std::vector<double>& hv, const std::vector<double>& r, double rhs) {
            Gv.insert(Gv.end(), r.begin(), r.end());
            hv.push_back(rhs);
        };

        for (int k = 0; k < N; ++k) {
            double axk = u_c[2 * k], ddk = u_c[2 * k + 1];
            double dax_lo = std::max(p.max_dcc - axk, -cfg.trust_ax);
            double dax_hi = std::min(p.max_acc - axk, cfg.trust_ax);
            double ddd_lo = std::max(-p.max_steer_rate - ddk, -cfg.trust_ddelta);
            double ddd_hi = std::min(p.max_steer_rate - ddk, cfg.trust_ddelta);

            std::fill(row_tmp.begin(), row_tmp.end(), 0.0); row_tmp[2 * k] = 1.0;
            push_r(G_hard, h_hard, row_tmp, dax_hi);
            row_tmp[2 * k] = -1.0;
            push_r(G_hard, h_hard, row_tmp, -dax_lo);
            std::fill(row_tmp.begin(), row_tmp.end(), 0.0); row_tmp[2 * k + 1] = 1.0;
            push_r(G_hard, h_hard, row_tmp, ddd_hi);
            row_tmp[2 * k + 1] = -1.0;
            push_r(G_hard, h_hard, row_tmp, -ddd_lo);
        }

        // State & multi-body collision constraints at k = 1..N
        for (int k = 1; k <= N; ++k) {
            const double* xk = &x_e[k * 8];
            // Speed bounds: 0 <= vx <= v_max
            for (int c = 0; c < nu_tot; ++c) row_tmp[c] = -S_mat[(k * 8 + 4) * nu_tot + c];
            push_r(G_soft, h_soft, row_tmp, xk[4] - p.v_min);
            for (int c = 0; c < nu_tot; ++c) row_tmp[c] = S_mat[(k * 8 + 4) * nu_tot + c];
            push_r(G_soft, h_soft, row_tmp, p.v_max - xk[4]);

            // Steering bounds: |delta| <= max_steer
            for (int c = 0; c < nu_tot; ++c) row_tmp[c] = S_mat[(k * 8 + 7) * nu_tot + c];
            push_r(G_soft, h_soft, row_tmp, p.max_steer - xk[7]);
            for (int c = 0; c < nu_tot; ++c) row_tmp[c] = -S_mat[(k * 8 + 7) * nu_tot + c];
            push_r(G_soft, h_soft, row_tmp, p.max_steer + xk[7]);

            // Hitch jackknife guard: |psi1 - psi2| <= max_hitch_angle
            double phi = wrap_angle(xk[2] - xk[3]);
            for (int c = 0; c < nu_tot; ++c) row_tmp[c] = S_mat[(k * 8 + 2) * nu_tot + c] - S_mat[(k * 8 + 3) * nu_tot + c];
            push_r(G_soft, h_soft, row_tmp, p.max_hitch_angle - phi);
            for (int c = 0; c < nu_tot; ++c) row_tmp[c] = -row_tmp[c];
            push_r(G_soft, h_soft, row_tmp, p.max_hitch_angle + phi);

            // Multi-body 8-circle positions
            double c_xy[16];
            TruckBodyGeometry::body_centers(xk, p, c_xy);

            // Road boundaries: enforce closest tractor circle & closest trailer circle per boundary within 6m
            for (int s = 0; s < B; ++s) {
                for (int part = 0; part < 2; ++part) {
                    int b_start = (part == 0) ? 0 : 3;
                    int b_end = (part == 0) ? 3 : 8;
                    int best_b = b_start;
                    double best_d = std::numeric_limits<double>::infinity();
                    double best_qx = 0.0, best_qy = 0.0;
                    for (int b = b_start; b < b_end; ++b) {
                        double qx, qy;
                        double d = point_to_segment_dist(c_xy[2 * b], c_xy[2 * b + 1], boundaries[s], qx, qy);
                        if (d < best_d) { best_d = d; best_b = b; best_qx = qx; best_qy = qy; }
                    }
                    if (best_d > hw_truck + cfg.bnd_buffer + 4.5) continue;
                    double nx, ny;
                    if (best_d > 1e-6) {
                        nx = (c_xy[2 * best_b] - best_qx) / best_d;
                        ny = (c_xy[2 * best_b + 1] - best_qy) / best_d;
                    } else {
                        double sx = boundaries[s].p2x - boundaries[s].p1x;
                        double sy = boundaries[s].p2y - boundaries[s].p1y;
                        double sl = std::max(std::hypot(sx, sy), 1e-6);
                        nx = -sy / sl; ny = sx / sl;
                    }
                    double J4[8];
                    TruckBodyGeometry::circle_jacobian_4(best_b, xk, p, J4);
                    // -n^T (dc_b/dx * S_k) * du <= best_d - (hw_truck + bnd_buffer)
                    for (int c = 0; c < nu_tot; ++c) {
                        double dcx = J4[0] * S_mat[(k * 8 + 0) * nu_tot + c] + J4[1] * S_mat[(k * 8 + 1) * nu_tot + c]
                                   + J4[2] * S_mat[(k * 8 + 2) * nu_tot + c] + J4[3] * S_mat[(k * 8 + 3) * nu_tot + c];
                        double dcy = J4[4] * S_mat[(k * 8 + 0) * nu_tot + c] + J4[5] * S_mat[(k * 8 + 1) * nu_tot + c]
                                   + J4[6] * S_mat[(k * 8 + 2) * nu_tot + c] + J4[7] * S_mat[(k * 8 + 3) * nu_tot + c];
                        row_tmp[c] = -(nx * dcx + ny * dcy);
                    }
                    push_r(G_soft, h_soft, row_tmp, best_d - (hw_truck + cfg.bnd_buffer));
                }
            }

            // Surrounding vehicles with bilevel sensitivity (closest tractor + closest trailer circle)
            constexpr int EGO_S_IDX[4] = {0, 1, 2, 4}; // [x1, y1, psi1, vx]
            for (int j = 0; j < V; ++j) {
                double vpx = v_t[(j * (N + 1) + k) * 4 + 0];
                double vpy = v_t[(j * (N + 1) + k) * 4 + 1];
                double v_rad = 0.5 * std::hypot(vehs_init[j].length * 0.6, vehs_init[j].width);
                for (int part = 0; part < 2; ++part) {
                    int b_start = (part == 0) ? 0 : 3;
                    int b_end = (part == 0) ? 3 : 8;
                    int best_b = b_start;
                    double best_d = std::numeric_limits<double>::infinity();
                    for (int b = b_start; b < b_end; ++b) {
                        double d = std::hypot(c_xy[2 * b] - vpx, c_xy[2 * b + 1] - vpy);
                        if (d < best_d) { best_d = d; best_b = b; }
                    }
                    double req = body_rad[best_b] + v_rad + cfg.veh_buffer;
                    if (best_d > req + 10.0) continue;
                    double nx = (best_d > 1e-6) ? ((c_xy[2 * best_b] - vpx) / best_d) : 1.0;
                    double ny = (best_d > 1e-6) ? ((c_xy[2 * best_b + 1] - vpy) / best_d) : 0.0;
                    double J4[8];
                    TruckBodyGeometry::circle_jacobian_4(best_b, xk, p, J4);
                    for (int c = 0; c < nu_tot; ++c) {
                        double dcx = J4[0] * S_mat[(k * 8 + 0) * nu_tot + c] + J4[1] * S_mat[(k * 8 + 1) * nu_tot + c]
                                   + J4[2] * S_mat[(k * 8 + 2) * nu_tot + c] + J4[3] * S_mat[(k * 8 + 3) * nu_tot + c];
                        double dcy = J4[4] * S_mat[(k * 8 + 0) * nu_tot + c] + J4[5] * S_mat[(k * 8 + 1) * nu_tot + c]
                                   + J4[6] * S_mat[(k * 8 + 2) * nu_tot + c] + J4[7] * S_mat[(k * 8 + 3) * nu_tot + c];
                        double val = -(nx * dcx + ny * dcy);
                        if (cfg.interaction_mode == 1 && !d_veh_p.empty()) {
                            for (int t = 0; t < k; ++t) {
                                for (int ce = 0; ce < 4; ++ce) {
                                    double dpx = d_veh_p[((k * (2 * V) + 2 * j + 0) * (N + 1) + t) * 4 + ce];
                                    double dpy = d_veh_p[((k * (2 * V) + 2 * j + 1) * (N + 1) + t) * 4 + ce];
                                    val += (nx * dpx + ny * dpy) * S_mat[(t * 8 + EGO_S_IDX[ce]) * nu_tot + c];
                                }
                            }
                        }
                        row_tmp[c] = val;
                    }
                    push_r(G_soft, h_soft, row_tmp, best_d - req);
                }
            }

            // VRUs with bilevel KKT ORCA sensitivity (closest tractor + closest trailer circle)
            for (int i = 0; i < U; ++i) {
                double upx = u_t[(i * (N + 1) + k) * 4 + 0];
                double upy = u_t[(i * (N + 1) + k) * 4 + 1];
                for (int part = 0; part < 2; ++part) {
                    int b_start = (part == 0) ? 0 : 3;
                    int b_end = (part == 0) ? 3 : 8;
                    int best_b = b_start;
                    double best_d = std::numeric_limits<double>::infinity();
                    for (int b = b_start; b < b_end; ++b) {
                        double d = std::hypot(c_xy[2 * b] - upx, c_xy[2 * b + 1] - upy);
                        if (d < best_d) { best_d = d; best_b = b; }
                    }
                    double req = body_rad[best_b] + vrus_init[i].radius + cfg.vru_buffer;
                    if (best_d > req + 8.0) continue;
                    double nx = (best_d > 1e-6) ? ((c_xy[2 * best_b] - upx) / best_d) : 1.0;
                    double ny = (best_d > 1e-6) ? ((c_xy[2 * best_b + 1] - upy) / best_d) : 0.0;
                    double J4[8];
                    TruckBodyGeometry::circle_jacobian_4(best_b, xk, p, J4);
                    for (int c = 0; c < nu_tot; ++c) {
                        double dcx = J4[0] * S_mat[(k * 8 + 0) * nu_tot + c] + J4[1] * S_mat[(k * 8 + 1) * nu_tot + c]
                                   + J4[2] * S_mat[(k * 8 + 2) * nu_tot + c] + J4[3] * S_mat[(k * 8 + 3) * nu_tot + c];
                        double dcy = J4[4] * S_mat[(k * 8 + 0) * nu_tot + c] + J4[5] * S_mat[(k * 8 + 1) * nu_tot + c]
                                   + J4[6] * S_mat[(k * 8 + 2) * nu_tot + c] + J4[7] * S_mat[(k * 8 + 3) * nu_tot + c];
                        double val = -(nx * dcx + ny * dcy);
                        if (cfg.interaction_mode == 1 && !d_vru_p.empty()) {
                            for (int t = 0; t < k; ++t) {
                                for (int ce = 0; ce < 4; ++ce) {
                                    double dpx = d_vru_p[((k * (2 * U) + 2 * i + 0) * (N + 1) + t) * 4 + ce];
                                    double dpy = d_vru_p[((k * (2 * U) + 2 * i + 1) * (N + 1) + t) * 4 + ce];
                                    val += (nx * dpx + ny * dpy) * S_mat[(t * 8 + EGO_S_IDX[ce]) * nu_tot + c];
                                }
                            }
                        }
                        row_tmp[c] = val;
                    }
                    push_r(G_soft, h_soft, row_tmp, best_d - req);
                }
            }
        }

        // Fast path: hard 2N-variable condensed QP (zero slacks!)
        auto t_qp0 = Clock::now();
        int m_hard = static_cast<int>(h_hard.size());
        int m_soft = static_cast<int>(h_soft.size());
        std::vector<double> G_all = G_hard;
        G_all.insert(G_all.end(), G_soft.begin(), G_soft.end());
        std::vector<double> h_all = h_hard;
        h_all.insert(h_all.end(), h_soft.begin(), h_soft.end());

        QPSolution qp = solve_dual_active_set_qp(H_u.data(), g_u.data(), G_all.data(), h_all.data(), nu_tot, m_hard + m_soft);
        out.qp_iters_total += qp.iterations;
        if (qp.status == QPStatus::OPTIMAL) {
            out.qp_solve_time_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_qp0).count();
            du_out = qp.z;
            slack_max_out = 0.0;
            qp_st_out = QPStatus::OPTIMAL;
            return;
        }

        // Elastic recovery: single shared slack variable s >= 0 on soft constraints (adds only 1 var -> 2N+1!)
        int n_ext = nu_tot + 1;
        std::vector<double> H_ext(static_cast<size_t>(n_ext) * n_ext, 0.0);
        std::vector<double> g_ext(n_ext, 0.0);
        for (int i = 0; i < nu_tot; ++i) {
            g_ext[i] = g_u[i];
            for (int j = 0; j < nu_tot; ++j) H_ext[i * n_ext + j] = H_u[i * nu_tot + j];
        }
        H_ext[nu_tot * n_ext + nu_tot] = cfg.slack_l2;
        g_ext[nu_tot] = cfg.slack_l1;

        int m_ext = m_hard + m_soft + 1;
        std::vector<double> G_ext(static_cast<size_t>(m_ext) * n_ext, 0.0);
        std::vector<double> h_ext(m_ext, 0.0);
        int rc = 0;
        for (int i = 0; i < m_hard; ++i) {
            for (int j = 0; j < nu_tot; ++j) G_ext[rc * n_ext + j] = G_hard[i * nu_tot + j];
            h_ext[rc++] = h_hard[i];
        }
        for (int i = 0; i < m_soft; ++i) {
            for (int j = 0; j < nu_tot; ++j) G_ext[rc * n_ext + j] = G_soft[i * nu_tot + j];
            G_ext[rc * n_ext + nu_tot] = -1.0;
            h_ext[rc++] = h_soft[i];
        }
        G_ext[rc * n_ext + nu_tot] = -1.0;
        h_ext[rc++] = 0.0;

        QPSolution qp_e = solve_dual_active_set_qp(H_ext.data(), g_ext.data(), G_ext.data(), h_ext.data(), n_ext, m_ext);
        out.qp_solve_time_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_qp0).count();
        out.qp_iters_total += qp_e.iterations;
        du_out.assign(qp_e.z.begin(), qp_e.z.begin() + nu_tot);
        slack_max_out = std::max(0.0, qp_e.z[nu_tot]);
        qp_st_out = qp_e.status;
    };

    // O(N) stage-local bilevel sensitivity rollout for Sparse Riccati-IPM backend
    // (avoids O(N^2) cross-stage tensor allocation on long horizons N = 25..40+)
    auto rollout_agents_sparse = [&](
        const std::vector<double>& x_e,
        bool compute_sens,
        std::vector<double>& v_trajs,
        std::vector<double>& u_trajs,
        std::vector<double>& d_veh_loc, // (N+1) * (2*V) * 4
        std::vector<double>& d_vru_loc  // (N+1) * (2*U) * 4
    ) {
        v_trajs.assign(static_cast<size_t>(V) * (N + 1) * 4, 0.0);
        u_trajs.assign(static_cast<size_t>(U) * (N + 1) * 4, 0.0);
        if (compute_sens) {
            d_veh_loc.assign(static_cast<size_t>(N + 1) * (2 * V) * 4, 0.0);
            d_vru_loc.assign(static_cast<size_t>(N + 1) * (2 * U) * 4, 0.0);
        }
        std::vector<RoadVehicleInputCpp> cur_v = vehs_init;
        std::vector<AgentInput> cur_u = vrus_init;
        for (int j = 0; j < V; ++j) {
            v_trajs[(j * (N + 1) + 0) * 4 + 0] = cur_v[j].x;
            v_trajs[(j * (N + 1) + 0) * 4 + 1] = cur_v[j].y;
            v_trajs[(j * (N + 1) + 0) * 4 + 2] = cur_v[j].yaw;
            v_trajs[(j * (N + 1) + 0) * 4 + 3] = cur_v[j].speed;
        }
        for (int i = 0; i < U; ++i) {
            u_trajs[(i * (N + 1) + 0) * 4 + 0] = cur_u[i].x;
            u_trajs[(i * (N + 1) + 0) * 4 + 1] = cur_u[i].y;
            u_trajs[(i * (N + 1) + 0) * 4 + 2] = cur_u[i].vx;
            u_trajs[(i * (N + 1) + 0) * 4 + 3] = cur_u[i].vy;
        }

        std::vector<double> run_v_spd(static_cast<size_t>(V) * 4, 0.0);
        std::vector<double> run_v_pos(static_cast<size_t>(2 * V) * 4, 0.0);
        std::vector<double> run_u_pos(static_cast<size_t>(2 * U) * 4, 0.0);
        constexpr double sens_decay = 0.85;

        for (int k = 0; k < N; ++k) {
            double ex = x_e[k * 8 + 0], ey = x_e[k * 8 + 1];
            double epsi = x_e[k * 8 + 2], evx = x_e[k * 8 + 4], evy = x_e[k * 8 + 5];
            double c1 = std::cos(epsi), s1 = std::sin(epsi);
            double ev_wx = evx * c1 - evy * s1;
            double ev_wy = evx * s1 + evy * c1;

            std::vector<RoadVehicleInputCpp> nxt_v = cur_v;
            for (int j = 0; j < V; ++j) {
                double a_j = (cfg.interaction_mode == 1)
                    ? eval_vehicle_accel_cpp(j, cur_v, ex, ey, ev_wx, ev_wy, ego_len_tot)
                    : 0.0;
                double v_n = std::max(0.0, cur_v[j].speed + a_j * dt);
                double ds = 0.5 * (cur_v[j].speed + v_n) * dt;
                double hx = std::cos(cur_v[j].yaw), hy = std::sin(cur_v[j].yaw);
                nxt_v[j].x = cur_v[j].x + ds * hx;
                nxt_v[j].y = cur_v[j].y + ds * hy;
                nxt_v[j].speed = v_n;
                v_trajs[(j * (N + 1) + (k + 1)) * 4 + 0] = nxt_v[j].x;
                v_trajs[(j * (N + 1) + (k + 1)) * 4 + 1] = nxt_v[j].y;
                v_trajs[(j * (N + 1) + (k + 1)) * 4 + 2] = nxt_v[j].yaw;
                v_trajs[(j * (N + 1) + (k + 1)) * 4 + 3] = nxt_v[j].speed;

                if (compute_sens && cfg.interaction_mode == 1) {
                    constexpr double eps = 1e-3;
                    double da_de[4];
                    da_de[0] = (eval_vehicle_accel_cpp(j, cur_v, ex + eps, ey, ev_wx, ev_wy, ego_len_tot)
                              - eval_vehicle_accel_cpp(j, cur_v, ex - eps, ey, ev_wx, ev_wy, ego_len_tot)) / (2.0 * eps);
                    da_de[1] = (eval_vehicle_accel_cpp(j, cur_v, ex, ey + eps, ev_wx, ev_wy, ego_len_tot)
                              - eval_vehicle_accel_cpp(j, cur_v, ex, ey - eps, ev_wx, ev_wy, ego_len_tot)) / (2.0 * eps);
                    double cp = std::cos(epsi + eps), sp = std::sin(epsi + eps);
                    double cm = std::cos(epsi - eps), sm = std::sin(epsi - eps);
                    da_de[2] = (eval_vehicle_accel_cpp(j, cur_v, ex, ey, evx * cp - evy * sp, evx * sp + evy * cp, ego_len_tot)
                              - eval_vehicle_accel_cpp(j, cur_v, ex, ey, evx * cm - evy * sm, evx * sm + evy * cm, ego_len_tot)) / (2.0 * eps);
                    da_de[3] = (eval_vehicle_accel_cpp(j, cur_v, ex, ey, (evx + eps) * c1 - evy * s1, (evx + eps) * s1 + evy * c1, ego_len_tot)
                              - eval_vehicle_accel_cpp(j, cur_v, ex, ey, (evx - eps) * c1 - evy * s1, (evx - eps) * s1 + evy * c1, ego_len_tot)) / (2.0 * eps);

                    for (int c = 0; c < 4; ++c) {
                        double da_c = std::max(-8.0, std::min(8.0, da_de[c]));
                        double sv_prev = run_v_spd[j * 4 + c];
                        double sv_new = sens_decay * sv_prev + dt * da_c;
                        double spx = sens_decay * run_v_pos[(2 * j + 0) * 4 + c] + (dt * sv_prev + 0.5 * dt * dt * da_c) * hx;
                        double spy = sens_decay * run_v_pos[(2 * j + 1) * 4 + c] + (dt * sv_prev + 0.5 * dt * dt * da_c) * hy;
                        run_v_spd[j * 4 + c] = sv_new;
                        run_v_pos[(2 * j + 0) * 4 + c] = spx;
                        run_v_pos[(2 * j + 1) * 4 + c] = spy;
                        d_veh_loc[((k + 1) * (2 * V) + 2 * j + 0) * 4 + c] = spx;
                        d_veh_loc[((k + 1) * (2 * V) + 2 * j + 1) * 4 + c] = spy;
                    }
                }
            }
            cur_v = std::move(nxt_v);

            std::vector<AgentInput> nxt_u = cur_u;
            for (int i = 0; i < U; ++i) {
                if (cfg.interaction_mode == 1) {
                    LowerSolveResultCpp r_i = solve_agent_orca_and_sensitivity(
                        i, cur_u, ex, ey, ev_wx, ev_wy, 2.2, boundaries,
                        orca_cfg, pcos, psin, pscale, compute_sens
                    );
                    nxt_u[i].x = cur_u[i].x + dt * r_i.vx;
                    nxt_u[i].y = cur_u[i].y + dt * r_i.vy;
                    nxt_u[i].vx = r_i.vx;
                    nxt_u[i].vy = r_i.vy;
                    if (compute_sens) {
                        double J4[16] = {
                            1.0, 0.0, 0.0, 0.0,
                            0.0, 1.0, 0.0, 0.0,
                            0.0, 0.0, -evx * s1 - evy * c1, c1,
                            0.0, 0.0,  evx * c1 - evy * s1, s1
                        };
                        for (int rv = 0; rv < 2; ++rv) {
                            for (int c = 0; c < 4; ++c) {
                                double s_v = 0.0;
                                for (int q = 0; q < 4; ++q) s_v += r_i.dv_dego[rv * 4 + q] * J4[q * 4 + c];
                                s_v = std::max(-8.0, std::min(8.0, s_v));
                                double sp_new = sens_decay * run_u_pos[(2 * i + rv) * 4 + c] + dt * s_v;
                                run_u_pos[(2 * i + rv) * 4 + c] = sp_new;
                                d_vru_loc[((k + 1) * (2 * U) + 2 * i + rv) * 4 + c] = sp_new;
                            }
                        }
                    }
                } else {
                    nxt_u[i].x = cur_u[i].x + dt * cur_u[i].vx;
                    nxt_u[i].y = cur_u[i].y + dt * cur_u[i].vy;
                }
                u_trajs[(i * (N + 1) + (k + 1)) * 4 + 0] = nxt_u[i].x;
                u_trajs[(i * (N + 1) + (k + 1)) * 4 + 1] = nxt_u[i].y;
                u_trajs[(i * (N + 1) + (k + 1)) * 4 + 2] = nxt_u[i].vx;
                u_trajs[(i * (N + 1) + (k + 1)) * 4 + 3] = nxt_u[i].vy;
            }
            cur_u = std::move(nxt_u);
        }
    };

    // O(N) Sparse Stage-Wise Riccati Mehrotra-IPM Truck SQP Subproblem Solver.
    // Exact 10D augmented state [dx(0..7), du_prev(8..9)] preserves exact control-rate smoothness
    // with ZERO O(N^3) condensing; strict O(N) 11D elastic recovery guarantees feasibility.
    auto solve_sparse_truck_qp = [&](
        const std::vector<double>& x_e,
        const std::vector<double>& u_c,
        const std::vector<double>& v_t,
        const std::vector<double>& u_t,
        const std::vector<double>& d_veh_loc,
        const std::vector<double>& d_vru_loc,
        double reg_val,
        std::vector<double>& du_out,
        double& slack_max_out,
        QPStatus& qp_st_out
    ) {
        auto t_qp0 = Clock::now();
        constexpr double INF_B = 1e20;
        constexpr int EGO_S_IDX[4] = {0, 1, 2, 4};

        // Pre-linearize 8D dynamics once (reused if elastic fallback is needed)
        std::vector<std::array<double, 64>> Fx_all(N);
        std::vector<std::array<double, 16>> Fu_all(N);
        for (int k = 0; k < N; ++k) {
            truck_linearize(&x_e[k * 8], &u_c[k * 2], dt, p, Fx_all[k].data(), Fu_all[k].data());
        }

        // Pre-collect stage soft linear inequalities (each row is 8 coeffs on dx_k + rhs)
        struct SoftRow8 {
            double c[8];
            double rhs;
        };
        std::vector<std::vector<SoftRow8>> soft_rows(N + 1);
        for (int k = 1; k <= N; ++k) {
            const double* xk = &x_e[k * 8];
            auto add_s = [&](const double c8[8], double rhs) {
                SoftRow8 sr;
                for (int i = 0; i < 8; ++i) sr.c[i] = c8[i];
                sr.rhs = rhs;
                soft_rows[k].push_back(sr);
            };

            // Hitch jackknife bounds: |psi1 - psi2| <= max_hitch_angle
            double phi = wrap_angle(xk[2] - xk[3]);
            double ch1[8] = {0, 0, 1, -1, 0, 0, 0, 0};
            double ch2[8] = {0, 0, -1, 1, 0, 0, 0, 0};
            add_s(ch1, p.max_hitch_angle - phi);
            add_s(ch2, p.max_hitch_angle + phi);

            double c_xy[16];
            TruckBodyGeometry::body_centers(xk, p, c_xy);

            // Road boundaries (closest tractor + closest trailer circle per boundary within 4.5m)
            for (int s = 0; s < B; ++s) {
                for (int part = 0; part < 2; ++part) {
                    int b_start = (part == 0) ? 0 : 3;
                    int b_end = (part == 0) ? 3 : 8;
                    int best_b = b_start;
                    double best_d = std::numeric_limits<double>::infinity();
                    double best_qx = 0.0, best_qy = 0.0;
                    for (int b = b_start; b < b_end; ++b) {
                        double qx, qy;
                        double d = point_to_segment_dist(c_xy[2 * b], c_xy[2 * b + 1], boundaries[s], qx, qy);
                        if (d < best_d) { best_d = d; best_b = b; best_qx = qx; best_qy = qy; }
                    }
                    if (best_d > hw_truck + cfg.bnd_buffer + 4.5) continue;
                    double nx_b, ny_b;
                    if (best_d > 1e-6) {
                        nx_b = (c_xy[2 * best_b] - best_qx) / best_d;
                        ny_b = (c_xy[2 * best_b + 1] - best_qy) / best_d;
                    } else {
                        double sx = boundaries[s].p2x - boundaries[s].p1x;
                        double sy = boundaries[s].p2y - boundaries[s].p1y;
                        double sl = std::max(std::hypot(sx, sy), 1e-6);
                        nx_b = -sy / sl; ny_b = sx / sl;
                    }
                    double J4[8];
                    TruckBodyGeometry::circle_jacobian_4(best_b, xk, p, J4);
                    double c8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (int q = 0; q < 4; ++q) c8[q] = -(nx_b * J4[q] + ny_b * J4[4 + q]);
                    add_s(c8, best_d - (hw_truck + cfg.bnd_buffer));
                }
            }

            // Surrounding vehicles with stage-local bilevel sensitivity
            for (int j = 0; j < V; ++j) {
                double vpx = v_t[(j * (N + 1) + k) * 4 + 0];
                double vpy = v_t[(j * (N + 1) + k) * 4 + 1];
                double v_rad = 0.5 * std::hypot(vehs_init[j].length * 0.6, vehs_init[j].width);
                for (int part = 0; part < 2; ++part) {
                    int b_start = (part == 0) ? 0 : 3;
                    int b_end = (part == 0) ? 3 : 8;
                    int best_b = b_start;
                    double best_d = std::numeric_limits<double>::infinity();
                    for (int b = b_start; b < b_end; ++b) {
                        double d = std::hypot(c_xy[2 * b] - vpx, c_xy[2 * b + 1] - vpy);
                        if (d < best_d) { best_d = d; best_b = b; }
                    }
                    double req = body_rad[best_b] + v_rad + cfg.veh_buffer;
                    if (best_d > req + 10.0) continue;
                    double nx_v = (best_d > 1e-6) ? ((c_xy[2 * best_b] - vpx) / best_d) : 1.0;
                    double ny_v = (best_d > 1e-6) ? ((c_xy[2 * best_b + 1] - vpy) / best_d) : 0.0;
                    double J4[8];
                    TruckBodyGeometry::circle_jacobian_4(best_b, xk, p, J4);
                    double c8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (int q = 0; q < 4; ++q) c8[q] = -(nx_v * J4[q] + ny_v * J4[4 + q]);
                    if (cfg.interaction_mode == 1 && !d_veh_loc.empty()) {
                        for (int ce = 0; ce < 4; ++ce) {
                            double dpx = d_veh_loc[(k * (2 * V) + 2 * j + 0) * 4 + ce];
                            double dpy = d_veh_loc[(k * (2 * V) + 2 * j + 1) * 4 + ce];
                            c8[EGO_S_IDX[ce]] += (nx_v * dpx + ny_v * dpy);
                        }
                    }
                    add_s(c8, best_d - req);
                }
            }

            // VRUs with stage-local ORCA KKT sensitivity
            for (int i = 0; i < U; ++i) {
                double upx = u_t[(i * (N + 1) + k) * 4 + 0];
                double upy = u_t[(i * (N + 1) + k) * 4 + 1];
                for (int part = 0; part < 2; ++part) {
                    int b_start = (part == 0) ? 0 : 3;
                    int b_end = (part == 0) ? 3 : 8;
                    int best_b = b_start;
                    double best_d = std::numeric_limits<double>::infinity();
                    for (int b = b_start; b < b_end; ++b) {
                        double d = std::hypot(c_xy[2 * b] - upx, c_xy[2 * b + 1] - upy);
                        if (d < best_d) { best_d = d; best_b = b; }
                    }
                    double req = body_rad[best_b] + vrus_init[i].radius + cfg.vru_buffer;
                    if (best_d > req + 8.0) continue;
                    double nx_u = (best_d > 1e-6) ? ((c_xy[2 * best_b] - upx) / best_d) : 1.0;
                    double ny_u = (best_d > 1e-6) ? ((c_xy[2 * best_b + 1] - upy) / best_d) : 0.0;
                    double J4[8];
                    TruckBodyGeometry::circle_jacobian_4(best_b, xk, p, J4);
                    double c8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (int q = 0; q < 4; ++q) c8[q] = -(nx_u * J4[q] + ny_u * J4[4 + q]);
                    if (cfg.interaction_mode == 1 && !d_vru_loc.empty()) {
                        for (int ce = 0; ce < 4; ++ce) {
                            double dpx = d_vru_loc[(k * (2 * U) + 2 * i + 0) * 4 + ce];
                            double dpy = d_vru_loc[(k * (2 * U) + 2 * i + 1) * 4 + ce];
                            c8[EGO_S_IDX[ce]] += (nx_u * dpx + ny_u * dpy);
                        }
                    }
                    add_s(c8, best_d - req);
                }
            }
        }

        // Helper to assemble either hard (elastic=false: nx=10, nu=2) or elastic (elastic=true: nx=11, nu=3) stages
        auto run_riccati_pass = [&](bool elastic) -> SparseOCPSolution {
            const int nx_s = elastic ? 11 : 10;
            const int nu_s = elastic ? 3 : 2;
            std::vector<SparseOCPStage> stages(N + 1);
            std::vector<double> x0_zero(nx_s, 0.0);

            for (int k = 0; k <= N; ++k) {
                auto& st = stages[k];
                st.Q.assign(static_cast<size_t>(nx_s) * nx_s, 0.0);
                st.q.assign(nx_s, 0.0);
                st.x_min.assign(nx_s, -INF_B);
                st.x_max.assign(nx_s, INF_B);

                // Tiny diagonal regularization for strict SPD across all augmented coords
                for (int i = 0; i < nx_s; ++i) st.Q[i * nx_s + i] = 1e-6;

                if (k >= 1) {
                    const double* xk = &x_e[k * 8];
                    PolyProj pr = project_polyline_cpp(xk[0], xk[1], ref_path_xy, n_path_pts);
                    double yaw_ref = std::atan2(pr.ty, pr.tx);
                    double eyaw = wrap_angle(xk[2] - yaw_ref);
                    double phi = wrap_angle(xk[2] - xk[3]);
                    double v_cap = target_speed;
                    if (std::abs(xk[7]) > 0.07) {
                        v_cap = std::min(v_cap, std::sqrt(0.75 * p.max_lat_accel * p.tractor_wheelbase / std::max(std::abs(std::tan(xk[7])), 1e-3)));
                    }
                    double wm = (k == N) ? cfg.term_scale : 1.0;

                    // Lateral tracking: (-ty * dx + tx * dy + lat_err)^2
                    double a0 = -pr.ty, a1 = pr.tx;
                    double wl = wm * cfg.w_lat;
                    st.Q[0 * nx_s + 0] += wl * a0 * a0;
                    st.Q[0 * nx_s + 1] += wl * a0 * a1;
                    st.Q[1 * nx_s + 0] += wl * a1 * a0;
                    st.Q[1 * nx_s + 1] += wl * a1 * a1;
                    st.q[0] += wl * a0 * pr.lat_err;
                    st.q[1] += wl * a1 * pr.lat_err;

                    // Yaw tracking
                    st.Q[2 * nx_s + 2] += wm * cfg.w_yaw;
                    st.q[2] += wm * cfg.w_yaw * eyaw;

                    // Speed tracking
                    st.Q[4 * nx_s + 4] += wm * cfg.w_speed;
                    st.q[4] += wm * cfg.w_speed * (xk[4] - v_cap);

                    // Hitch alignment: (dpsi1 - dpsi2 + phi)^2
                    double wh = wm * cfg.w_hitch;
                    st.Q[2 * nx_s + 2] += wh;
                    st.Q[3 * nx_s + 3] += wh;
                    st.Q[2 * nx_s + 3] -= wh;
                    st.Q[3 * nx_s + 2] -= wh;
                    st.q[2] += wh * phi;
                    st.q[3] -= wh * phi;

                    if (!elastic) {
                        // Hard speed & steering bounds on x_k[4], x_k[7]
                        st.x_min[4] = p.v_min - xk[4];
                        st.x_max[4] = p.v_max - xk[4];
                        st.x_min[7] = -p.max_steer - xk[7];
                        st.x_max[7] = p.max_steer - xk[7];
                    }

                    // Stage linear inequalities
                    int n_extra = elastic ? 4 : 0;
                    int mk = static_cast<int>(soft_rows[k].size()) + n_extra;
                    st.m = mk;
                    st.C.assign(static_cast<size_t>(mk) * nx_s, 0.0);
                    st.h.assign(mk, 0.0);
                    if (k < N) st.D.assign(static_cast<size_t>(mk) * nu_s, 0.0);

                    int r_idx = 0;
                    for (const auto& sr : soft_rows[k]) {
                        for (int i = 0; i < 8; ++i) st.C[r_idx * nx_s + i] = sr.c[i];
                        if (elastic) st.C[r_idx * nx_s + 10] = -1.0; // -s_k <= rhs
                        st.h[r_idx++] = sr.rhs;
                    }
                    if (elastic) {
                        // Relaxed speed & steering limits via per-stage slack x_k[10] = s_k
                        st.C[r_idx * nx_s + 4] = -1.0; st.C[r_idx * nx_s + 10] = -1.0; st.h[r_idx++] = xk[4] - p.v_min;
                        st.C[r_idx * nx_s + 4] =  1.0; st.C[r_idx * nx_s + 10] = -1.0; st.h[r_idx++] = p.v_max - xk[4];
                        st.C[r_idx * nx_s + 7] =  1.0; st.C[r_idx * nx_s + 10] = -1.0; st.h[r_idx++] = p.max_steer - xk[7];
                        st.C[r_idx * nx_s + 7] = -1.0; st.C[r_idx * nx_s + 10] = -1.0; st.h[r_idx++] = p.max_steer + xk[7];
                    }
                }

                if (k < N) {
                    st.A.assign(static_cast<size_t>(nx_s) * nx_s, 0.0);
                    st.B.assign(static_cast<size_t>(nx_s) * nu_s, 0.0);
                    st.d.assign(nx_s, 0.0);
                    for (int r = 0; r < 8; ++r) {
                        for (int c = 0; c < 8; ++c) st.A[r * nx_s + c] = Fx_all[k][r * 8 + c];
                        st.B[r * nu_s + 0] = Fu_all[k][r * 2 + 0];
                        st.B[r * nu_s + 1] = Fu_all[k][r * 2 + 1];
                    }
                    // Shift previous control: x_{k+1}[8..9] = u_k[0..1]
                    st.B[8 * nu_s + 0] = 1.0;
                    st.B[9 * nu_s + 1] = 1.0;
                    if (elastic) {
                        // Shift stage slack: x_{k+1}[10] = u_k[2] (covers stages 1..N including terminal!)
                        st.B[10 * nu_s + 2] = 1.0;
                    }

                    st.R.assign(static_cast<size_t>(nu_s) * nu_s, 0.0);
                    st.r.assign(nu_s, 0.0);
                    st.S.assign(static_cast<size_t>(nx_s) * nu_s, 0.0);
                    st.R[0 * nu_s + 0] = cfg.w_ax + reg_val;
                    st.r[0] = cfg.w_ax * u_c[2 * k + 0];
                    st.R[1 * nu_s + 1] = cfg.w_ddelta + reg_val;
                    st.r[1] = cfg.w_ddelta * u_c[2 * k + 1];
                    if (elastic) {
                        st.R[2 * nu_s + 2] = cfg.slack_l2;
                        st.r[2] = cfg.slack_l1;
                    }

                    // Exact control-smoothness coupling for k >= 1: (u_k - u_{k-1} + du_k - du_{k-1})^2
                    if (k >= 1) {
                        double dax0 = u_c[2 * k + 0] - u_c[2 * (k - 1) + 0];
                        double ddd0 = u_c[2 * k + 1] - u_c[2 * (k - 1) + 1];
                        st.R[0 * nu_s + 0] += cfg.w_dax;
                        st.Q[8 * nx_s + 8] += cfg.w_dax;
                        st.S[8 * nu_s + 0] -= cfg.w_dax;
                        st.r[0] += cfg.w_dax * dax0;
                        st.q[8] -= cfg.w_dax * dax0;

                        st.R[1 * nu_s + 1] += cfg.w_dddelta;
                        st.Q[9 * nx_s + 9] += cfg.w_dddelta;
                        st.S[9 * nu_s + 1] -= cfg.w_dddelta;
                        st.r[1] += cfg.w_dddelta * ddd0;
                        st.q[9] -= cfg.w_dddelta * ddd0;
                    }

                    // Hard actuator & trust-region box bounds
                    double axk = u_c[2 * k], ddk = u_c[2 * k + 1];
                    st.u_min.assign(nu_s, -INF_B);
                    st.u_max.assign(nu_s, INF_B);
                    st.u_min[0] = std::max(p.max_dcc - axk, -cfg.trust_ax);
                    st.u_max[0] = std::min(p.max_acc - axk, cfg.trust_ax);
                    st.u_min[1] = std::max(-p.max_steer_rate - ddk, -cfg.trust_ddelta);
                    st.u_max[1] = std::min(p.max_steer_rate - ddk, cfg.trust_ddelta);
                    if (elastic) {
                        st.u_min[2] = 0.0;
                        st.u_max[2] = 50.0;
                    }
                }
            }

            SparseOCPConfig rcfg;
            rcfg.max_iters = 40;
            rcfg.eps_abs = (cfg.upper_mode == 1) ? 1e-4 : 1e-5;
            rcfg.eps_rel = rcfg.eps_abs;
            return solve_sparse_riccati_ocp(N, nx_s, nu_s, x0_zero.data(), stages, rcfg);
        };

        // Fast path: hard 10D/2D O(N) Riccati Mehrotra-IPM (zero slacks!)
        SparseOCPSolution sol_h = run_riccati_pass(false);
        out.qp_iters_total += sol_h.iterations;
        if (sol_h.status == 0 && sol_h.kkt_primal < 1e-3) {
            out.qp_solve_time_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_qp0).count();
            du_out.assign(nu_tot, 0.0);
            for (int k = 0; k < N; ++k) {
                du_out[2 * k + 0] = sol_h.u[k * 2 + 0];
                du_out[2 * k + 1] = sol_h.u[k * 2 + 1];
            }
            slack_max_out = 0.0;
            qp_st_out = QPStatus::OPTIMAL;
            return;
        }

        // Strict O(N) elastic recovery pass (11D/3D with per-stage s_k >= 0)
        SparseOCPSolution sol_e = run_riccati_pass(true);
        out.qp_solve_time_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_qp0).count();
        out.qp_iters_total += sol_e.iterations;
        du_out.assign(nu_tot, 0.0);
        double smax = 0.0;
        for (int k = 0; k < N; ++k) {
            du_out[2 * k + 0] = sol_e.u[k * 3 + 0];
            du_out[2 * k + 1] = sol_e.u[k * 3 + 1];
            smax = std::max(smax, std::max(0.0, sol_e.u[k * 3 + 2]));
        }
        slack_max_out = smax;
        qp_st_out = (sol_e.status == 0) ? QPStatus::OPTIMAL : (sol_e.status == 1 ? QPStatus::MAX_ITER : QPStatus::NUMERICAL_ERROR);
    };

    // Main SQP / SQP-RTI loop (routes cleanly between O(N^3) Full-Condensing GI and O(N) Sparse Riccati-IPM)
    const bool use_sparse = (cfg.qp_backend == 2) || (cfg.qp_backend == 0 && N >= cfg.auto_sparse_horizon);
    out.used_sparse_backend = use_sparse ? 1 : 0;

    const bool need_sens = (cfg.interaction_mode == 1);
    const int max_iters = (cfg.upper_mode == 1) ? 1 : cfg.max_sqp_iters;
    double reg = cfg.reg_init;

    std::vector<double> veh_trajs, vru_trajs, d_veh_p, d_vru_p;
    if (use_sparse) {
        rollout_agents_sparse(ego_traj, need_sens, veh_trajs, vru_trajs, d_veh_p, d_vru_p);
    } else {
        rollout_agents(ego_traj, need_sens, veh_trajs, vru_trajs, d_veh_p, d_vru_p);
    }
    double cur_merit = eval_merit(ego_traj, u, veh_trajs, vru_trajs);
    QPStatus final_st = QPStatus::OPTIMAL;

    for (int it = 0; it < max_iters; ++it) {
        out.sqp_iters = it + 1;
        std::vector<double> du;
        double smax = 0.0;
        if (use_sparse) {
            solve_sparse_truck_qp(ego_traj, u, veh_trajs, vru_trajs, d_veh_p, d_vru_p, reg, du, smax, final_st);
        } else {
            solve_condensed_truck_qp(ego_traj, u, veh_trajs, vru_trajs, d_veh_p, d_vru_p, reg, du, smax, final_st);
        }
        out.slack_used_max = smax;

        if (final_st == QPStatus::INFEASIBLE || final_st == QPStatus::NUMERICAL_ERROR) break;
        double step_norm = 0.0;
        for (double v : du) step_norm = std::max(step_norm, std::abs(v));

        if (cfg.upper_mode == 1) {
            for (int k = 0; k < N; ++k) {
                u[2 * k] = std::max(p.max_dcc, std::min(p.max_acc, u[2 * k] + du[2 * k]));
                u[2 * k + 1] = std::max(-p.max_steer_rate, std::min(p.max_steer_rate, u[2 * k + 1] + du[2 * k + 1]));
            }
            rollout_ego(u, ego_traj);
            std::vector<double> dv_dum, du_dum;
            if (use_sparse) {
                rollout_agents_sparse(ego_traj, false, veh_trajs, vru_trajs, dv_dum, du_dum);
            } else {
                rollout_agents(ego_traj, false, veh_trajs, vru_trajs, dv_dum, du_dum);
            }
            break;
        }

        bool accepted = false;
        double alpha = 1.0;
        for (int ls = 0; ls < cfg.ls_max_steps; ++ls) {
            std::vector<double> cand_u(nu_tot);
            for (int k = 0; k < N; ++k) {
                cand_u[2 * k] = std::max(p.max_dcc, std::min(p.max_acc, u[2 * k] + alpha * du[2 * k]));
                cand_u[2 * k + 1] = std::max(-p.max_steer_rate, std::min(p.max_steer_rate, u[2 * k + 1] + alpha * du[2 * k + 1]));
            }
            std::vector<double> cx, cv, cu, dcv, dcu;
            rollout_ego(cand_u, cx);
            if (use_sparse) {
                rollout_agents_sparse(cx, need_sens, cv, cu, dcv, dcu);
            } else {
                rollout_agents(cx, need_sens, cv, cu, dcv, dcu);
            }
            double cm = eval_merit(cx, cand_u, cv, cu);
            if (cm <= cur_merit + 1e-5) {
                u = std::move(cand_u);
                ego_traj = std::move(cx);
                veh_trajs = std::move(cv);
                vru_trajs = std::move(cu);
                d_veh_p = std::move(dcv);
                d_vru_p = std::move(dcu);
                cur_merit = cm;
                reg = std::max(cfg.reg_min, reg * 0.5);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            reg = std::min(cfg.reg_max, reg * 4.0);
            if (reg >= cfg.reg_max) break;
        } else if (step_norm < cfg.step_tol) {
            break;
        }
    }

    // Independent 1-step & horizon multi-body swept-volume hard safety audit + stabilizing brake fallback
    auto audit_step1 = [&](const double s0[8], const double s1[8], double& cl_v, double& cl_u, double& cl_b) -> bool {
        double c0[16], c1[16];
        TruckBodyGeometry::body_centers(s0, p, c0);
        TruckBodyGeometry::body_centers(s1, p, c1);
        cl_v = 999.0; cl_u = 999.0; cl_b = 999.0;
        for (int b = 0; b < 8; ++b) {
            for (int s = 0; s < B; ++s) {
                double qx, qy;
                double d1 = point_to_segment_dist(c1[2 * b], c1[2 * b + 1], boundaries[s], qx, qy);
                double dm = point_to_segment_dist(0.5 * (c0[2 * b] + c1[2 * b]), 0.5 * (c0[2 * b + 1] + c1[2 * b + 1]), boundaries[s], qx, qy);
                cl_b = std::min(cl_b, std::min(d1, dm) - hw_truck);
            }
            for (int j = 0; j < V; ++j) {
                double v_rad = 0.5 * std::hypot(vehs_init[j].length * 0.6, vehs_init[j].width);
                double d = swept_pair_dist_cpp(
                    c0[2 * b], c0[2 * b + 1], c1[2 * b], c1[2 * b + 1],
                    veh_trajs[(j * (N + 1) + 0) * 4 + 0], veh_trajs[(j * (N + 1) + 0) * 4 + 1],
                    veh_trajs[(j * (N + 1) + 1) * 4 + 0], veh_trajs[(j * (N + 1) + 1) * 4 + 1]
                );
                cl_v = std::min(cl_v, d - (body_rad[b] + v_rad));
            }
            for (int i = 0; i < U; ++i) {
                double d = swept_pair_dist_cpp(
                    c0[2 * b], c0[2 * b + 1], c1[2 * b], c1[2 * b + 1],
                    vru_trajs[(i * (N + 1) + 0) * 4 + 0], vru_trajs[(i * (N + 1) + 0) * 4 + 1],
                    vru_trajs[(i * (N + 1) + 1) * 4 + 0], vru_trajs[(i * (N + 1) + 1) * 4 + 1]
                );
                cl_u = std::min(cl_u, d - (body_rad[b] + vrus_init[i].radius));
                // Also audit non-cooperative CV trajectory of VRU (never rely on VRU yielding to 49t truck)
                double d_cv = swept_pair_dist_cpp(
                    c0[2 * b], c0[2 * b + 1], c1[2 * b], c1[2 * b + 1],
                    vrus_init[i].x, vrus_init[i].y,
                    vrus_init[i].x + dt * vrus_init[i].vx, vrus_init[i].y + dt * vrus_init[i].vy
                );
                cl_u = std::min(cl_u, d_cv - (body_rad[b] + vrus_init[i].radius));
            }
        }
        bool ok = (cl_v >= 0.35) && (cl_u >= 0.35) && (cl_b >= 0.05)
               && (std::abs(wrap_angle(s1[2] - s1[3])) <= p.max_hitch_angle)
               && (std::abs(truck_lat_accel(s1, p)) <= p.max_lat_accel + 0.15);
        return ok;
    };

    if (cfg.enable_safety_filter != 0) {
        // 1. RSS / Dynamic Braking-Reachability Guard for 49t heavy truck against same-lane lead vehicles
        // (prevents short-horizon MPC from entering an unrecoverable braking deficit when a lead car slams brakes)
        double h1x = std::cos(ego_x0[2]), h1y = std::sin(ego_x0[2]);
        double n1x = -h1y, n1y = h1x;
        double v_ego = std::max(0.0, ego_x0[4]);
        double ego_front_ext = p.tractor_wheelbase + p.tractor_front_overhang; // 6.0 m ahead of rear axle
        constexpr double lead_worst_dcc = 5.5; // passenger car emergency braking (m/s^2)
        double rss_ax_cap = p.max_acc;
        for (int j = 0; j < V; ++j) {
            double rx = vehs_init[j].x - ego_x0[0];
            double ry = vehs_init[j].y - ego_x0[1];
            double lon = rx * h1x + ry * h1y;
            double lat = std::abs(rx * n1x + ry * n1y);
            if (lon <= 0.0 || lat > 2.3) continue;
            double v_lead_lon = std::max(0.0, vehs_init[j].speed * (std::cos(vehs_init[j].yaw) * h1x + std::sin(vehs_init[j].yaw) * h1y));
            double net_gap = lon - ego_front_ext - 0.5 * vehs_init[j].length;
            double d_stop_ego = v_ego * dt + (v_ego * v_ego) / (2.0 * std::abs(p.max_dcc));
            double d_stop_lead = (v_lead_lon * v_lead_lon) / (2.0 * lead_worst_dcc);
            double rss_margin = net_gap - (d_stop_ego - d_stop_lead) - 2.5;
            if (rss_margin < 0.0 && v_ego > 0.2) {
                // Compute required deceleration to restore braking reachability smoothly
                double avail_stop = std::max(1.0, net_gap + d_stop_lead - 2.0 - v_ego * dt);
                double a_req = -(v_ego * v_ego) / (2.0 * avail_stop);
                // Blend aggressively toward max_dcc as rss_margin becomes more negative
                if (rss_margin < -1.5) a_req = std::min(a_req, p.max_dcc);
                rss_ax_cap = std::min(rss_ax_cap, std::max(p.max_dcc, a_req));
            }
        }
        // 1b. RSS Crosswalk / Crossing-VRU Braking-Reachability Guard (SOTIF)
        // A 49t heavy truck must NEVER rely on a crossing pedestrian/cyclist to yield.
        for (int i = 0; i < U; ++i) {
            double rx = vrus_init[i].x - ego_x0[0];
            double ry = vrus_init[i].y - ego_x0[1];
            double lon = rx * h1x + ry * h1y;
            double lat = rx * n1x + ry * n1y;
            double v_lat = vrus_init[i].vx * n1x + vrus_init[i].vy * n1y;
            double net_gap = lon - ego_front_ext - vrus_init[i].radius;
            if (net_gap < -1.5 || net_gap > 45.0) continue;

            double half_corr = 0.5 * p.tractor_width + vrus_init[i].radius + 0.90;
            double t_enter = -1.0, t_exit = -1.0;
            if (std::abs(lat) <= half_corr) {
                t_enter = 0.0;
                if (std::abs(v_lat) > 0.05) {
                    // Time until VRU exits the opposite boundary of the corridor
                    double dist_to_exit = (v_lat > 0.0) ? (half_corr - lat) : (half_corr + lat);
                    t_exit = std::max(0.5, dist_to_exit / std::abs(v_lat));
                } else {
                    t_exit = 10.0;
                }
            } else if (lat * v_lat < -0.05) {
                t_enter = (std::abs(lat) - half_corr) / std::abs(v_lat);
                t_exit = (std::abs(lat) + half_corr) / std::abs(v_lat);
            }
            if (t_enter < 0.0 || t_enter > 5.0) continue;

            double v_ref = std::max(v_ego, 1.0);
            double t_front = std::max(0.0, net_gap) / v_ref;
            double t_rear = std::max(0.0, net_gap + 20.5) / v_ref;
            bool time_overlap = (t_enter <= t_rear + 0.6) && (t_exit >= std::max(0.0, t_front - 0.8));
            if (time_overlap) {
                double d_stop_ego = v_ego * dt + (v_ego * v_ego) / (2.0 * std::abs(p.max_dcc));
                double rss_margin = net_gap - d_stop_ego - 2.2;
                if (rss_margin < 0.0) {
                    if (v_ego <= 0.35 && net_gap < 4.5) {
                        // Hold stop cleanly until VRU clears the crosswalk corridor
                        rss_ax_cap = std::min(rss_ax_cap, -std::min(2.0, v_ego / std::max(dt, 1e-3)));
                    } else if (v_ego > 0.2) {
                        double avail_stop = std::max(0.8, net_gap - 1.6 - v_ego * dt);
                        double a_req = -(v_ego * v_ego) / (2.0 * avail_stop);
                        if (rss_margin < -1.0) a_req = std::min(a_req, p.max_dcc);
                        rss_ax_cap = std::min(rss_ax_cap, std::max(p.max_dcc, a_req));
                    }
                }
            }
        }
        if (u[0] > rss_ax_cap + 1e-4) {
            u[0] = rss_ax_cap;
            truck_step_rk4(ego_x0, &u[0], dt, p, &ego_traj[8], 1);
            out.action_modified = 1;
        }

        // 2. Multi-body 8-circle continuous swept-volume & stability hard check
        double cv1, cu1, cb1;
        bool safe1 = audit_step1(&ego_traj[0], &ego_traj[8], cv1, cu1, cb1);
        if (!safe1) {
            double nom_min = std::min({cv1, cu1, cb1});
            double ax_b = std::max(p.max_dcc, -ego_x0[4] / std::max(dt, 1e-3));
            double dd_cands[5] = {
                0.0,
                std::max(-p.max_steer_rate, std::min(p.max_steer_rate, -ego_x0[7] / dt)),
                u[1], p.max_steer_rate, -p.max_steer_rate
            };
            double best_u[2] = {ax_b, 0.0};
            double best_sc = -1e9;
            double best_min_c = -1e9;
            bool best_ok = false;
            for (double axc : {ax_b, 0.5 * ax_b}) {
                for (double ddc : dd_cands) {
                    double uc[2] = {axc, ddc}, s1c[8];
                    truck_step_rk4(ego_x0, uc, dt, p, s1c, 1);
                    double tv, tu, tb;
                    bool okc = audit_step1(ego_x0, s1c, tv, tu, tb);
                    double mc = std::min({tv, tu, tb});
                    double sc = (okc ? 100.0 : 0.0) + mc - 0.1 * std::abs(wrap_angle(s1c[2] - s1c[3]));
                    if (sc > best_sc) {
                        best_sc = sc; best_u[0] = axc; best_u[1] = ddc; best_min_c = mc; best_ok = okc;
                    }
                }
            }
            if (best_ok || best_min_c > nom_min + 1e-3) {
                u[0] = best_u[0]; u[1] = best_u[1];
                truck_step_rk4(ego_x0, best_u, dt, p, &ego_traj[8], 1);
                out.action_modified = 1;
                out.fallback_triggered = 1;
            }
        }
    }

    // Horizon summary audit
    for (int k = 0; k <= N; ++k) {
        const double* xk = &ego_traj[k * 8];
        out.max_hitch_rad = std::max(out.max_hitch_rad, std::abs(wrap_angle(xk[2] - xk[3])));
        out.max_lat_accel = std::max(out.max_lat_accel, std::abs(truck_lat_accel(xk, p)));
        out.max_offtracking = std::max(out.max_offtracking, TruckBodyGeometry::offtracking(xk, p));
    }
    double cv1, cu1, cb1;
    audit_step1(&ego_traj[0], &ego_traj[8], cv1, cu1, cb1);
    out.min_veh_clear = cv1;
    out.min_vru_clear = cu1;
    out.min_bnd_clear = cb1;
    out.status = out.fallback_triggered ? 5 : static_cast<int>(final_st);
    out.controls = std::move(u);
    out.ego_traj = std::move(ego_traj);
    out.veh_trajs = std::move(veh_trajs);
    out.vru_trajs = std::move(vru_trajs);
    out.solve_time_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    return out;
}

}  // namespace sicnav
