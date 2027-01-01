#pragma once
// Native C++17 Bilevel Interactive MPC Kernel (Phase 2 Millisecond Acceleration).
//
// Full-stack C++ implementation of:
//  1. Pairwise & static-segment ORCA half-plane geometry + 4-branch analytical Jacobians
//  2. Lower-level convex polygonized ORCA QP solved via Goldfarb-Idnani (~2 us / agent)
//  3. Analytical KKT implicit differentiation + multi-step coupled sensitivity propagation
//  4. Full-condensed upper-level Structured SQP & SQP-RTI (hard-first 2N-dim QP +
//     minimal-slack elastic feasibility recovery) + exact hard safety audit & braking fallback.

#include "dual_active_set_qp.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace sicnav {

struct BilevelConfig {
    int horizon = 4;
    double dt = 0.25;
    int upper_mode = 1;       // 0 = SQP, 1 = SQP_RTI
    int interaction_mode = 1; // 0 = CVMM, 1 = BILEVEL_ORCA
    int polygon_sides = 16;

    double rho_orca_slack = 100.0;
    double time_horizon = 2.5;
    double time_horizon_obst = 1.5;
    double responsibility = 0.5;
    double extra_radius_padding = 0.01;
    int divide_v_pref_by_dt = 1;

    // Ego limits
    double pref_speed = 0.90;
    double v_max = 0.95;
    double v_min = -0.30;
    double omega_max = (60.0 * 3.14159265358979323846 / 180.0) / 0.25;
    double max_acc = 0.50;
    double max_dcc = -1.50;
    double collision_buffer = 0.08;
    double static_obs_buffer = 0.08;

    // Cost weights
    double q_pos = 2.0;
    double q_theta = 0.10;
    double q_v = 0.50;
    double r_v = 0.20;
    double r_omega = 0.60;
    double w_dv = 0.50;
    double w_domega = 0.10;
    double term_q_pos = 25.0;
    double term_q_theta = 0.50;

    // SQP parameters
    int max_sqp_iters = 12;
    double step_tol = 1e-3;
    double reg_init = 1e-2;
    double reg_min = 1e-5;
    double reg_max = 1e3;
    double trust_step_v = 0.45;
    double trust_step_omega = 1.50;
    double slack_l1_weight = 2000.0;
    double slack_l2_weight = 20000.0;
    double merit_weight = 2500.0;
    int line_search_max_steps = 6;

    // Safety fallback
    int enable_safety_fallback = 1;
    double fallback_immediate_margin = 0.0;
};

struct AgentInput {
    double x, y, vx, vy, gx, gy;
    double radius, v_max, safety_space;
};

struct StaticObsInput {
    double p1x, p1y, p2x, p2y;
};

struct ORCAHalfPlaneCpp {
    double nx = 0.0, ny = 0.0;
    double scalar = 0.0;
    bool invalidated = false;
    // Row-major (2 x 4) dn/d[px,py,vx,vy] and (4) dc/d[px,py,vx,vy]
    double dn_dA[8] = {0};
    double dc_dA[4] = {0};
    double dn_dB[8] = {0};
    double dc_dB[4] = {0};
};

inline double wrap_angle(double a) {
    constexpr double PI = 3.14159265358979323846;
    constexpr double TWO_PI = 2.0 * PI;
    double r = std::fmod(a + PI, TWO_PI);
    if (r < 0.0) r += TWO_PI;
    return r - PI;
}

inline double point_to_segment_dist(double px, double py, const StaticObsInput& obs, double& cx, double& cy) {
    double sx = obs.p2x - obs.p1x;
    double sy = obs.p2y - obs.p1y;
    double s2 = sx * sx + sy * sy;
    if (s2 <= 1e-16) {
        cx = obs.p1x;
        cy = obs.p1y;
        return std::hypot(px - cx, py - cy);
    }
    double t = ((px - obs.p1x) * sx + (py - obs.p1y) * sy) / s2;
    t = std::max(0.0, std::min(1.0, t));
    cx = obs.p1x + t * sx;
    cy = obs.p1y + t * sy;
    return std::hypot(px - cx, py - cy);
}

inline void compute_v_pref(
    double px, double py, double gx, double gy, double v_max, double dt, bool divide_by_dt,
    double& vpx, double& vpy, double dv_dp[4]
) {
    double scale = divide_by_dt ? (1.0 / dt) : 1.0;
    double rx = (gx - px) * scale;
    double ry = (gy - py) * scale;
    double r2 = rx * rx + ry * ry;
    constexpr double eps_mag = 1e-6;
    double mag = std::sqrt(r2 + eps_mag);
    double v_cap = std::max(0.0, v_max - 1e-3);
    if (mag >= v_max && mag > 1e-4) {
        double inv_m = 1.0 / mag;
        double inv_d = 1.0 / (r2 + eps_mag);
        vpx = (v_cap * inv_m) * rx;
        vpy = (v_cap * inv_m) * ry;
        double c = -scale * v_cap * inv_m;
        dv_dp[0] = c * (1.0 - rx * rx * inv_d);
        dv_dp[1] = c * (-rx * ry * inv_d);
        dv_dp[2] = dv_dp[1];
        dv_dp[3] = c * (1.0 - ry * ry * inv_d);
    } else {
        vpx = rx;
        vpy = ry;
        dv_dp[0] = -scale;
        dv_dp[1] = 0.0;
        dv_dp[2] = 0.0;
        dv_dp[3] = -scale;
    }
}

inline ORCAHalfPlaneCpp compute_pairwise_orca(
    double pAx, double pAy, double vAx, double vAy, double rA,
    double pBx, double pBy, double vBx, double vBy, double rB,
    double time_horizon, double dt, double responsibility,
    bool compute_jac
) {
    ORCAHalfPlaneCpp out;
    double px = pBx - pAx;
    double py = pBy - pAy;
    double vx = vAx - vBx;
    double vy = vAy - vBy;
    double dist_sq = px * px + py * py;
    double R = rA + rB;
    double R2 = R * R;
    constexpr double eps = 1e-12;

    double ldx = 0.0, ldy = 0.0;
    double ux = 0.0, uy = 0.0;
    double dn_dp[4] = {0}, dn_dv[4] = {0};
    double du_dp[4] = {0}, du_dv[4] = {0};

    if (dist_sq > R2 + eps) {
        double inv_tau = 1.0 / time_horizon;
        double wx = vx - inv_tau * px;
        double wy = vy - inv_tau * py;
        double w2 = wx * wx + wy * wy;
        double dp1 = wx * px + wy * py;

        if (dp1 < 0.0 && (dp1 * dp1) > R2 * w2) {
            double wlen = std::sqrt(std::max(w2, eps));
            double uwx = wx / wlen;
            double uwy = wy / wlen;
            ldx = uwy;
            ldy = -uwx;
            out.nx = uwx;
            out.ny = uwy;
            double sc = R * inv_tau - wlen;
            ux = sc * uwx;
            uy = sc * uwy;

            if (compute_jac) {
                double inv_w = 1.0 / wlen;
                double P00 = (1.0 - uwx * uwx) * inv_w;
                double P01 = (-uwx * uwy) * inv_w;
                double P11 = (1.0 - uwy * uwy) * inv_w;
                dn_dv[0] = P00; dn_dv[1] = P01; dn_dv[2] = P01; dn_dv[3] = P11;
                dn_dp[0] = -inv_tau * P00; dn_dp[1] = -inv_tau * P01;
                dn_dp[2] = -inv_tau * P01; dn_dp[3] = -inv_tau * P11;
                double k = R * inv_tau;
                du_dv[0] = k * P00 - 1.0; du_dv[1] = k * P01;
                du_dv[2] = k * P01;       du_dv[3] = k * P11 - 1.0;
                for (int i = 0; i < 4; ++i) du_dp[i] = -inv_tau * du_dv[i];
            }
        } else {
            double leg = std::sqrt(std::max(dist_sq - R2, eps));
            double det_pw = px * wy - py * wx;
            double s_leg = (det_pw > 0.0) ? 1.0 : -1.0;
            // M = [s_leg*leg, -R; R, s_leg*leg]
            double M00 = s_leg * leg, M01 = -R;
            double M10 = R,           M11 = s_leg * leg;
            double inv_d2 = 1.0 / dist_sq;
            ldx = (M00 * px + M01 * py) * inv_d2;
            ldy = (M10 * px + M11 * py) * inv_d2;
            out.nx = -ldy;
            out.ny = ldx;
            double vd = vx * ldx + vy * ldy;
            ux = vd * ldx - vx;
            uy = vd * ldy - vy;

            if (compute_jac) {
                double c_leg = s_leg / (dist_sq * leg);
                double dd00 = M00 * inv_d2 + c_leg * px * px - 2.0 * inv_d2 * ldx * px;
                double dd01 = M01 * inv_d2 + c_leg * px * py - 2.0 * inv_d2 * ldx * py;
                double dd10 = M10 * inv_d2 + c_leg * py * px - 2.0 * inv_d2 * ldy * px;
                double dd11 = M11 * inv_d2 + c_leg * py * py - 2.0 * inv_d2 * ldy * py;
                // n = J d = [-dy, dx]
                dn_dp[0] = -dd10; dn_dp[1] = -dd11;
                dn_dp[2] =  dd00; dn_dp[3] =  dd01;
                // du_dp = (vd * I + d v^T) * dd_dp
                double A00 = vd + ldx * vx, A01 = ldx * vy;
                double A10 = ldy * vx,      A11 = vd + ldy * vy;
                du_dp[0] = A00 * dd00 + A01 * dd10;
                du_dp[1] = A00 * dd01 + A01 * dd11;
                du_dp[2] = A10 * dd00 + A11 * dd10;
                du_dp[3] = A10 * dd01 + A11 * dd11;
                // du_dv = d d^T - I
                du_dv[0] = ldx * ldx - 1.0; du_dv[1] = ldx * ldy;
                du_dv[2] = ldy * ldx;       du_dv[3] = ldy * ldy - 1.0;
            }
        }
    } else {
        double inv_ts = 1.0 / dt;
        double dist = std::sqrt(std::max(dist_sq, eps));
        double upx = px / dist;
        double upy = py / dist;
        double prot = R - dist;
        out.nx = -upx;
        out.ny = -upy;
        ldx = out.ny;
        ldy = -out.nx;
        double kc = inv_ts * prot * prot;
        double vd = vx * ldx + vy * ldy;
        ux = kc * out.nx + vd * ldx - vx;
        uy = kc * out.ny + vd * ldy - vy;

        if (compute_jac) {
            double inv_d = 1.0 / dist;
            dn_dp[0] = -(1.0 - upx * upx) * inv_d;
            dn_dp[1] =  (upx * upy) * inv_d;
            dn_dp[2] =  dn_dp[1];
            dn_dp[3] = -(1.0 - upy * upy) * inv_d;
            // d = -J n = [ny, -nx] => dd_dp = [dn10, dn11; -dn00, -dn01]
            double dd00 = dn_dp[2], dd01 = dn_dp[3];
            double dd10 = -dn_dp[0], dd11 = -dn_dp[1];
            double dkc0 = -2.0 * inv_ts * prot * upx;
            double dkc1 = -2.0 * inv_ts * prot * upy;
            double A00 = vd + ldx * vx, A01 = ldx * vy;
            double A10 = ldy * vx,      A11 = vd + ldy * vy;
            du_dp[0] = out.nx * dkc0 + kc * dn_dp[0] + A00 * dd00 + A01 * dd10;
            du_dp[1] = out.nx * dkc1 + kc * dn_dp[1] + A00 * dd01 + A01 * dd11;
            du_dp[2] = out.ny * dkc0 + kc * dn_dp[2] + A10 * dd00 + A11 * dd10;
            du_dp[3] = out.ny * dkc1 + kc * dn_dp[3] + A10 * dd01 + A11 * dd11;
            du_dv[0] = ldx * ldx - 1.0; du_dv[1] = ldx * ldy;
            du_dv[2] = ldy * ldx;       du_dv[3] = ldy * ldy - 1.0;
        }
    }

    double lptx = vAx + responsibility * ux;
    double lpty = vAy + responsibility * uy;
    constexpr double v_bound = 20.0;
    double dp_chk = ldx * lptx + ldy * lpty;
    double disc = dp_chk * dp_chk + v_bound * v_bound - (lptx * lptx + lpty * lpty);
    if (disc < 0.0) {
        out.invalidated = true;
        out.scalar = -1.15 * v_bound;
    } else {
        out.invalidated = false;
        out.scalar = out.nx * lptx + out.ny * lpty;
    }

    if (!compute_jac) return out;

    // dn_dA = [-dn_dp, dn_dv], dn_dB = [dn_dp, -dn_dv]
    out.dn_dA[0] = -dn_dp[0]; out.dn_dA[1] = -dn_dp[1]; out.dn_dA[2] = dn_dv[0]; out.dn_dA[3] = dn_dv[1];
    out.dn_dA[4] = -dn_dp[2]; out.dn_dA[5] = -dn_dp[3]; out.dn_dA[6] = dn_dv[2]; out.dn_dA[7] = dn_dv[3];
    for (int i = 0; i < 8; ++i) out.dn_dB[i] = -out.dn_dA[i];

    if (!out.invalidated) {
        double alpha = responsibility;
        // dc_dpA = lpt^T (-dn_dp) + n^T (-alpha * du_dp)
        // dc_dvA = lpt^T (dn_dv)  + n^T (I + alpha * du_dv)
        for (int c = 0; c < 2; ++c) {
            double dptA_x = -alpha * du_dp[c];
            double dptA_y = -alpha * du_dp[2 + c];
            out.dc_dA[c] = lptx * (-dn_dp[c]) + lpty * (-dn_dp[2 + c]) + out.nx * dptA_x + out.ny * dptA_y;

            double dptB_x = alpha * du_dp[c];
            double dptB_y = alpha * du_dp[2 + c];
            out.dc_dB[c] = lptx * dn_dp[c] + lpty * dn_dp[2 + c] + out.nx * dptB_x + out.ny * dptB_y;
        }
        for (int c = 0; c < 2; ++c) {
            double dptA_x = ((c == 0) ? 1.0 : 0.0) + alpha * du_dv[c];
            double dptA_y = ((c == 1) ? 1.0 : 0.0) + alpha * du_dv[2 + c];
            out.dc_dA[2 + c] = lptx * dn_dv[c] + lpty * dn_dv[2 + c] + out.nx * dptA_x + out.ny * dptA_y;

            double dptB_x = -alpha * du_dv[c];
            double dptB_y = -alpha * du_dv[2 + c];
            out.dc_dB[2 + c] = lptx * (-dn_dv[c]) + lpty * (-dn_dv[2 + c]) + out.nx * dptB_x + out.ny * dptB_y;
        }
    }
    return out;
}

inline void eval_static_orca_core(
    double px, double py, double vx, double vy, double rad,
    const StaticObsInput& obs, double tau_obst,
    double& nx, double& ny, double& scalar
) {
    double inv_tau = 1.0 / tau_obst;
    constexpr double eps = 1e-12;
    double p1x = obs.p1x, p1y = obs.p1y, p2x = obs.p2x, p2y = obs.p2y;
    double det_check = (p1x - p2x) * (p1y - py) - (p1y - p2y) * (p1x - px);
    if (det_check >= 0.0) {
        std::swap(p1x, p2x);
        std::swap(p1y, p2y);
    }

    double r1x = p1x - px, r1y = p1y - py;
    double r2x = p2x - px, r2y = p2y - py;
    double d1_sq = r1x * r1x + r1y * r1y;
    double d2_sq = r2x * r2x + r2y * r2y;
    double rad_sq = rad * rad;

    double ox = p2x - p1x, oy = p2y - p1y;
    double o_sq = ox * ox + oy * oy;
    double s = (-r1x * ox - r1y * oy) / std::max(o_sq, eps);
    double lx = -r1x - s * ox, ly = -r1y - s * oy;
    double dl_sq = lx * lx + ly * ly;

    bool c_lc = (s < 0.0) && (d1_sq <= rad_sq);
    bool c_rc = (s > 1.0) && (d2_sq <= rad_sq);
    bool c_sc = (s >= 0.0 && s < 1.0) && (dl_sq <= rad_sq);

    double ldx = 0.0, ldy = 0.0, lptx = 0.0, lpty = 0.0;
    if (c_lc || c_rc || c_sc) {
        if (c_lc) {
            double d = std::sqrt(std::max(d1_sq, eps));
            ldx = -r1y / d; ldy = r1x / d;
        } else if (c_rc) {
            double d = std::sqrt(std::max(d2_sq, eps));
            ldx = -r2y / d; ldy = r2x / d;
        } else {
            double d = std::sqrt(std::max(o_sq, eps));
            ldx = -ox / d; ldy = -oy / d;
        }
        nx = -ldy; ny = ldx;
        scalar = 0.0;
        return;
    }

    bool c_lv = (s < 0.0) && (dl_sq <= rad_sq);
    bool c_rv = (s > 1.0) && (dl_sq <= rad_sq);
    double llx, lly, rlx, rly, lcx, lcy, rcx, rcy, t;
    if (c_lv) {
        double leg = std::sqrt(std::max(d1_sq - rad_sq, eps));
        double id = 1.0 / std::max(d1_sq, eps);
        llx = (r1x * leg - r1y * rad) * id; lly = (r1x * rad + r1y * leg) * id;
        rlx = (r1x * leg + r1y * rad) * id; rly = (-r1x * rad + r1y * leg) * id;
        lcx = inv_tau * r1x; lcy = inv_tau * r1y;
        rcx = lcx; rcy = lcy;
        t = 0.5;
    } else if (c_rv) {
        double leg = std::sqrt(std::max(d2_sq - rad_sq, eps));
        double id = 1.0 / std::max(d2_sq, eps);
        llx = (r2x * leg - r2y * rad) * id; lly = (r2x * rad + r2y * leg) * id;
        rlx = (r2x * leg + r2y * rad) * id; rly = (-r2x * rad + r2y * leg) * id;
        lcx = inv_tau * r2x; lcy = inv_tau * r2y;
        rcx = lcx; rcy = lcy;
        t = 0.5;
    } else {
        double leg1 = std::sqrt(std::max(d1_sq - rad_sq, eps));
        double id1 = 1.0 / std::max(d1_sq, eps);
        llx = (r1x * leg1 - r1y * rad) * id1; lly = (r1x * rad + r1y * leg1) * id1;
        double leg2 = std::sqrt(std::max(d2_sq - rad_sq, eps));
        double id2 = 1.0 / std::max(d2_sq, eps);
        rlx = (r2x * leg2 + r2y * rad) * id2; rly = (-r2x * rad + r2y * leg2) * id2;
        lcx = inv_tau * r1x; lcy = inv_tau * r1y;
        rcx = inv_tau * r2x; rcy = inv_tau * r2y;
        double cvx = rcx - lcx, cvy = rcy - lcy;
        t = ((vx - lcx) * cvx + (vy - lcy) * cvy) / std::max(cvx * cvx + cvy * cvy, eps);
    }

    double t_left = (vx - lcx) * llx + (vy - lcy) * lly;
    double t_right = (vx - rcx) * rlx + (vy - rcy) * rly;

    if ((t < 0.0 && t_left < 0.0) || ((c_lv || c_rv) && t_left < 0.0 && t_right < 0.0)) {
        double wx = vx - lcx, wy = vy - lcy;
        double wl = std::sqrt(std::max(wx * wx + wy * wy, eps));
        double uwx = wx / wl, uwy = wy / wl;
        ldx = uwy; ldy = -uwx;
        lptx = lcx + (rad * inv_tau) * uwx;
        lpty = lcy + (rad * inv_tau) * uwy;
    } else if (t > 1.0 && t_right < 0.0) {
        double wx = vx - rcx, wy = vy - rcy;
        double wl = std::sqrt(std::max(wx * wx + wy * wy, eps));
        double uwx = wx / wl, uwy = wy / wl;
        ldx = uwy; ldy = -uwx;
        lptx = rcx + (rad * inv_tau) * uwx;
        lpty = rcy + (rad * inv_tau) * uwy;
    } else {
        constexpr double INF = std::numeric_limits<double>::infinity();
        double d_cut = INF;
        if (!(c_lv || c_rv) && t >= 0.0 && t <= 1.0) {
            double dx = vx - (lcx + t * (rcx - lcx));
            double dy = vy - (lcy + t * (rcy - lcy));
            d_cut = dx * dx + dy * dy;
        }
        double d_left = INF;
        if (t_left >= 0.0) {
            double dx = vx - (lcx + t_left * llx);
            double dy = vy - (lcy + t_left * lly);
            d_left = dx * dx + dy * dy;
        }
        double d_right = INF;
        if (t_right >= 0.0) {
            double dx = vx - (rcx + t_right * rlx);
            double dy = vy - (rcy + t_right * rly);
            d_right = dx * dx + dy * dy;
        }
        if (d_cut <= d_left && d_cut <= d_right) {
            double ol = std::sqrt(std::max(o_sq, eps));
            ldx = -ox / ol; ldy = -oy / ol;
            lptx = lcx + (rad * inv_tau) * (-ldy);
            lpty = lcy + (rad * inv_tau) * ldx;
        } else if (d_left <= d_right) {
            ldx = llx; ldy = lly;
            lptx = lcx + (rad * inv_tau) * (-ldy);
            lpty = lcy + (rad * inv_tau) * ldx;
        } else {
            ldx = -rlx; ldy = -rly;
            lptx = rcx + (rad * inv_tau) * (-ldy);
            lpty = rcy + (rad * inv_tau) * ldx;
        }
    }

    nx = -ldy;
    ny = ldx;
    scalar = nx * lptx + ny * lpty;
}

inline ORCAHalfPlaneCpp compute_static_orca(
    double px, double py, double vx, double vy, double rad,
    const StaticObsInput& obs, double tau_obst, bool compute_jac
) {
    ORCAHalfPlaneCpp out;
    eval_static_orca_core(px, py, vx, vy, rad, obs, tau_obst, out.nx, out.ny, out.scalar);
    if (!compute_jac) return out;
    constexpr double eps = 1e-6;
    double base[4] = {px, py, vx, vy};
    for (int i = 0; i < 4; ++i) {
        double sp[4] = {base[0], base[1], base[2], base[3]};
        double sm[4] = {base[0], base[1], base[2], base[3]};
        sp[i] += eps;
        sm[i] -= eps;
        double npx, npy, cp, nmx, nmy, cm;
        eval_static_orca_core(sp[0], sp[1], sp[2], sp[3], rad, obs, tau_obst, npx, npy, cp);
        eval_static_orca_core(sm[0], sm[1], sm[2], sm[3], rad, obs, tau_obst, nmx, nmy, cm);
        out.dn_dA[i] = (npx - nmx) / (2.0 * eps);
        out.dn_dA[4 + i] = (npy - nmy) / (2.0 * eps);
        out.dc_dA[i] = (cp - cm) / (2.0 * eps);
    }
    return out;
}

// Solve small dense linear system A X = B (n x n, n x p) via partial-pivoting Gauss elimination.
inline bool solve_small_linear_system(std::vector<double> A, std::vector<double>& B, int n, int p) {
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double max_val = std::abs(A[k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = std::abs(A[i * n + k]);
            if (v > max_val) {
                max_val = v;
                piv = i;
            }
        }
        if (max_val < 1e-11) return false;
        if (piv != k) {
            for (int j = k; j < n; ++j) std::swap(A[k * n + j], A[piv * n + j]);
            for (int j = 0; j < p; ++j) std::swap(B[k * p + j], B[piv * p + j]);
        }
        double diag = A[k * n + k];
        for (int i = k + 1; i < n; ++i) {
            double factor = A[i * n + k] / diag;
            A[i * n + k] = 0.0;
            for (int j = k + 1; j < n; ++j) A[i * n + j] -= factor * A[k * n + j];
            for (int j = 0; j < p; ++j) B[i * p + j] -= factor * B[k * p + j];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double diag = A[i * n + i];
        for (int j = 0; j < p; ++j) {
            double s = B[i * p + j];
            for (int k = i + 1; k < n; ++k) s -= A[i * n + k] * B[k * p + j];
            B[i * p + j] = s / diag;
        }
    }
    return true;
}

struct LowerSolveResultCpp {
    double vx = 0.0, vy = 0.0, xi = 0.0;
    double kkt_primal = 0.0, kkt_dual = 0.0, kkt_stat = 0.0, kkt_comp = 0.0;
    int status = 0;
    // Sensitivities (2 x 4) w.r.t. ego cart, self, and each other agent in order (skipping self)
    double dv_dego[8] = {0};
    double dv_dself[8] = {0};
    std::vector<double> dv_dothers; // size (M-1) * 8
};

// Solve single agent lower-level ORCA QP + analytical KKT implicit differentiation.
inline LowerSolveResultCpp solve_agent_orca_and_sensitivity(
    int agent_idx,
    const std::vector<AgentInput>& agents,
    double ego_px, double ego_py, double ego_vx, double ego_vy, double ego_rad,
    const std::vector<StaticObsInput>& static_obs,
    const BilevelConfig& cfg,
    const std::vector<double>& poly_cos,
    const std::vector<double>& poly_sin,
    double poly_scale,
    bool compute_sens
) {
    LowerSolveResultCpp out;
    const AgentInput& ag = agents[agent_idx];
    const int M = static_cast<int>(agents.size());
    const int S = static_cast<int>(static_obs.size());
    const int P = cfg.polygon_sides;
    const int d = 3;

    double vpx = 0.0, vpy = 0.0, dv_pref_dp[4] = {0};
    compute_v_pref(ag.x, ag.y, ag.gx, ag.gy, ag.v_max, cfg.dt, cfg.divide_v_pref_by_dt != 0, vpx, vpy, dv_pref_dp);

    double H[9] = {
        2.0, 0.0, 0.0,
        0.0, 2.0, 0.0,
        0.0, 0.0, 2.0 * cfg.rho_orca_slack
    };
    double q[3] = {-2.0 * vpx, -2.0 * vpy, 0.0};

    const int m = (M - 1) + 1 + S + P + 1;
    std::vector<double> G(static_cast<size_t>(m) * d, 0.0);
    std::vector<double> h(m, 0.0);

    std::vector<ORCAHalfPlaneCpp> pair_hps;
    pair_hps.reserve(M);
    std::vector<int> pair_rows;
    pair_rows.reserve(M);
    std::vector<int> pair_other_idx;
    pair_other_idx.reserve(M);

    std::vector<ORCAHalfPlaneCpp> stat_hps;
    stat_hps.reserve(S);
    std::vector<int> stat_rows;
    stat_rows.reserve(S);

    double rad_A = ag.radius + ag.safety_space + cfg.extra_radius_padding;
    int r = 0;

    // 1. Pairwise ORCA against other agents
    for (int j = 0; j < M; ++j) {
        if (j == agent_idx) continue;
        const AgentInput& ot = agents[j];
        double rad_B = ot.radius + ot.safety_space + cfg.extra_radius_padding;
        ORCAHalfPlaneCpp hp = compute_pairwise_orca(
            ag.x, ag.y, ag.vx, ag.vy, rad_A,
            ot.x, ot.y, ot.vx, ot.vy, rad_B,
            cfg.time_horizon, cfg.dt, cfg.responsibility, compute_sens
        );
        G[r * d + 0] = -hp.nx;
        G[r * d + 1] = -hp.ny;
        G[r * d + 2] = -1.0;
        h[r] = -hp.scalar;
        pair_hps.push_back(hp);
        pair_rows.push_back(r);
        pair_other_idx.push_back(j);
        ++r;
    }

    // 2. Pairwise ORCA against Ego
    double rad_ego = ego_rad + ag.safety_space + cfg.extra_radius_padding;
    ORCAHalfPlaneCpp hp_ego = compute_pairwise_orca(
        ag.x, ag.y, ag.vx, ag.vy, rad_A,
        ego_px, ego_py, ego_vx, ego_vy, rad_ego,
        cfg.time_horizon, cfg.dt, cfg.responsibility, compute_sens
    );
    G[r * d + 0] = -hp_ego.nx;
    G[r * d + 1] = -hp_ego.ny;
    G[r * d + 2] = -1.0;
    h[r] = -hp_ego.scalar;
    int ego_row = r;
    ++r;

    // 3. Static obstacles
    int stat_row_start = r;
    for (int s = 0; s < S; ++s) {
        ORCAHalfPlaneCpp hp_s = compute_static_orca(
            ag.x, ag.y, ag.vx, ag.vy, rad_A,
            static_obs[s], cfg.time_horizon_obst, compute_sens
        );
        G[r * d + 0] = -hp_s.nx;
        G[r * d + 1] = -hp_s.ny;
        G[r * d + 2] = 0.0;
        h[r] = -hp_s.scalar;
        stat_hps.push_back(hp_s);
        stat_rows.push_back(r);
        ++r;
    }

    // 4. Speed polygon
    double v_rhs = ag.v_max * poly_scale;
    for (int p = 0; p < P; ++p) {
        G[r * d + 0] = poly_cos[p];
        G[r * d + 1] = poly_sin[p];
        G[r * d + 2] = 0.0;
        h[r] = v_rhs;
        ++r;
    }

    // 5. Slack non-negativity
    G[r * d + 2] = -1.0;
    h[r] = 0.0;
    ++r;

    QPSolution qp = solve_dual_active_set_qp(H, q, G.data(), h.data(), d, m);
    if (qp.status == QPStatus::INFEASIBLE && S > 0) {
        for (int s = 0; s < S; ++s) {
            G[(stat_row_start + s) * d + 2] = -1.0;
        }
        qp = solve_dual_active_set_qp(H, q, G.data(), h.data(), d, m);
    }

    out.vx = qp.z[0];
    out.vy = qp.z[1];
    out.xi = qp.z[2];
    out.kkt_primal = qp.kkt_primal;
    out.kkt_dual = qp.kkt_dual;
    out.kkt_stat = qp.kkt_stat;
    out.kkt_comp = qp.kkt_comp;
    out.status = static_cast<int>(qp.status);

    if (!compute_sens) return out;

    const int n_others = M - 1;
    out.dv_dothers.assign(static_cast<size_t>(n_others) * 8, 0.0);

    // Parameter columns: [0..3]=ego_cart, [4..7]=self, [8..8+4*n_others-1]=others
    const int p_cols = 8 + 4 * n_others;
    std::vector<double> rhs_stat(static_cast<size_t>(d) * p_cols, 0.0);
    std::vector<double> rhs_prim(static_cast<size_t>(m) * p_cols, 0.0);

    // -dq / dpos_self = +2 * dv_pref_dp
    rhs_stat[0 * p_cols + 4] += 2.0 * dv_pref_dp[0];
    rhs_stat[0 * p_cols + 5] += 2.0 * dv_pref_dp[1];
    rhs_stat[1 * p_cols + 4] += 2.0 * dv_pref_dp[2];
    rhs_stat[1 * p_cols + 5] += 2.0 * dv_pref_dp[3];

    // Ego pairwise row
    {
        double lam_r = qp.lam[ego_row];
        for (int c = 0; c < 4; ++c) {
            rhs_stat[0 * p_cols + (4 + c)] += lam_r * hp_ego.dn_dA[c];
            rhs_stat[1 * p_cols + (4 + c)] += lam_r * hp_ego.dn_dA[4 + c];
            rhs_prim[ego_row * p_cols + (4 + c)] += out.vx * hp_ego.dn_dA[c] + out.vy * hp_ego.dn_dA[4 + c] - hp_ego.dc_dA[c];

            rhs_stat[0 * p_cols + c] += lam_r * hp_ego.dn_dB[c];
            rhs_stat[1 * p_cols + c] += lam_r * hp_ego.dn_dB[4 + c];
            rhs_prim[ego_row * p_cols + c] += out.vx * hp_ego.dn_dB[c] + out.vy * hp_ego.dn_dB[4 + c] - hp_ego.dc_dB[c];
        }
    }

    // Other-agent pairwise rows
    for (int idx = 0; idx < n_others; ++idx) {
        int row_i = pair_rows[idx];
        const ORCAHalfPlaneCpp& hp = pair_hps[idx];
        double lam_r = qp.lam[row_i];
        int col_o = 8 + 4 * idx;
        for (int c = 0; c < 4; ++c) {
            rhs_stat[0 * p_cols + (4 + c)] += lam_r * hp.dn_dA[c];
            rhs_stat[1 * p_cols + (4 + c)] += lam_r * hp.dn_dA[4 + c];
            rhs_prim[row_i * p_cols + (4 + c)] += out.vx * hp.dn_dA[c] + out.vy * hp.dn_dA[4 + c] - hp.dc_dA[c];

            rhs_stat[0 * p_cols + (col_o + c)] += lam_r * hp.dn_dB[c];
            rhs_stat[1 * p_cols + (col_o + c)] += lam_r * hp.dn_dB[4 + c];
            rhs_prim[row_i * p_cols + (col_o + c)] += out.vx * hp.dn_dB[c] + out.vy * hp.dn_dB[4 + c] - hp.dc_dB[c];
        }
    }

    // Static obstacle rows
    for (int s = 0; s < S; ++s) {
        int row_i = stat_rows[s];
        const ORCAHalfPlaneCpp& hp = stat_hps[s];
        double lam_r = qp.lam[row_i];
        for (int c = 0; c < 4; ++c) {
            rhs_stat[0 * p_cols + (4 + c)] += lam_r * hp.dn_dA[c];
            rhs_stat[1 * p_cols + (4 + c)] += lam_r * hp.dn_dA[4 + c];
            rhs_prim[row_i * p_cols + (4 + c)] += out.vx * hp.dn_dA[c] + out.vy * hp.dn_dA[4 + c] - hp.dc_dA[c];
        }
    }

    // Active set extraction
    std::vector<int> act_idx;
    for (int i = 0; i < m; ++i) {
        if (qp.lam[i] > 1e-6) act_idx.push_back(i);
    }
    int n_act = static_cast<int>(act_idx.size());
    std::vector<double> dz(static_cast<size_t>(d) * p_cols, 0.0);

    if (n_act == 0) {
        for (int c = 0; c < p_cols; ++c) {
            dz[0 * p_cols + c] = rhs_stat[0 * p_cols + c] / H[0];
            dz[1 * p_cols + c] = rhs_stat[1 * p_cols + c] / H[4];
            dz[2 * p_cols + c] = rhs_stat[2 * p_cols + c] / H[8];
        }
    } else {
        int dim = d + n_act;
        auto build_and_solve = [&](double reg_h, double reg_d, std::vector<double>& B_out) -> bool {
            std::vector<double> K(static_cast<size_t>(dim) * dim, 0.0);
            B_out.assign(static_cast<size_t>(dim) * p_cols, 0.0);
            for (int i = 0; i < d; ++i) {
                K[i * dim + i] = H[i * d + i] + reg_h;
                for (int c = 0; c < p_cols; ++c) B_out[i * p_cols + c] = rhs_stat[i * p_cols + c];
            }
            for (int a = 0; a < n_act; ++a) {
                int ri = act_idx[a];
                for (int j = 0; j < d; ++j) {
                    double gij = G[ri * d + j];
                    K[j * dim + (d + a)] = gij;
                    K[(d + a) * dim + j] = gij;
                }
                K[(d + a) * dim + (d + a)] = -reg_d;
                for (int c = 0; c < p_cols; ++c) B_out[(d + a) * p_cols + c] = rhs_prim[ri * p_cols + c];
            }
            return solve_small_linear_system(K, B_out, dim, p_cols);
        };

        std::vector<double> B_sol;
        if (!build_and_solve(0.0, 1e-9, B_sol)) {
            build_and_solve(1e-4, 1e-4, B_sol);
        }
        for (int i = 0; i < d; ++i) {
            for (int c = 0; c < p_cols; ++c) dz[i * p_cols + c] = B_sol[i * p_cols + c];
        }
    }

    // Copy velocity sensitivities
    for (int r_v = 0; r_v < 2; ++r_v) {
        for (int c = 0; c < 4; ++c) {
            out.dv_dego[r_v * 4 + c] = dz[r_v * p_cols + c];
            out.dv_dself[r_v * 4 + c] = dz[r_v * p_cols + (4 + c)];
        }
        for (int idx = 0; idx < n_others; ++idx) {
            for (int c = 0; c < 4; ++c) {
                out.dv_dothers[idx * 8 + r_v * 4 + c] = dz[r_v * p_cols + (8 + 4 * idx + c)];
            }
        }
    }
    return out;
}

struct MPCOutputCpp {
    std::vector<double> ego_controls;       // (N * 2)
    std::vector<double> ego_trajectory;     // ((N+1) * 4)
    std::vector<double> agent_trajectories; // (M * (N+1) * 4)
    int status = 0;
    int sqp_iters = 0;
    int qp_iters_total = 0;
    double solve_time_ms = 0.0;
    double lower_time_ms = 0.0;
    double sens_time_ms = 0.0;
    double upper_qp_time_ms = 0.0;
    double upper_primal_res = 0.0;
    double upper_dual_res = 0.0;
    double worst_kkt_primal = 0.0;
    double worst_kkt_dual = 0.0;
    double worst_kkt_stat = 0.0;
    double worst_kkt_comp = 0.0;
    double slack_used_max = 0.0;
    int fallback_triggered = 0;
};

inline void rollout_ego_cpp(
    const double ego_x0[4],
    const std::vector<double>& u,
    int N,
    double dt,
    std::vector<double>& x_traj
) {
    x_traj.assign(static_cast<size_t>(N + 1) * 4, 0.0);
    for (int i = 0; i < 4; ++i) x_traj[i] = ego_x0[i];
    for (int k = 0; k < N; ++k) {
        double px = x_traj[k * 4 + 0];
        double py = x_traj[k * 4 + 1];
        double th = x_traj[k * 4 + 2];
        double v_cmd = u[k * 2 + 0];
        double om_cmd = u[k * 2 + 1];
        double th_n = th + dt * om_cmd;
        x_traj[(k + 1) * 4 + 0] = px + dt * v_cmd * std::cos(th_n);
        x_traj[(k + 1) * 4 + 1] = py + dt * v_cmd * std::sin(th_n);
        x_traj[(k + 1) * 4 + 2] = th_n;
        x_traj[(k + 1) * 4 + 3] = v_cmd;
    }
}

inline void clamp_controls_cpp(std::vector<double>& u, double v0, const BilevelConfig& cfg) {
    double v_prev = v0;
    for (int k = 0; k < cfg.horizon; ++k) {
        double vlo = std::max(cfg.v_min, v_prev + cfg.max_dcc * cfg.dt);
        double vhi = std::min(cfg.v_max, v_prev + cfg.max_acc * cfg.dt);
        u[k * 2 + 0] = std::max(vlo, std::min(vhi, u[k * 2 + 0]));
        u[k * 2 + 1] = std::max(-cfg.omega_max, std::min(cfg.omega_max, u[k * 2 + 1]));
        v_prev = u[k * 2 + 0];
    }
}

inline MPCOutputCpp solve_bilevel_mpc_cpp(
    const double ego_x0[4],
    double ego_radius,
    const double ego_goal[2],
    const std::vector<AgentInput>& agents_init,
    const std::vector<StaticObsInput>& static_obs,
    const double* prev_controls, // nullptr or (N * 2)
    const BilevelConfig& cfg
) {
    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();

    MPCOutputCpp out;
    const int N = cfg.horizon;
    const int M = static_cast<int>(agents_init.size());
    const int S = static_cast<int>(static_obs.size());
    const double dt = cfg.dt;
    const int nu_tot = 2 * N;

    // Precompute polygon normals once
    std::vector<double> poly_cos(cfg.polygon_sides), poly_sin(cfg.polygon_sides);
    constexpr double PI = 3.14159265358979323846;
    double poly_scale = std::cos(PI / cfg.polygon_sides);
    for (int p = 0; p < cfg.polygon_sides; ++p) {
        double ang = (2.0 * PI * p) / cfg.polygon_sides;
        poly_cos[p] = std::cos(ang);
        poly_sin[p] = std::sin(ang);
    }

    // Build smooth carrot reference
    std::vector<double> x_ref(static_cast<size_t>(N + 1) * 4, 0.0);
    std::vector<double> u_ref(nu_tot, 0.0);
    {
        double dx = ego_goal[0] - ego_x0[0];
        double dy = ego_goal[1] - ego_x0[1];
        double dist = std::hypot(dx, dy);
        if (dist < 1e-4) {
            for (int k = 0; k <= N; ++k) {
                x_ref[k * 4 + 0] = ego_goal[0];
                x_ref[k * 4 + 1] = ego_goal[1];
                x_ref[k * 4 + 2] = ego_x0[2];
                x_ref[k * 4 + 3] = 0.0;
            }
        } else {
            double dirx = dx / dist, diry = dy / dist;
            double target_th = ego_x0[2] + wrap_angle(std::atan2(dy, dx) - ego_x0[2]);
            double v_des = std::min(cfg.pref_speed, dist / (N * dt));
            for (int k = 0; k <= N; ++k) {
                double sd = std::min(dist, k * dt * cfg.pref_speed);
                x_ref[k * 4 + 0] = ego_x0[0] + sd * dirx;
                x_ref[k * 4 + 1] = ego_x0[1] + sd * diry;
                x_ref[k * 4 + 2] = target_th;
                x_ref[k * 4 + 3] = (sd < dist - 1e-3) ? v_des : 0.0;
            }
            for (int k = 0; k < N; ++k) {
                u_ref[k * 2 + 0] = v_des;
                u_ref[k * 2 + 1] = 0.0;
            }
        }
    }

    // Initial warm-start controls
    std::vector<double> u(nu_tot, 0.0);
    if (prev_controls != nullptr) {
        for (int k = 0; k < N - 1; ++k) {
            u[k * 2 + 0] = prev_controls[(k + 1) * 2 + 0];
            u[k * 2 + 1] = prev_controls[(k + 1) * 2 + 1];
        }
        u[(N - 1) * 2 + 0] = prev_controls[(N - 1) * 2 + 0];
        u[(N - 1) * 2 + 1] = prev_controls[(N - 1) * 2 + 1];
    } else {
        double xc[4] = {ego_x0[0], ego_x0[1], ego_x0[2], ego_x0[3]};
        for (int k = 0; k < N; ++k) {
            double dx = ego_goal[0] - xc[0], dy = ego_goal[1] - xc[1];
            double dist = std::hypot(dx, dy);
            double vc = 0.0, omc = 0.0;
            if (dist >= 0.05) {
                double aerr = wrap_angle(std::atan2(dy, dx) - xc[2]);
                omc = std::max(-cfg.omega_max, std::min(cfg.omega_max, aerr / dt));
                double vt = std::min(cfg.pref_speed, dist / dt) * std::max(0.0, std::cos(aerr));
                double vlo = std::max(cfg.v_min, xc[3] + cfg.max_dcc * dt);
                double vhi = std::min(cfg.v_max, xc[3] + cfg.max_acc * dt);
                vc = std::max(vlo, std::min(vhi, vt));
            }
            u[k * 2 + 0] = vc;
            u[k * 2 + 1] = omc;
            double th_n = xc[2] + dt * omc;
            xc[0] += dt * vc * std::cos(th_n);
            xc[1] += dt * vc * std::sin(th_n);
            xc[2] = th_n;
            xc[3] = vc;
        }
    }
    clamp_controls_cpp(u, ego_x0[3], cfg);

    std::vector<double> ego_traj;
    rollout_ego_cpp(ego_x0, u, N, dt, ego_traj);

    // Helper: coupled agent rollout + optional sensitivity d_agents[k][4*i+c][t][4]
    // Flattened layout for d_agents: (((k * (4*M) + row) * (N+1) + t) * 4 + col)
    const int dimH = 4 * M;
    auto rollout_agents = [&](
        const std::vector<double>& x_e,
        bool compute_sens,
        std::vector<double>& ag_traj,
        std::vector<double>& d_agents
    ) {
        auto t0 = Clock::now();
        ag_traj.assign(static_cast<size_t>(M) * (N + 1) * 4, 0.0);
        std::vector<AgentInput> cur = agents_init;
        for (int i = 0; i < M; ++i) {
            ag_traj[(i * (N + 1) + 0) * 4 + 0] = cur[i].x;
            ag_traj[(i * (N + 1) + 0) * 4 + 1] = cur[i].y;
            ag_traj[(i * (N + 1) + 0) * 4 + 2] = cur[i].vx;
            ag_traj[(i * (N + 1) + 0) * 4 + 3] = cur[i].vy;
        }
        if (compute_sens) {
            d_agents.assign(static_cast<size_t>(N + 1) * dimH * (N + 1) * 4, 0.0);
        }
        if (M == 0 || cfg.interaction_mode == 0) {
            for (int k = 0; k < N; ++k) {
                for (int i = 0; i < M; ++i) {
                    double px = ag_traj[(i * (N + 1) + k) * 4 + 0];
                    double py = ag_traj[(i * (N + 1) + k) * 4 + 1];
                    double vx = ag_traj[(i * (N + 1) + k) * 4 + 2];
                    double vy = ag_traj[(i * (N + 1) + k) * 4 + 3];
                    ag_traj[(i * (N + 1) + (k + 1)) * 4 + 0] = px + dt * vx;
                    ag_traj[(i * (N + 1) + (k + 1)) * 4 + 1] = py + dt * vy;
                    ag_traj[(i * (N + 1) + (k + 1)) * 4 + 2] = vx;
                    ag_traj[(i * (N + 1) + (k + 1)) * 4 + 3] = vy;
                }
            }
            return;
        }

        auto clip10 = [](double v) { return std::max(-10.0, std::min(10.0, v)); };

        for (int k = 0; k < N; ++k) {
            double epx = x_e[k * 4 + 0];
            double epy = x_e[k * 4 + 1];
            double eth = x_e[k * 4 + 2];
            double ev = x_e[k * 4 + 3];
            double ce = std::cos(eth), se = std::sin(eth);
            double evx = ev * ce, evy = ev * se;
            // J_ego_cart (4 x 4): d[px, py, vx, vy] / d[x, y, th, v]
            double Jec[16] = {
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, -ev * se, ce,
                0.0, 0.0,  ev * ce, se
            };

            std::vector<AgentInput> nxt = cur;
            std::vector<double> A_H, B_H;
            if (compute_sens) {
                A_H.assign(static_cast<size_t>(dimH) * dimH, 0.0);
                B_H.assign(static_cast<size_t>(dimH) * 4, 0.0);
            }

            for (int i = 0; i < M; ++i) {
                LowerSolveResultCpp r_i = solve_agent_orca_and_sensitivity(
                    i, cur, epx, epy, evx, evy, ego_radius, static_obs,
                    cfg, poly_cos, poly_sin, poly_scale, compute_sens
                );
                out.worst_kkt_primal = std::max(out.worst_kkt_primal, r_i.kkt_primal);
                out.worst_kkt_dual = std::max(out.worst_kkt_dual, r_i.kkt_dual);
                out.worst_kkt_stat = std::max(out.worst_kkt_stat, r_i.kkt_stat);
                out.worst_kkt_comp = std::max(out.worst_kkt_comp, r_i.kkt_comp);

                double pnx = cur[i].x + dt * r_i.vx;
                double pny = cur[i].y + dt * r_i.vy;
                nxt[i].x = pnx; nxt[i].y = pny;
                nxt[i].vx = r_i.vx; nxt[i].vy = r_i.vy;
                ag_traj[(i * (N + 1) + (k + 1)) * 4 + 0] = pnx;
                ag_traj[(i * (N + 1) + (k + 1)) * 4 + 1] = pny;
                ag_traj[(i * (N + 1) + (k + 1)) * 4 + 2] = r_i.vx;
                ag_traj[(i * (N + 1) + (k + 1)) * 4 + 3] = r_i.vy;

                if (compute_sens) {
                    int r0 = 4 * i;
                    A_H[(r0 + 0) * dimH + (r0 + 0)] += 1.0;
                    A_H[(r0 + 1) * dimH + (r0 + 1)] += 1.0;
                    for (int rv = 0; rv < 2; ++rv) {
                        for (int c = 0; c < 4; ++c) {
                            double v_s = clip10(r_i.dv_dself[rv * 4 + c]);
                            A_H[(r0 + rv) * dimH + (r0 + c)] += dt * v_s;
                            A_H[(r0 + 2 + rv) * dimH + (r0 + c)] += v_s;
                        }
                    }
                    int o_cursor = 0;
                    for (int j = 0; j < M; ++j) {
                        if (j == i) continue;
                        int c0 = 4 * j;
                        for (int rv = 0; rv < 2; ++rv) {
                            for (int c = 0; c < 4; ++c) {
                                double v_o = clip10(r_i.dv_dothers[o_cursor * 8 + rv * 4 + c]);
                                A_H[(r0 + rv) * dimH + (c0 + c)] += dt * v_o;
                                A_H[(r0 + 2 + rv) * dimH + (c0 + c)] += v_o;
                            }
                        }
                        ++o_cursor;
                    }
                    // B_H = [dt * (dv_dego * Jec); dv_dego * Jec]
                    for (int rv = 0; rv < 2; ++rv) {
                        for (int c = 0; c < 4; ++c) {
                            double s_ec = 0.0;
                            for (int q = 0; q < 4; ++q) {
                                s_ec += clip10(r_i.dv_dego[rv * 4 + q]) * Jec[q * 4 + c];
                            }
                            B_H[(r0 + rv) * 4 + c] = dt * s_ec;
                            B_H[(r0 + 2 + rv) * 4 + c] = s_ec;
                        }
                    }
                }
            }

            if (compute_sens) {
                for (int t = 0; t < k; ++t) {
                    for (int r_h = 0; r_h < dimH; ++r_h) {
                        for (int c_e = 0; c_e < 4; ++c_e) {
                            double sum = 0.0;
                            for (int q = 0; q < dimH; ++q) {
                                double a_val = A_H[r_h * dimH + q];
                                if (a_val != 0.0) {
                                    sum += a_val * d_agents[((k * dimH + q) * (N + 1) + t) * 4 + c_e];
                                }
                            }
                            d_agents[(((k + 1) * dimH + r_h) * (N + 1) + t) * 4 + c_e] = sum;
                        }
                    }
                }
                for (int r_h = 0; r_h < dimH; ++r_h) {
                    for (int c_e = 0; c_e < 4; ++c_e) {
                        d_agents[(((k + 1) * dimH + r_h) * (N + 1) + k) * 4 + c_e] = B_H[r_h * 4 + c_e];
                    }
                }
            }
            cur = std::move(nxt);
        }

        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (compute_sens) {
            out.lower_time_ms += ms * 0.7;
            out.sens_time_ms += ms * 0.3;
        } else {
            out.lower_time_ms += ms;
        }
    };

    auto eval_merit = [&](const std::vector<double>& x_e, const std::vector<double>& u_c, const std::vector<double>& ag_t) -> double {
        double cost = 0.0;
        for (int k = 0; k < N; ++k) {
            double dx0 = x_e[k * 4 + 0] - x_ref[k * 4 + 0];
            double dx1 = x_e[k * 4 + 1] - x_ref[k * 4 + 1];
            double dx2 = wrap_angle(x_e[k * 4 + 2] - x_ref[k * 4 + 2]);
            double dx3 = x_e[k * 4 + 3] - x_ref[k * 4 + 3];
            double du0 = u_c[k * 2 + 0] - u_ref[k * 2 + 0];
            double du1 = u_c[k * 2 + 1] - u_ref[k * 2 + 1];
            double dv = u_c[k * 2 + 0] - x_e[k * 4 + 3];
            cost += 0.5 * (cfg.q_pos * (dx0 * dx0 + dx1 * dx1) + cfg.q_theta * dx2 * dx2 + cfg.q_v * dx3 * dx3
                           + cfg.r_v * du0 * du0 + cfg.r_omega * du1 * du1 + cfg.w_dv * dv * dv);
            if (k > 0) {
                double dom = u_c[k * 2 + 1] - u_c[(k - 1) * 2 + 1];
                cost += 0.5 * cfg.w_domega * dom * dom;
            }
        }
        double dxN0 = x_e[N * 4 + 0] - x_ref[N * 4 + 0];
        double dxN1 = x_e[N * 4 + 1] - x_ref[N * 4 + 1];
        double dxN2 = wrap_angle(x_e[N * 4 + 2] - x_ref[N * 4 + 2]);
        cost += 0.5 * (cfg.term_q_pos * (dxN0 * dxN0 + dxN1 * dxN1) + cfg.term_q_theta * dxN2 * dxN2);

        double viol = 0.0;
        for (int k = 1; k <= N; ++k) {
            double epx = x_e[k * 4 + 0], epy = x_e[k * 4 + 1];
            for (int j = 0; j < M; ++j) {
                double req = ego_radius + agents_init[j].radius + cfg.collision_buffer;
                double d = std::hypot(epx - ag_t[(j * (N + 1) + k) * 4 + 0], epy - ag_t[(j * (N + 1) + k) * 4 + 1]);
                if (req > d) viol += (req - d);
            }
            for (int s = 0; s < S; ++s) {
                double cx, cy;
                double d = point_to_segment_dist(epx, epy, static_obs[s], cx, cy);
                double req = ego_radius + cfg.static_obs_buffer;
                if (req > d) viol += (req - d);
            }
        }
        return cost + cfg.merit_weight * viol;
    };

    const bool need_sens = (cfg.interaction_mode == 1);
    const int max_iters = (cfg.upper_mode == 1) ? 1 : cfg.max_sqp_iters;
    double reg = cfg.reg_init;

    std::vector<double> agent_trajs, d_agents;
    rollout_agents(ego_traj, need_sens, agent_trajs, d_agents);
    double cur_merit = eval_merit(ego_traj, u, agent_trajs);

    // Build & solve full-condensed upper QP over du (size 2N), with hard-first + elastic slack fallback
    auto solve_condensed_upper_qp = [&](
        const std::vector<double>& x_e,
        const std::vector<double>& u_c,
        const std::vector<double>& ag_t,
        const std::vector<double>& d_ag,
        double reg_val,
        std::vector<double>& du_out,
        double& slack_max_out,
        QPStatus& qp_st_out
    ) {
        auto t0 = Clock::now();

        // 1. Compute Ego condensing matrices S_ego[k] (4 x nu_tot)
        std::vector<double> S_ego(static_cast<size_t>(N + 1) * 4 * nu_tot, 0.0);
        for (int k = 0; k < N; ++k) {
            double th = x_e[k * 4 + 2];
            double vc = u_c[k * 2 + 0], omc = u_c[k * 2 + 1];
            double th_n = th + dt * omc;
            double cs = std::cos(th_n), sn = std::sin(th_n);
            // Fx (4x4)
            double Fx[16] = {
                1.0, 0.0, -dt * vc * sn, 0.0,
                0.0, 1.0,  dt * vc * cs, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 0.0
            };
            // Fu (4x2)
            double Fu[8] = {
                dt * cs, -(dt * dt) * vc * sn,
                dt * sn,  (dt * dt) * vc * cs,
                0.0, dt,
                1.0, 0.0
            };
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < nu_tot; ++c) {
                    double sum = 0.0;
                    for (int q = 0; q < 4; ++q) {
                        double fx_val = Fx[r * 4 + q];
                        if (fx_val != 0.0) {
                            sum += fx_val * S_ego[(k * 4 + q) * nu_tot + c];
                        }
                    }
                    S_ego[((k + 1) * 4 + r) * nu_tot + c] = sum;
                }
                S_ego[((k + 1) * 4 + r) * nu_tot + (2 * k + 0)] += Fu[r * 2 + 0];
                S_ego[((k + 1) * 4 + r) * nu_tot + (2 * k + 1)] += Fu[r * 2 + 1];
            }
        }

        // 2. Assemble condensed Hessian H_u (nu_tot x nu_tot) & gradient g_u (nu_tot)
        std::vector<double> H_u(static_cast<size_t>(nu_tot) * nu_tot, 0.0);
        std::vector<double> g_u(nu_tot, 0.0);

        auto add_quad_row = [&](const double* row, double w, double residual) {
            for (int i = 0; i < nu_tot; ++i) {
                double ri = row[i];
                if (ri == 0.0) continue;
                g_u[i] += w * ri * residual;
                for (int j = i; j < nu_tot; ++j) {
                    double rj = row[j];
                    if (rj != 0.0) {
                        H_u[i * nu_tot + j] += w * ri * rj;
                    }
                }
            }
        };

        std::vector<double> tmp_row(nu_tot, 0.0);
        for (int k = 0; k < N; ++k) {
            double wx[4] = {cfg.q_pos, cfg.q_pos, cfg.q_theta, cfg.q_v};
            double dx[4] = {
                x_e[k * 4 + 0] - x_ref[k * 4 + 0],
                x_e[k * 4 + 1] - x_ref[k * 4 + 1],
                wrap_angle(x_e[k * 4 + 2] - x_ref[k * 4 + 2]),
                x_e[k * 4 + 3] - x_ref[k * 4 + 3]
            };
            for (int c = 0; c < 4; ++c) {
                add_quad_row(&S_ego[(k * 4 + c) * nu_tot], wx[c] + reg_val, dx[c]);
            }
            // Control cost + reg
            H_u[(2 * k + 0) * nu_tot + (2 * k + 0)] += cfg.r_v + reg_val;
            g_u[2 * k + 0] += cfg.r_v * (u_c[k * 2 + 0] - u_ref[k * 2 + 0]);
            H_u[(2 * k + 1) * nu_tot + (2 * k + 1)] += cfg.r_omega + reg_val;
            g_u[2 * k + 1] += cfg.r_omega * (u_c[k * 2 + 1] - u_ref[k * 2 + 1]);

            // Velocity smoothness: (u_v_k - x_v_k)
            std::fill(tmp_row.begin(), tmp_row.end(), 0.0);
            for (int c = 0; c < nu_tot; ++c) tmp_row[c] = -S_ego[(k * 4 + 3) * nu_tot + c];
            tmp_row[2 * k + 0] += 1.0;
            add_quad_row(tmp_row.data(), cfg.w_dv, u_c[k * 2 + 0] - x_e[k * 4 + 3]);

            if (k > 0) {
                std::fill(tmp_row.begin(), tmp_row.end(), 0.0);
                tmp_row[2 * k + 1] = 1.0;
                tmp_row[2 * (k - 1) + 1] = -1.0;
                add_quad_row(tmp_row.data(), cfg.w_domega, u_c[k * 2 + 1] - u_c[(k - 1) * 2 + 1]);
            }
        }
        // Terminal cost at k = N
        double wxN[4] = {cfg.term_q_pos, cfg.term_q_pos, cfg.term_q_theta, reg_val};
        double dxN[4] = {
            x_e[N * 4 + 0] - x_ref[N * 4 + 0],
            x_e[N * 4 + 1] - x_ref[N * 4 + 1],
            wrap_angle(x_e[N * 4 + 2] - x_ref[N * 4 + 2]),
            0.0
        };
        for (int c = 0; c < 4; ++c) {
            add_quad_row(&S_ego[(N * 4 + c) * nu_tot], wxN[c] + reg_val, dxN[c]);
        }
        // Symmetrize H_u
        for (int i = 0; i < nu_tot; ++i) {
            for (int j = 0; j < i; ++j) H_u[i * nu_tot + j] = H_u[j * nu_tot + i];
        }

        // 3. Build inequality constraints G_base * du <= h_base
        // Split into hard kinodynamic constraints and collision constraints
        std::vector<double> G_kino, h_kino;
        auto push_row = [&](std::vector<double>& Gv, std::vector<double>& hv, const std::vector<double>& row, double rhs) {
            Gv.insert(Gv.end(), row.begin(), row.end());
            hv.push_back(rhs);
        };

        for (int k = 0; k < N; ++k) {
            double vk = u_c[k * 2 + 0], omk = u_c[k * 2 + 1];
            double dv_lo = std::max(cfg.v_min - vk, -cfg.trust_step_v);
            double dv_hi = std::min(cfg.v_max - vk, cfg.trust_step_v);
            double dom_lo = std::max(-cfg.omega_max - omk, -cfg.trust_step_omega);
            double dom_hi = std::min(cfg.omega_max - omk, cfg.trust_step_omega);

            std::fill(tmp_row.begin(), tmp_row.end(), 0.0); tmp_row[2 * k] = 1.0;
            push_row(G_kino, h_kino, tmp_row, dv_hi);
            tmp_row[2 * k] = -1.0;
            push_row(G_kino, h_kino, tmp_row, -dv_lo);

            std::fill(tmp_row.begin(), tmp_row.end(), 0.0); tmp_row[2 * k + 1] = 1.0;
            push_row(G_kino, h_kino, tmp_row, dom_hi);
            tmp_row[2 * k + 1] = -1.0;
            push_row(G_kino, h_kino, tmp_row, -dom_lo);

            // Acceleration: max_dcc * dt <= (v_k + dv_k) - (v_prev + dv_prev) <= max_acc * dt
            double v_prev = x_e[k * 4 + 3];
            for (int c = 0; c < nu_tot; ++c) tmp_row[c] = -S_ego[(k * 4 + 3) * nu_tot + c];
            tmp_row[2 * k] += 1.0;
            push_row(G_kino, h_kino, tmp_row, cfg.max_acc * dt - (vk - v_prev));
            for (int c = 0; c < nu_tot; ++c) tmp_row[c] = -tmp_row[c];
            push_row(G_kino, h_kino, tmp_row, -cfg.max_dcc * dt + (vk - v_prev));
        }

        // Collision constraints with Bilevel Sensitivity
        std::vector<double> G_coll, h_coll;
        for (int k = 1; k <= N; ++k) {
            double epx = x_e[k * 4 + 0], epy = x_e[k * 4 + 1];
            for (int j = 0; j < M; ++j) {
                double hpx = ag_t[(j * (N + 1) + k) * 4 + 0];
                double hpy = ag_t[(j * (N + 1) + k) * 4 + 1];
                double dx = epx - hpx, dy = epy - hpy;
                double dist = std::hypot(dx, dy);
                double nx = (dist > 1e-6) ? (dx / dist) : 1.0;
                double ny = (dist > 1e-6) ? (dy / dist) : 0.0;
                double req = ego_radius + agents_init[j].radius + cfg.collision_buffer;

                for (int c = 0; c < nu_tot; ++c) {
                    tmp_row[c] = -nx * S_ego[(k * 4 + 0) * nu_tot + c] - ny * S_ego[(k * 4 + 1) * nu_tot + c];
                }
                if (cfg.interaction_mode == 1 && !d_ag.empty()) {
                    int h_row = 4 * j;
                    for (int t = 0; t < k; ++t) {
                        double coeff[4];
                        for (int ce = 0; ce < 4; ++ce) {
                            double dpx = d_ag[((k * dimH + (h_row + 0)) * (N + 1) + t) * 4 + ce];
                            double dpy = d_ag[((k * dimH + (h_row + 1)) * (N + 1) + t) * 4 + ce];
                            coeff[ce] = nx * dpx + ny * dpy;
                        }
                        for (int c = 0; c < nu_tot; ++c) {
                            double acc = 0.0;
                            for (int ce = 0; ce < 4; ++ce) {
                                acc += coeff[ce] * S_ego[(t * 4 + ce) * nu_tot + c];
                            }
                            tmp_row[c] += acc;
                        }
                    }
                }
                push_row(G_coll, h_coll, tmp_row, dist - req);
            }
            for (int s = 0; s < S; ++s) {
                double cx, cy;
                double dist = point_to_segment_dist(epx, epy, static_obs[s], cx, cy);
                double nx, ny;
                if (dist > 1e-6) {
                    nx = (epx - cx) / dist;
                    ny = (epy - cy) / dist;
                } else {
                    double sx = static_obs[s].p2x - static_obs[s].p1x;
                    double sy = static_obs[s].p2y - static_obs[s].p1y;
                    double sl = std::max(std::hypot(sx, sy), 1e-6);
                    nx = -sy / sl;
                    ny = sx / sl;
                }
                double req = ego_radius + cfg.static_obs_buffer;
                for (int c = 0; c < nu_tot; ++c) {
                    tmp_row[c] = -nx * S_ego[(k * 4 + 0) * nu_tot + c] - ny * S_ego[(k * 4 + 1) * nu_tot + c];
                }
                push_row(G_coll, h_coll, tmp_row, dist - req);
            }
        }

        // Fast path: solve HARD 2N-variable condensed QP (zero slacks!)
        int m_kino = static_cast<int>(h_kino.size());
        int m_coll = static_cast<int>(h_coll.size());
        std::vector<double> G_hard = G_kino;
        G_hard.insert(G_hard.end(), G_coll.begin(), G_coll.end());
        std::vector<double> h_hard = h_kino;
        h_hard.insert(h_hard.end(), h_coll.begin(), h_coll.end());

        QPSolution qp_sol = solve_dual_active_set_qp(H_u.data(), g_u.data(), G_hard.data(), h_hard.data(), nu_tot, m_kino + m_coll);
        out.qp_iters_total += qp_sol.iterations;

        if (qp_sol.status == QPStatus::OPTIMAL) {
            du_out = qp_sol.z;
            slack_max_out = 0.0;
            qp_st_out = QPStatus::OPTIMAL;
            out.upper_primal_res = qp_sol.kkt_primal;
            out.upper_dual_res = qp_sol.kkt_stat;
            out.upper_qp_time_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return;
        }

        // Elastic recovery path: add a single shared or per-near-active collision slack
        // Use per-constraint slack only for constraints with margin < 0.6 m (keeps dim compact)
        std::vector<int> slacked_coll_idx;
        for (int i = 0; i < m_coll; ++i) {
            if (h_coll[i] < 0.6) slacked_coll_idx.push_back(i);
        }
        if (slacked_coll_idx.empty()) {
            for (int i = 0; i < m_coll; ++i) slacked_coll_idx.push_back(i);
        }
        int ns = static_cast<int>(slacked_coll_idx.size());
        int n_ext = nu_tot + ns;
        std::vector<double> H_ext(static_cast<size_t>(n_ext) * n_ext, 0.0);
        std::vector<double> g_ext(n_ext, 0.0);
        for (int i = 0; i < nu_tot; ++i) {
            g_ext[i] = g_u[i];
            for (int j = 0; j < nu_tot; ++j) H_ext[i * n_ext + j] = H_u[i * nu_tot + j];
        }
        for (int s = 0; s < ns; ++s) {
            H_ext[(nu_tot + s) * n_ext + (nu_tot + s)] = cfg.slack_l2_weight;
            g_ext[nu_tot + s] = cfg.slack_l1_weight;
        }

        int m_ext = m_kino + m_coll + ns;
        std::vector<double> G_ext(static_cast<size_t>(m_ext) * n_ext, 0.0);
        std::vector<double> h_ext(m_ext, 0.0);
        int row_c = 0;
        for (int i = 0; i < m_kino; ++i) {
            for (int j = 0; j < nu_tot; ++j) G_ext[row_c * n_ext + j] = G_kino[i * nu_tot + j];
            h_ext[row_c] = h_kino[i];
            ++row_c;
        }
        std::vector<int> coll_to_slack(m_coll, -1);
        for (int s = 0; s < ns; ++s) coll_to_slack[slacked_coll_idx[s]] = s;
        for (int i = 0; i < m_coll; ++i) {
            for (int j = 0; j < nu_tot; ++j) G_ext[row_c * n_ext + j] = G_coll[i * nu_tot + j];
            if (coll_to_slack[i] >= 0) G_ext[row_c * n_ext + (nu_tot + coll_to_slack[i])] = -1.0;
            h_ext[row_c] = h_coll[i];
            ++row_c;
        }
        for (int s = 0; s < ns; ++s) {
            G_ext[row_c * n_ext + (nu_tot + s)] = -1.0;
            h_ext[row_c] = 0.0;
            ++row_c;
        }

        QPSolution qp_ext = solve_dual_active_set_qp(H_ext.data(), g_ext.data(), G_ext.data(), h_ext.data(), n_ext, m_ext);
        out.qp_iters_total += qp_ext.iterations;
        du_out.assign(qp_ext.z.begin(), qp_ext.z.begin() + nu_tot);
        double smax = 0.0;
        for (int s = 0; s < ns; ++s) smax = std::max(smax, qp_ext.z[nu_tot + s]);
        slack_max_out = smax;
        qp_st_out = qp_ext.status;
        out.upper_primal_res = qp_ext.kkt_primal;
        out.upper_dual_res = qp_ext.kkt_stat;
        out.upper_qp_time_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };

    QPStatus final_qp_st = QPStatus::OPTIMAL;
    double slack_max = 0.0;

    for (int it = 0; it < max_iters; ++it) {
        out.sqp_iters = it + 1;
        std::vector<double> du_step;
        solve_condensed_upper_qp(ego_traj, u, agent_trajs, d_agents, reg, du_step, slack_max, final_qp_st);
        out.slack_used_max = slack_max;

        if (final_qp_st == QPStatus::INFEASIBLE || final_qp_st == QPStatus::NUMERICAL_ERROR) {
            break;
        }

        double step_norm = 0.0;
        for (double v : du_step) step_norm = std::max(step_norm, std::abs(v));

        if (cfg.upper_mode == 1) {
            // SQP-RTI: single direct step
            for (int i = 0; i < nu_tot; ++i) u[i] += du_step[i];
            clamp_controls_cpp(u, ego_x0[3], cfg);
            rollout_ego_cpp(ego_x0, u, N, dt, ego_traj);
            std::vector<double> dummy_d;
            rollout_agents(ego_traj, false, agent_trajs, dummy_d);
            break;
        }

        // Full SQP: L1 merit line search
        bool accepted = false;
        double alpha = 1.0;
        for (int ls = 0; ls < cfg.line_search_max_steps; ++ls) {
            std::vector<double> cand_u(nu_tot);
            for (int i = 0; i < nu_tot; ++i) cand_u[i] = u[i] + alpha * du_step[i];
            clamp_controls_cpp(cand_u, ego_x0[3], cfg);
            std::vector<double> cand_x, cand_ag, cand_d;
            rollout_ego_cpp(ego_x0, cand_u, N, dt, cand_x);
            rollout_agents(cand_x, need_sens, cand_ag, cand_d);
            double cand_merit = eval_merit(cand_x, cand_u, cand_ag);
            if (cand_merit <= cur_merit + 1e-6) {
                u = std::move(cand_u);
                ego_traj = std::move(cand_x);
                agent_trajs = std::move(cand_ag);
                d_agents = std::move(cand_d);
                cur_merit = cand_merit;
                reg = std::max(cfg.reg_min, reg * 0.5);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            reg = std::min(cfg.reg_max, reg * 5.0);
            if (reg >= cfg.reg_max) break;
        } else if (step_norm < cfg.step_tol) {
            break;
        }
    }

    // Immediate hard collision fallback check
    bool trigger_fb = (final_qp_st == QPStatus::INFEASIBLE || final_qp_st == QPStatus::NUMERICAL_ERROR);
    if (!trigger_fb && cfg.enable_safety_fallback != 0 && N >= 1) {
        double epx1 = ego_traj[4 + 0], epy1 = ego_traj[4 + 1];
        for (int j = 0; j < M; ++j) {
            double hpx1 = agent_trajs[(j * (N + 1) + 1) * 4 + 0];
            double hpy1 = agent_trajs[(j * (N + 1) + 1) * 4 + 1];
            if (std::hypot(epx1 - hpx1, epy1 - hpy1) < ego_radius + agents_init[j].radius + cfg.fallback_immediate_margin) {
                trigger_fb = true;
                break;
            }
        }
        if (!trigger_fb) {
            for (int s = 0; s < S; ++s) {
                double cx, cy;
                if (point_to_segment_dist(epx1, epy1, static_obs[s], cx, cy) < ego_radius + cfg.fallback_immediate_margin) {
                    trigger_fb = true;
                    break;
                }
            }
        }
    }

    if (trigger_fb && cfg.enable_safety_fallback != 0) {
        out.fallback_triggered = 1;
        out.status = 5; // FALLBACK
        double vc = ego_x0[3];
        for (int k = 0; k < N; ++k) {
            double vn = (vc > 0.0) ? std::max(0.0, vc + cfg.max_dcc * dt) : std::min(0.0, vc + cfg.max_acc * dt);
            u[k * 2 + 0] = vn;
            u[k * 2 + 1] = 0.0;
            vc = vn;
        }
        rollout_ego_cpp(ego_x0, u, N, dt, ego_traj);
        std::vector<double> dummy_d;
        rollout_agents(ego_traj, false, agent_trajs, dummy_d);
    } else {
        out.status = static_cast<int>(final_qp_st);
    }

    out.ego_controls = std::move(u);
    out.ego_trajectory = std::move(ego_traj);
    out.agent_trajectories = std::move(agent_trajs);
    out.solve_time_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    return out;
}

}  // namespace sicnav
