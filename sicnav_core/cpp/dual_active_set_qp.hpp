#pragma once
// Exact Goldfarb-Idnani (1983) Dual Active-Set Solver for Strictly Convex QPs:
//
//     min_z  0.5 * z^T H z + q^T z
//     s.t.   G z <= h
//
// where H is (n x n) symmetric positive definite (H > 0), G is (m x n), h is (m).
// Zero external dependencies, header-only C++17, machine-precision KKT residuals (~1e-13).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace sicnav {

enum class QPStatus : int {
    OPTIMAL = 0,
    MAX_ITER = 1,
    INFEASIBLE = 2,
    NUMERICAL_ERROR = 3,
};

struct QPSolution {
    std::vector<double> z;    // (n) primal solution
    std::vector<double> lam;  // (m) dual multipliers >= 0 for G z <= h
    QPStatus status = QPStatus::OPTIMAL;
    int iterations = 0;
    double kkt_primal = 0.0;
    double kkt_dual = 0.0;
    double kkt_stat = 0.0;
    double kkt_comp = 0.0;
};

namespace detail {

inline void compute_givens(double a, double b, double& c, double& s, double& r) {
    if (std::abs(b) <= 1e-15) {
        c = (a >= 0.0) ? 1.0 : -1.0;
        s = 0.0;
        r = std::abs(a);
        return;
    }
    if (std::abs(a) <= 1e-15) {
        c = 0.0;
        s = (b >= 0.0) ? 1.0 : -1.0;
        r = std::abs(b);
        return;
    }
    r = std::hypot(a, b);
    c = a / r;
    s = b / r;
}

// Compute lower Cholesky L such that H = L L^T (row-major n x n).
inline bool cholesky_lower(const double* H, int n, std::vector<double>& L) {
    L.assign(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = H[i * n + j];
            for (int k = 0; k < j; ++k) {
                sum -= L[i * n + k] * L[j * n + k];
            }
            if (i == j) {
                if (sum <= 1e-15) return false;
                L[i * n + j] = std::sqrt(sum);
            } else {
                L[i * n + j] = sum / L[j * n + j];
            }
        }
    }
    return true;
}

// Invert lower triangular L into J = L^{-T} (upper triangular, row-major n x n)
// so that J * J^T = L^{-T} L^{-1} = H^{-1}.
inline void invert_lower_to_upper_J(const std::vector<double>& L, int n, std::vector<double>& J) {
    // First compute L_inv (lower triangular)
    std::vector<double> Linv(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        Linv[i * n + i] = 1.0 / L[i * n + i];
        for (int j = 0; j < i; ++j) {
            double sum = 0.0;
            for (int k = j; k < i; ++k) {
                sum += L[i * n + k] * Linv[k * n + j];
            }
            Linv[i * n + j] = -sum / L[i * n + i];
        }
    }
    // J = Linv^T
    J.assign(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            J[i * n + j] = Linv[j * n + i];
        }
    }
}

}  // namespace detail

inline void compute_qp_kkt_residuals(
    const double* H,
    const double* q,
    const double* G,
    const double* h,
    int n,
    int m,
    QPSolution& sol
) {
    double r_prim = 0.0;
    double r_dual = 0.0;
    double r_comp = 0.0;
    double r_stat = 0.0;

    std::vector<double> grad(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = q[i];
        for (int j = 0; j < n; ++j) s += H[i * n + j] * sol.z[j];
        grad[i] = s;
    }

    for (int r = 0; r < m; ++r) {
        double gz = 0.0;
        for (int j = 0; j < n; ++j) {
            double grj = G[r * n + j];
            gz += grj * sol.z[j];
            grad[j] += grj * sol.lam[r];
        }
        double gval = gz - h[r];  // <= 0
        if (gval > r_prim) r_prim = gval;
        if (-sol.lam[r] > r_dual) r_dual = -sol.lam[r];
        double comp = std::abs(sol.lam[r] * gval);
        if (comp > r_comp) r_comp = comp;
    }
    for (int i = 0; i < n; ++i) {
        double a = std::abs(grad[i]);
        if (a > r_stat) r_stat = a;
    }

    sol.kkt_primal = r_prim;
    sol.kkt_dual = r_dual;
    sol.kkt_stat = r_stat;
    sol.kkt_comp = r_comp;
}

// Solve min 0.5 z^T H z + q^T z  s.t.  G z <= h
// Internally transforms to standard GI form: C^T z >= d where C[:, i] = -G[i, :], d[i] = -h[i].
inline QPSolution solve_dual_active_set_qp(
    const double* H,
    const double* q,
    const double* G,
    const double* h,
    int n,
    int m,
    int max_iter = 250,
    double feas_tol = 1e-11
) {
    QPSolution sol;
    sol.z.assign(n, 0.0);
    sol.lam.assign(m, 0.0);

    std::vector<double> L, J;
    if (!detail::cholesky_lower(H, n, L)) {
        // Retry with tiny diagonal regularization if H is borderline ill-conditioned
        std::vector<double> H_reg(H, H + static_cast<size_t>(n) * n);
        for (int i = 0; i < n; ++i) H_reg[i * n + i] += 1e-9;
        if (!detail::cholesky_lower(H_reg.data(), n, L)) {
            sol.status = QPStatus::NUMERICAL_ERROR;
            return sol;
        }
    }
    detail::invert_lower_to_upper_J(L, n, J);

    // Unconstrained optimum: z = -J * (J^T * q)
    std::vector<double> tmp(n, 0.0);
    for (int j = 0; j < n; ++j) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += J[i * n + j] * q[i];
        tmp[j] = s;
    }
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += J[i * n + j] * tmp[j];
        sol.z[i] = -s;
    }

    if (m == 0) {
        sol.status = QPStatus::OPTIMAL;
        compute_qp_kkt_residuals(H, q, G, h, n, m, sol);
        return sol;
    }

    // Active set data structures (at most n linearly independent active constraints)
    std::vector<int> active;
    active.reserve(n);
    std::vector<uint8_t> is_active(m, 0);
    std::vector<double> u_act;  // dual multipliers of active constraints (size q_act)
    u_act.reserve(n + 1);
    // R is (n x n) storage, only top-left (q_act x q_act) upper-triangular is used
    std::vector<double> R(static_cast<size_t>(n) * n, 0.0);

    std::vector<double> np_vec(n, 0.0);
    std::vector<double> d_vec(n, 0.0);
    std::vector<double> dz(n, 0.0);
    std::vector<double> r_vec(n, 0.0);

    auto drop_active = [&](int l) {
        int q_act = static_cast<int>(active.size());
        int dropped_idx = active[l];
        is_active[dropped_idx] = 0;
        active.erase(active.begin() + l);
        u_act.erase(u_act.begin() + l);

        // Shift columns of R left from l+1 .. q_act-1
        for (int col = l; col < q_act - 1; ++col) {
            for (int row = 0; row <= col + 1; ++row) {
                R[row * n + col] = R[row * n + (col + 1)];
            }
        }
        for (int row = 0; row < q_act; ++row) {
            R[row * n + (q_act - 1)] = 0.0;
        }

        // Restore upper-triangularity of R via Givens rotations on rows (j, j+1)
        // and apply matching orthogonal rotation to columns (j, j+1) of J
        for (int j = l; j < q_act - 1; ++j) {
            double c, s, r_new;
            detail::compute_givens(R[j * n + j], R[(j + 1) * n + j], c, s, r_new);
            R[j * n + j] = r_new;
            R[(j + 1) * n + j] = 0.0;
            for (int col = j + 1; col < q_act - 1; ++col) {
                double a = R[j * n + col];
                double b = R[(j + 1) * n + col];
                R[j * n + col] = c * a + s * b;
                R[(j + 1) * n + col] = -s * a + c * b;
            }
            for (int row = 0; row < n; ++row) {
                double a = J[row * n + j];
                double b = J[row * n + (j + 1)];
                J[row * n + j] = c * a + s * b;
                J[row * n + (j + 1)] = -s * a + c * b;
            }
        }
    };

    const double inf = std::numeric_limits<double>::infinity();
    int total_iter = 0;

    for (int outer = 0; outer < max_iter; ++outer) {
        // Step 1: Find most violated inactive constraint (in C^T z - d >= 0, i.e., h - G z >= 0)
        int p = -1;
        double min_slack = -feas_tol;
        for (int i = 0; i < m; ++i) {
            if (is_active[i]) continue;
            double gz = 0.0;
            for (int j = 0; j < n; ++j) gz += G[i * n + j] * sol.z[j];
            double slack = h[i] - gz;  // should be >= 0
            if (slack < min_slack) {
                min_slack = slack;
                p = i;
            }
        }

        if (p < 0) {
            // All constraints satisfied -> OPTIMAL!
            sol.status = QPStatus::OPTIMAL;
            sol.iterations = total_iter;
            for (size_t k = 0; k < active.size(); ++k) {
                sol.lam[active[k]] = std::max(0.0, u_act[k]);
            }
            compute_qp_kkt_residuals(H, q, G, h, n, m, sol);
            return sol;
        }

        // n^+ = c_p = -G[p, :]
        for (int j = 0; j < n; ++j) np_vec[j] = -G[p * n + j];
        double u_plus_p = 0.0;

        bool added = false;
        for (int inner = 0; inner < max_iter; ++inner) {
            ++total_iter;
            if (total_iter > max_iter * 4) {
                sol.status = QPStatus::MAX_ITER;
                sol.iterations = total_iter;
                for (size_t k = 0; k < active.size(); ++k) {
                    sol.lam[active[k]] = std::max(0.0, u_act[k]);
                }
                compute_qp_kkt_residuals(H, q, G, h, n, m, sol);
                return sol;
            }

            int q_act = static_cast<int>(active.size());

            // d = J^T * n^+
            for (int j = 0; j < n; ++j) {
                double s = 0.0;
                for (int i = 0; i < n; ++i) s += J[i * n + j] * np_vec[i];
                d_vec[j] = s;
            }

            // Primal step direction: dz = J[:, q_act:] * d[q_act:]
            double dz_norm_sq = 0.0;
            for (int i = 0; i < n; ++i) {
                double s = 0.0;
                for (int j = q_act; j < n; ++j) s += J[i * n + j] * d_vec[j];
                dz[i] = s;
                dz_norm_sq += s * s;
            }

            // Dual step direction: R * r = d[0 : q_act]
            for (int i = q_act - 1; i >= 0; --i) {
                double s = d_vec[i];
                for (int j = i + 1; j < q_act; ++j) s -= R[i * n + j] * r_vec[j];
                double diag = R[i * n + i];
                r_vec[i] = (std::abs(diag) > 1e-14) ? (s / diag) : 0.0;
            }

            // Partial step t1 (dual feasibility limit)
            double t1 = inf;
            int l_drop = -1;
            for (int k = 0; k < q_act; ++k) {
                if (r_vec[k] > 1e-12) {
                    double ratio = u_act[k] / r_vec[k];
                    if (ratio < t1) {
                        t1 = ratio;
                        l_drop = k;
                    }
                }
            }

            // Full step t2 (primal feasibility of constraint p)
            double dz_dot_np = 0.0;
            for (int i = 0; i < n; ++i) dz_dot_np += dz[i] * np_vec[i];
            double gz_p = 0.0;
            for (int j = 0; j < n; ++j) gz_p += G[p * n + j] * sol.z[j];
            double s_p = h[p] - gz_p;  // <= 0

            double t2 = inf;
            if (dz_norm_sq > 1e-24 && dz_dot_np > 1e-14) {
                t2 = (-s_p) / dz_dot_np;
                if (t2 < 0.0) t2 = 0.0;
            }

            double t = std::min(t1, t2);
            if (!std::isfinite(t)) {
                sol.status = QPStatus::INFEASIBLE;
                sol.iterations = total_iter;
                compute_qp_kkt_residuals(H, q, G, h, n, m, sol);
                return sol;
            }

            if (!std::isfinite(t2)) {
                // Pure dual step: drop constraint l_drop without moving primal z
                for (int k = 0; k < q_act; ++k) u_act[k] -= t * r_vec[k];
                u_plus_p += t;
                drop_active(l_drop);
                continue;
            }

            // Take step in both primal and dual space
            for (int i = 0; i < n; ++i) sol.z[i] += t * dz[i];
            for (int k = 0; k < q_act; ++k) u_act[k] -= t * r_vec[k];
            u_plus_p += t;

            if (t2 <= t1) {
                // Full step achieved: add constraint p to active set!
                // Zero out d[q_act+1 .. n-1] via Givens rotations applied to J[:, q_act..]
                for (int j = n - 1; j > q_act; --j) {
                    double c, s, r_new;
                    detail::compute_givens(d_vec[j - 1], d_vec[j], c, s, r_new);
                    d_vec[j - 1] = r_new;
                    d_vec[j] = 0.0;
                    for (int row = 0; row < n; ++row) {
                        double a = J[row * n + (j - 1)];
                        double b = J[row * n + j];
                        J[row * n + (j - 1)] = c * a + s * b;
                        J[row * n + j] = -s * a + c * b;
                    }
                }
                // Append new column q_act to R
                for (int row = 0; row <= q_act; ++row) {
                    R[row * n + q_act] = d_vec[row];
                }
                active.push_back(p);
                is_active[p] = 1;
                u_act.push_back(u_plus_p);
                added = true;
                break;
            } else {
                // Partial step: drop constraint l_drop and continue trying to add p
                drop_active(l_drop);
            }
        }

        if (!added) {
            sol.status = QPStatus::MAX_ITER;
            break;
        }
    }

    sol.iterations = total_iter;
    for (size_t k = 0; k < active.size(); ++k) {
        sol.lam[active[k]] = std::max(0.0, u_act[k]);
    }
    compute_qp_kkt_residuals(H, q, G, h, n, m, sol);
    return sol;
}

}  // namespace sicnav
