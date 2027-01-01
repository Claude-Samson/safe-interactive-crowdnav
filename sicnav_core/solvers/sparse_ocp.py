"""Python bindings & multi-backend OCP interface for Long-Horizon Scaling (Deepening D).

Provides a unified LTV-OCP data container (`StagewiseOCPProblem`) and 5 apples-to-apples
solvers operating on the exact same mathematical OCP across N = 4..20+:
  1. `solve_cpp_sparse_riccati_ocp`: Native C++17 O(N) Backward/Forward Riccati-ADMM
  2. `solve_cpp_full_condensing_ocp`: Native C++17 O(N^3) Full-Condensing + Goldfarb-Idnani
  3. `solve_hpipm_ocp`: CasADi-bundled BLASFEO/HPIPM O(N) stage-wise Riccati IPM
  4. `solve_sparse_osqp_ocp`: OSQP sparse CSC ADMM
  5. `solve_sparse_clarabel_ocp`: Clarabel sparse interior-point (high-accuracy reference)
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import time
from typing import List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from sicnav_core.cpp.build import build_shared_lib

_C_DBL_PTR = ctypes.POINTER(ctypes.c_double)
_C_INT_PTR = ctypes.POINTER(ctypes.c_int)
_OCP_LIB: Optional[ctypes.CDLL] = None


def _get_ocp_lib() -> ctypes.CDLL:
    global _OCP_LIB
    if _OCP_LIB is not None:
        return _OCP_LIB
    lib_path = build_shared_lib(force=False)
    lib = ctypes.CDLL(lib_path)

    lib.sicnav_solve_sparse_riccati_ocp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR,
        _C_INT_PTR,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR,
        _C_INT_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR,
    ]
    lib.sicnav_solve_sparse_riccati_ocp.restype = ctypes.c_int

    lib.sicnav_solve_full_condensing_ocp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR,
        _C_INT_PTR,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR,
        _C_DBL_PTR, _C_DBL_PTR, _C_DBL_PTR,
    ]
    lib.sicnav_solve_full_condensing_ocp.restype = ctypes.c_int

    _OCP_LIB = lib
    return lib


@dataclass
class StagewiseOCPProblem:
    """Exact LTV-OCP specification shared identically across all 5 solvers."""

    N: int
    nx: int
    nu: int
    x_init: np.ndarray        # (nx,)
    A: np.ndarray             # (N, nx, nx)
    B: np.ndarray             # (N, nx, nu)
    d: np.ndarray             # (N, nx)
    Q: np.ndarray             # (N+1, nx, nx)
    q: np.ndarray             # (N+1, nx)
    R: np.ndarray             # (N, nu, nu)
    r: np.ndarray             # (N, nu)
    S: np.ndarray             # (N, nx, nu)
    x_min: np.ndarray         # (N+1, nx)  (use -1e20 for unbounded)
    x_max: np.ndarray         # (N+1, nx)  (use +1e20 for unbounded)
    u_min: np.ndarray         # (N, nu)
    u_max: np.ndarray         # (N, nu)
    C_list: List[np.ndarray] = field(default_factory=list)  # len N+1, each (m_k, nx)
    D_list: List[np.ndarray] = field(default_factory=list)  # len N,   each (m_k, nu)
    h_list: List[np.ndarray] = field(default_factory=list)  # len N+1, each (m_k,)

    def __post_init__(self) -> None:
        if not self.C_list:
            self.C_list = [np.zeros((0, self.nx), dtype=np.float64) for _ in range(self.N + 1)]
        if not self.D_list:
            self.D_list = [
                np.zeros((self.C_list[k].shape[0], self.nu), dtype=np.float64)
                for k in range(self.N)
            ]
        if not self.h_list:
            self.h_list = [
                np.zeros((self.C_list[k].shape[0],), dtype=np.float64)
                for k in range(self.N + 1)
            ]


@dataclass
class OCPSolveResult:
    solver_name: str
    status: str
    x: np.ndarray              # (N+1, nx)
    u: np.ndarray              # (N, nu)
    solve_time_ms: float       # pure solver wall-clock time (ms)
    total_time_ms: float       # setup + solve time (ms)
    iterations: int
    primal_residual: float
    objective: float
    kkt_dual: float = 0.0
    kkt_stat: float = 0.0
    kkt_comp: float = 0.0


def evaluate_ocp_primal_and_objective(
    prob: StagewiseOCPProblem, x: np.ndarray, u: np.ndarray
) -> Tuple[float, float]:
    """Independent ground-truth primal violation & exact quadratic objective audit."""
    N, nx, nu = prob.N, prob.nx, prob.nu
    prim = float(np.max(np.abs(x[0] - prob.x_init)))
    obj = 0.0
    for k in range(N):
        xk, uk = x[k], u[k]
        dyn_err = x[k + 1] - (prob.A[k] @ xk + prob.B[k] @ uk + prob.d[k])
        prim = max(prim, float(np.max(np.abs(dyn_err))))
        prim = max(prim, float(np.max(np.maximum(0.0, prob.x_min[k] - xk))))
        prim = max(prim, float(np.max(np.maximum(0.0, xk - prob.x_max[k]))))
        prim = max(prim, float(np.max(np.maximum(0.0, prob.u_min[k] - uk))))
        prim = max(prim, float(np.max(np.maximum(0.0, uk - prob.u_max[k]))))
        if prob.C_list[k].shape[0] > 0:
            gv = prob.C_list[k] @ xk + prob.D_list[k] @ uk
            prim = max(prim, float(np.max(np.maximum(0.0, gv - prob.h_list[k]))))
        obj += float(
            0.5 * xk @ prob.Q[k] @ xk
            + prob.q[k] @ xk
            + 0.5 * uk @ prob.R[k] @ uk
            + prob.r[k] @ uk
            + xk @ prob.S[k] @ uk
        )
    xN = x[N]
    prim = max(prim, float(np.max(np.maximum(0.0, prob.x_min[N] - xN))))
    prim = max(prim, float(np.max(np.maximum(0.0, xN - prob.x_max[N]))))
    if prob.C_list[N].shape[0] > 0:
        gv = prob.C_list[N] @ xN
        prim = max(prim, float(np.max(np.maximum(0.0, gv - prob.h_list[N]))))
    obj += float(0.5 * xN @ prob.Q[N] @ xN + prob.q[N] @ xN)
    return prim, obj


def _pack_cpp_arrays(prob: StagewiseOCPProblem):
    N, nx, nu = prob.N, prob.nx, prob.nu
    x_init = np.ascontiguousarray(prob.x_init, dtype=np.float64)
    A = np.ascontiguousarray(prob.A, dtype=np.float64)
    B = np.ascontiguousarray(prob.B, dtype=np.float64)
    d = np.ascontiguousarray(prob.d, dtype=np.float64)
    Q = np.ascontiguousarray(prob.Q, dtype=np.float64)
    q = np.ascontiguousarray(prob.q, dtype=np.float64)
    R = np.ascontiguousarray(prob.R, dtype=np.float64)
    r = np.ascontiguousarray(prob.r, dtype=np.float64)
    S = np.ascontiguousarray(prob.S, dtype=np.float64)
    x_min = np.ascontiguousarray(prob.x_min, dtype=np.float64)
    x_max = np.ascontiguousarray(prob.x_max, dtype=np.float64)
    u_min = np.ascontiguousarray(prob.u_min, dtype=np.float64)
    u_max = np.ascontiguousarray(prob.u_max, dtype=np.float64)
    m_arr = np.ascontiguousarray([c.shape[0] for c in prob.C_list], dtype=np.int32)
    C_cat = (
        np.ascontiguousarray(np.vstack([c for c in prob.C_list if c.shape[0] > 0]), dtype=np.float64)
        if int(np.sum(m_arr)) > 0
        else np.zeros((1, nx), dtype=np.float64)
    )
    D_nonempty = [prob.D_list[k] for k in range(N) if prob.C_list[k].shape[0] > 0]
    D_cat = (
        np.ascontiguousarray(np.vstack(D_nonempty), dtype=np.float64)
        if D_nonempty
        else np.zeros((1, nu), dtype=np.float64)
    )
    h_cat = (
        np.ascontiguousarray(np.concatenate([h for h in prob.h_list if h.size > 0]), dtype=np.float64)
        if int(np.sum(m_arr)) > 0
        else np.zeros((1,), dtype=np.float64)
    )
    return x_init, A, B, d, Q, q, R, r, S, x_min, x_max, u_min, u_max, m_arr, C_cat, D_cat, h_cat


def solve_cpp_sparse_riccati_ocp(
    prob: StagewiseOCPProblem,
    max_iters: int = 800,
    eps_abs: float = 1e-6,
    eps_rel: float = 1e-6,
    rho_init: float = 2.0,
    alpha: float = 1.6,
) -> OCPSolveResult:
    """Native C++17 O(N) Sparse Stage-Wise Riccati-ADMM OCP solver."""
    t_tot0 = time.perf_counter()
    lib = _get_ocp_lib()
    x_init, A, B, d, Q, q, R, r, S, x_min, x_max, u_min, u_max, m_arr, C_cat, D_cat, h_cat = (
        _pack_cpp_arrays(prob)
    )
    cfg_i = np.ascontiguousarray([max_iters, 10, 40], dtype=np.int32)
    cfg_d = np.ascontiguousarray([eps_abs, eps_rel, rho_init, alpha], dtype=np.float64)
    out_x = np.zeros((prob.N + 1, prob.nx), dtype=np.float64)
    out_u = np.zeros((prob.N, prob.nu), dtype=np.float64)
    out_stats = np.zeros((10,), dtype=np.float64)

    has_c = int(np.sum(m_arr)) > 0
    has_d = int(np.sum(m_arr[:-1])) > 0
    rc = lib.sicnav_solve_sparse_riccati_ocp(
        prob.N, prob.nx, prob.nu,
        x_init.ctypes.data_as(_C_DBL_PTR),
        A.ctypes.data_as(_C_DBL_PTR), B.ctypes.data_as(_C_DBL_PTR), d.ctypes.data_as(_C_DBL_PTR),
        Q.ctypes.data_as(_C_DBL_PTR), q.ctypes.data_as(_C_DBL_PTR),
        R.ctypes.data_as(_C_DBL_PTR), r.ctypes.data_as(_C_DBL_PTR), S.ctypes.data_as(_C_DBL_PTR),
        x_min.ctypes.data_as(_C_DBL_PTR), x_max.ctypes.data_as(_C_DBL_PTR),
        u_min.ctypes.data_as(_C_DBL_PTR), u_max.ctypes.data_as(_C_DBL_PTR),
        m_arr.ctypes.data_as(_C_INT_PTR),
        C_cat.ctypes.data_as(_C_DBL_PTR) if has_c else None,
        D_cat.ctypes.data_as(_C_DBL_PTR) if has_d else None,
        h_cat.ctypes.data_as(_C_DBL_PTR) if has_c else None,
        cfg_i.ctypes.data_as(_C_INT_PTR),
        cfg_d.ctypes.data_as(_C_DBL_PTR),
        out_x.ctypes.data_as(_C_DBL_PTR),
        out_u.ctypes.data_as(_C_DBL_PTR),
        out_stats.ctypes.data_as(_C_DBL_PTR),
    )
    t_tot_ms = (time.perf_counter() - t_tot0) * 1e3
    prim, obj = evaluate_ocp_primal_and_objective(prob, out_x, out_u)
    return OCPSolveResult(
        solver_name="Cpp-Sparse-Riccati-IPM",
        status="OPTIMAL" if rc == 0 else ("MAX_ITER" if rc == 1 else "ERROR"),
        x=out_x,
        u=out_u,
        solve_time_ms=float(out_stats[3]),
        total_time_ms=t_tot_ms,
        iterations=int(out_stats[1]),
        primal_residual=max(prim, float(out_stats[5])),
        objective=obj,
        kkt_dual=float(out_stats[6]),
        kkt_stat=float(out_stats[7]),
        kkt_comp=float(out_stats[8]),
    )


def solve_cpp_full_condensing_ocp(prob: StagewiseOCPProblem) -> OCPSolveResult:
    """Native C++17 Full-Condensing O(N^3) + Goldfarb-Idnani active-set QP solver."""
    t_tot0 = time.perf_counter()
    lib = _get_ocp_lib()
    x_init, A, B, d, Q, q, R, r, S, x_min, x_max, u_min, u_max, m_arr, C_cat, D_cat, h_cat = (
        _pack_cpp_arrays(prob)
    )
    out_x = np.zeros((prob.N + 1, prob.nx), dtype=np.float64)
    out_u = np.zeros((prob.N, prob.nu), dtype=np.float64)
    out_stats = np.zeros((10,), dtype=np.float64)

    has_c = int(np.sum(m_arr)) > 0
    has_d = int(np.sum(m_arr[:-1])) > 0
    rc = lib.sicnav_solve_full_condensing_ocp(
        prob.N, prob.nx, prob.nu,
        x_init.ctypes.data_as(_C_DBL_PTR),
        A.ctypes.data_as(_C_DBL_PTR), B.ctypes.data_as(_C_DBL_PTR), d.ctypes.data_as(_C_DBL_PTR),
        Q.ctypes.data_as(_C_DBL_PTR), q.ctypes.data_as(_C_DBL_PTR),
        R.ctypes.data_as(_C_DBL_PTR), r.ctypes.data_as(_C_DBL_PTR), S.ctypes.data_as(_C_DBL_PTR),
        x_min.ctypes.data_as(_C_DBL_PTR), x_max.ctypes.data_as(_C_DBL_PTR),
        u_min.ctypes.data_as(_C_DBL_PTR), u_max.ctypes.data_as(_C_DBL_PTR),
        m_arr.ctypes.data_as(_C_INT_PTR),
        C_cat.ctypes.data_as(_C_DBL_PTR) if has_c else None,
        D_cat.ctypes.data_as(_C_DBL_PTR) if has_d else None,
        h_cat.ctypes.data_as(_C_DBL_PTR) if has_c else None,
        out_x.ctypes.data_as(_C_DBL_PTR),
        out_u.ctypes.data_as(_C_DBL_PTR),
        out_stats.ctypes.data_as(_C_DBL_PTR),
    )
    t_tot_ms = (time.perf_counter() - t_tot0) * 1e3
    prim, obj = evaluate_ocp_primal_and_objective(prob, out_x, out_u)
    return OCPSolveResult(
        solver_name="Cpp-FullCondensing-GI",
        status="OPTIMAL" if rc == 0 else f"STATUS_{rc}",
        x=out_x,
        u=out_u,
        solve_time_ms=float(out_stats[3]),
        total_time_ms=t_tot_ms,
        iterations=int(out_stats[1]),
        primal_residual=max(prim, float(out_stats[5])),
        objective=obj,
        kkt_dual=float(out_stats[6]),
        kkt_stat=float(out_stats[7]),
        kkt_comp=float(out_stats[8]),
    )


def _assemble_sparse_qp(prob: StagewiseOCPProblem):
    """Assemble sparse decision vector z = [x_0, u_0, x_1, u_1, ..., x_{N-1}, u_{N-1}, x_N]."""
    N, nx, nu = prob.N, prob.nx, prob.nu
    n_var = (N + 1) * nx + N * nu

    def x_off(k: int) -> int:
        return k * (nx + nu)

    def u_off(k: int) -> int:
        return k * (nx + nu) + nx

    # Sparse Hessian P (symmetric) and linear cost g
    P_rows, P_cols, P_vals = [], [], []
    g = np.zeros(n_var, dtype=np.float64)
    lb = np.full(n_var, -1e20, dtype=np.float64)
    ub = np.full(n_var, 1e20, dtype=np.float64)

    for k in range(N + 1):
        xo = x_off(k)
        g[xo : xo + nx] = prob.q[k]
        if k == 0:
            lb[xo : xo + nx] = prob.x_init
            ub[xo : xo + nx] = prob.x_init
        else:
            lb[xo : xo + nx] = prob.x_min[k]
            ub[xo : xo + nx] = prob.x_max[k]
        Qk = prob.Q[k]
        for i in range(nx):
            for j in range(nx):
                if i == j or Qk[i, j] != 0.0:
                    P_rows.append(xo + i)
                    P_cols.append(xo + j)
                    P_vals.append(float(Qk[i, j]))
        if k < N:
            uo = u_off(k)
            g[uo : uo + nu] = prob.r[k]
            lb[uo : uo + nu] = prob.u_min[k]
            ub[uo : uo + nu] = prob.u_max[k]
            Rk = prob.R[k]
            for i in range(nu):
                for j in range(nu):
                    if i == j or Rk[i, j] != 0.0:
                        P_rows.append(uo + i)
                        P_cols.append(uo + j)
                        P_vals.append(float(Rk[i, j]))
            Sk = prob.S[k]
            for i in range(nx):
                for j in range(nu):
                    if Sk[i, j] != 0.0:
                        P_rows.append(xo + i)
                        P_cols.append(uo + j)
                        P_vals.append(float(Sk[i, j]))
                        P_rows.append(uo + j)
                        P_cols.append(xo + i)
                        P_vals.append(float(Sk[i, j]))

    P_csc = sp.csc_matrix((P_vals, (P_rows, P_cols)), shape=(n_var, n_var))

    # Linear constraints: equalities (dynamics) followed by stage inequalities
    A_rows, A_cols, A_vals = [], [], []
    lba_list: List[float] = []
    uba_list: List[float] = []
    row_i = 0

    # Dynamics: A_k x_k + B_k u_k - x_{k+1} = -d_k
    for k in range(N):
        xo, uo, xno = x_off(k), u_off(k), x_off(k + 1)
        Ak, Bk, dk = prob.A[k], prob.B[k], prob.d[k]
        for i in range(nx):
            for j in range(nx):
                if Ak[i, j] != 0.0:
                    A_rows.append(row_i)
                    A_cols.append(xo + j)
                    A_vals.append(float(Ak[i, j]))
            for j in range(nu):
                if Bk[i, j] != 0.0:
                    A_rows.append(row_i)
                    A_cols.append(uo + j)
                    A_vals.append(float(Bk[i, j]))
            A_rows.append(row_i)
            A_cols.append(xno + i)
            A_vals.append(-1.0)
            lba_list.append(float(-dk[i]))
            uba_list.append(float(-dk[i]))
            row_i += 1

    # Stage general inequalities: C_k x_k + D_k u_k <= h_k
    for k in range(N + 1):
        mk = prob.C_list[k].shape[0]
        if mk == 0:
            continue
        xo = x_off(k)
        Ck = prob.C_list[k]
        hk = prob.h_list[k]
        Dk = prob.D_list[k] if k < N else None
        uo = u_off(k) if k < N else 0
        for r_idx in range(mk):
            for j in range(nx):
                if Ck[r_idx, j] != 0.0:
                    A_rows.append(row_i)
                    A_cols.append(xo + j)
                    A_vals.append(float(Ck[r_idx, j]))
            if Dk is not None:
                for j in range(nu):
                    if Dk[r_idx, j] != 0.0:
                        A_rows.append(row_i)
                        A_cols.append(uo + j)
                        A_vals.append(float(Dk[r_idx, j]))
            lba_list.append(-1e20)
            uba_list.append(float(hk[r_idx]))
            row_i += 1

    A_csc = sp.csc_matrix((A_vals, (A_rows, A_cols)), shape=(row_i, n_var))
    lba = np.array(lba_list, dtype=np.float64)
    uba = np.array(uba_list, dtype=np.float64)
    return P_csc, g, lb, ub, A_csc, lba, uba


def _unpack_z(prob: StagewiseOCPProblem, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    N, nx, nu = prob.N, prob.nx, prob.nu
    x = np.zeros((N + 1, nx), dtype=np.float64)
    u = np.zeros((N, nu), dtype=np.float64)
    for k in range(N + 1):
        xo = k * (nx + nu)
        x[k] = z[xo : xo + nx]
        if k < N:
            u[k] = z[xo + nx : xo + nx + nu]
    return x, u


def solve_sparse_osqp_ocp(prob: StagewiseOCPProblem) -> OCPSolveResult:
    """Sparse CSC OSQP ADMM solver on the identical LTV-OCP."""
    import osqp

    t_tot0 = time.perf_counter()
    P_csc, g, lb, ub, A_csc, lba, uba = _assemble_sparse_qp(prob)
    n_var = len(g)
    A_full = sp.vstack([A_csc, sp.eye(n_var, format="csc")], format="csc")
    l_full = np.concatenate([lba, lb])
    u_full = np.concatenate([uba, ub])

    solver = osqp.OSQP()
    solver.setup(
        P=sp.triu(P_csc, format="csc"),
        q=g,
        A=A_full,
        l=l_full,
        u=u_full,
        eps_abs=1e-6,
        eps_rel=1e-6,
        polishing=True,
        verbose=False,
    )
    t_s0 = time.perf_counter()
    res = solver.solve()
    solve_ms = (time.perf_counter() - t_s0) * 1e3
    tot_ms = (time.perf_counter() - t_tot0) * 1e3

    x, u = _unpack_z(prob, np.asarray(res.x, dtype=np.float64))
    prim, obj = evaluate_ocp_primal_and_objective(prob, x, u)
    return OCPSolveResult(
        solver_name="Sparse-OSQP",
        status=str(res.info.status),
        x=x,
        u=u,
        solve_time_ms=solve_ms,
        total_time_ms=tot_ms,
        iterations=int(res.info.iter),
        primal_residual=prim,
        objective=obj,
    )


def solve_sparse_clarabel_ocp(prob: StagewiseOCPProblem) -> OCPSolveResult:
    """Sparse Clarabel interior-point solver (high-accuracy ground-truth reference)."""
    import clarabel

    t_tot0 = time.perf_counter()
    P_csc, g, lb, ub, A_csc, lba, uba = _assemble_sparse_qp(prob)
    n_var = len(g)
    n_eq = prob.N * prob.nx

    # Equalities: A_eq z = lba[:n_eq]  <=> A_eq z + s = b_eq, s in ZeroCone
    A_eq = A_csc[:n_eq, :]
    b_eq = lba[:n_eq]

    # Inequalities: G z <= h <=> G z + s = h, s in NonnegativeCone
    G_blocks = []
    h_blocks = []
    if A_csc.shape[0] > n_eq:
        G_blocks.append(A_csc[n_eq:, :])
        h_blocks.append(uba[n_eq:])

    # Finite variable bounds
    INF_T = 1e15
    eq_var_idx = np.where(np.abs(ub - lb) < 1e-12)[0]
    if eq_var_idx.size > 0:
        E_var = sp.csc_matrix(
            (np.ones(eq_var_idx.size), (np.arange(eq_var_idx.size), eq_var_idx)),
            shape=(eq_var_idx.size, n_var),
        )
        A_eq = sp.vstack([A_eq, E_var], format="csc")
        b_eq = np.concatenate([b_eq, lb[eq_var_idx]])

    ub_idx = np.where((ub < INF_T) & (np.abs(ub - lb) >= 1e-12))[0]
    if ub_idx.size > 0:
        G_blocks.append(
            sp.csc_matrix(
                (np.ones(ub_idx.size), (np.arange(ub_idx.size), ub_idx)),
                shape=(ub_idx.size, n_var),
            )
        )
        h_blocks.append(ub[ub_idx])

    lb_idx = np.where((lb > -INF_T) & (np.abs(ub - lb) >= 1e-12))[0]
    if lb_idx.size > 0:
        G_blocks.append(
            sp.csc_matrix(
                (-np.ones(lb_idx.size), (np.arange(lb_idx.size), lb_idx)),
                shape=(lb_idx.size, n_var),
            )
        )
        h_blocks.append(-lb[lb_idx])

    G_ineq = sp.vstack(G_blocks, format="csc") if G_blocks else sp.csc_matrix((0, n_var))
    h_ineq = np.concatenate(h_blocks) if h_blocks else np.zeros(0, dtype=np.float64)

    A_cl = sp.vstack([A_eq, G_ineq], format="csc")
    b_cl = np.concatenate([b_eq, h_ineq])
    cones = [clarabel.ZeroConeT(A_eq.shape[0])]
    if G_ineq.shape[0] > 0:
        cones.append(clarabel.NonnegativeConeT(G_ineq.shape[0]))

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-9
    settings.tol_gap_rel = 1e-9
    settings.tol_feas = 1e-9
    solver = clarabel.DefaultSolver(sp.triu(P_csc, format="csc"), g, A_cl, b_cl, cones, settings)

    t_s0 = time.perf_counter()
    res = solver.solve()
    solve_ms = (time.perf_counter() - t_s0) * 1e3
    tot_ms = (time.perf_counter() - t_tot0) * 1e3

    x, u = _unpack_z(prob, np.asarray(res.x, dtype=np.float64))
    prim, obj = evaluate_ocp_primal_and_objective(prob, x, u)
    return OCPSolveResult(
        solver_name="Sparse-Clarabel",
        status=str(res.status),
        x=x,
        u=u,
        solve_time_ms=solve_ms,
        total_time_ms=tot_ms,
        iterations=int(res.iterations),
        primal_residual=prim,
        objective=obj,
    )


def _assemble_hpipm_interleaved_a(prob: StagewiseOCPProblem):
    """Assemble stage-interleaved A matrix [gap_0, lincon_0, gap_1, lincon_1, ..., lincon_N] for CasADi HPIPM."""
    N, nx, nu = prob.N, prob.nx, prob.nu
    n_var = (N + 1) * nx + N * nu

    def x_off(k: int) -> int:
        return k * (nx + nu)

    def u_off(k: int) -> int:
        return k * (nx + nu) + nx

    A_rows, A_cols, A_vals = [], [], []
    lba_list: List[float] = []
    uba_list: List[float] = []
    row_i = 0

    for k in range(N + 1):
        xo = x_off(k)
        # 1. Stage dynamics gap_k: A_k x_k + B_k u_k - x_{k+1} = -d_k (for k < N)
        if k < N:
            uo = u_off(k)
            xno = x_off(k + 1)
            Ak, Bk, dk = prob.A[k], prob.B[k], prob.d[k]
            for i in range(nx):
                # Include dense A_k, B_k stage blocks so CasADi HPIPM sparsity is 100% seed-invariant
                for j in range(nx):
                    A_rows.append(row_i)
                    A_cols.append(xo + j)
                    A_vals.append(float(Ak[i, j]))
                for j in range(nu):
                    A_rows.append(row_i)
                    A_cols.append(uo + j)
                    A_vals.append(float(Bk[i, j]))
                A_rows.append(row_i)
                A_cols.append(xno + i)
                A_vals.append(-1.0)
                lba_list.append(float(-dk[i]))
                uba_list.append(float(-dk[i]))
                row_i += 1

        # 2. Stage general linear inequalities lincon_k: C_k x_k + D_k u_k <= h_k
        mk = prob.C_list[k].shape[0]
        if mk > 0:
            Ck = prob.C_list[k]
            hk = prob.h_list[k]
            Dk = prob.D_list[k] if k < N else None
            uo = u_off(k) if k < N else 0
            for r_idx in range(mk):
                for j in range(nx):
                    if Ck[r_idx, j] != 0.0:
                        A_rows.append(row_i)
                        A_cols.append(xo + j)
                        A_vals.append(float(Ck[r_idx, j]))
                if Dk is not None:
                    for j in range(nu):
                        if Dk[r_idx, j] != 0.0:
                            A_rows.append(row_i)
                            A_cols.append(uo + j)
                            A_vals.append(float(Dk[r_idx, j]))
                lba_list.append(-1e9)
                uba_list.append(float(hk[r_idx]))
                row_i += 1

    A_csc = sp.csc_matrix((A_vals, (A_rows, A_cols)), shape=(row_i, n_var))
    return A_csc, np.array(lba_list, dtype=np.float64), np.array(uba_list, dtype=np.float64)


def build_hpipm_ocp_solver(prob: StagewiseOCPProblem):
    """Build reusable CasADi-HPIPM O(N) stage-wise Riccati IPM solver for the OCP sparsity."""
    import casadi as cs

    N, nx, nu = prob.N, prob.nx, prob.nu
    P_csc, _, _, _, _, _, _ = _assemble_sparse_qp(prob)
    A_csc, _, _ = _assemble_hpipm_interleaved_a(prob)
    ng_list = [int(c.shape[0]) for c in prob.C_list]
    H_sp = cs.DM(P_csc).sparsity()
    A_sp = cs.DM(A_csc).sparsity()

    opts = {
        "N": N,
        "nx": [nx] * (N + 1),
        "nu": [nu] * N + [0],
        "ng": ng_list,
        "inf": 1e8,
        "print_time": False,
        "error_on_fail": False,
    }
    return cs.conic("hpipm_ocp", "hpipm", {"h": H_sp, "a": A_sp}, opts)


def solve_hpipm_ocp(prob: StagewiseOCPProblem, prebuilt_solver=None) -> OCPSolveResult:
    """CasADi-bundled BLASFEO/HPIPM O(N) stage-wise Riccati IPM solver."""
    import casadi as cs

    t_tot0 = time.perf_counter()
    P_csc, g, lb, ub, _, _, _ = _assemble_sparse_qp(prob)
    A_csc, lba, uba = _assemble_hpipm_interleaved_a(prob)
    solver = prebuilt_solver if prebuilt_solver is not None else build_hpipm_ocp_solver(prob)

    # Clamp +/-1e20 to +/-1e9 cleanly above CasADi HPIPM's inf=1e8 threshold
    lb_h = np.clip(lb, -1e9, 1e9)
    ub_h = np.clip(ub, -1e9, 1e9)
    h_dm = cs.DM(P_csc)
    a_dm = cs.DM(A_csc)
    t_s0 = time.perf_counter()
    res = solver(h=h_dm, g=g, a=a_dm, lbx=lb_h, ubx=ub_h, lba=lba, uba=uba)
    solve_ms = (time.perf_counter() - t_s0) * 1e3
    tot_ms = (time.perf_counter() - t_tot0) * 1e3

    z = np.asarray(res["x"], dtype=np.float64).ravel()
    x, u = _unpack_z(prob, z)
    prim, obj = evaluate_ocp_primal_and_objective(prob, x, u)
    stats = solver.stats()
    raw_st = str(stats.get("return_status", "FAIL"))
    if stats.get("success", False):
        hpipm_status = "OPTIMAL"
    elif raw_st == "1" and prim < 1e-8:
        hpipm_status = "MAX_ITER_FEASIBLE"
    else:
        hpipm_status = raw_st
    return OCPSolveResult(
        solver_name="HPIPM-OCP",
        status=hpipm_status,
        x=x,
        u=u,
        solve_time_ms=solve_ms,
        total_time_ms=tot_ms,
        iterations=int(stats.get("iter_count", 0)),
        primal_residual=prim,
        objective=obj,
    )
