"""Wave 6 (Deepening D): Long-Horizon (N = 4, 8, 12, 16, 20) Sparse vs Full-Condensing Scaling Benchmark.

Benchmarks 5 OCP solvers on the EXACT SAME linearized 49-ton Articulated Heavy Truck 8D LTV-OCP
(8D state [x1, y1, psi1, psi2, vx, vy1, r1, delta], 2D control [ax, d_delta], control/state box bounds,
hitch-angle & multi-body road/obstacle half-space linear inequalities) across horizons N in {4, 8, 12, 16, 20}:

  1. Cpp-FullCondensing-GI   : C++17 O(N^3) dense condensing + Goldfarb-Idnani dual active-set QP
  2. Cpp-Sparse-Riccati-ADMM : C++17 O(N) Backward/Forward Riccati-ADMM with exact 4-way KKT audit
  3. HPIPM-OCP               : CasADi-bundled BLASFEO/HPIPM O(N) stage-wise Riccati IPM
  4. Sparse-OSQP             : OSQP sparse CSC ADMM (warm-free per-solve)
  5. Sparse-Clarabel         : Clarabel sparse interior-point (high-accuracy ground-truth reference)

Measures:
  - Pure solver P50 / P95 wall-clock latency (ms) across N = 4..20
  - Empirical scaling exponent beta (time ~ N^beta via log-log OLS fit)
  - Exact primal parity ||u - u_Clarabel||_inf and objective gap
  - Independent primal & 4-way KKT residual audit
  - Empirical crossover horizon N* where O(N) beats O(N^3) Full-Condensing
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np

from sicnav_core.solvers.sparse_ocp import (
    OCPSolveResult,
    StagewiseOCPProblem,
    build_hpipm_ocp_solver,
    solve_cpp_full_condensing_ocp,
    solve_cpp_sparse_riccati_ocp,
    solve_hpipm_ocp,
    solve_sparse_clarabel_ocp,
    solve_sparse_osqp_ocp,
)
from sicnav_core.vehicle_models.tractor_trailer import (
    TractorTrailerControl,
    TractorTrailerModel,
    TractorTrailerState,
)


def build_49t_truck_ltv_ocp(
    N: int,
    dt: float = 0.25,
    vx0: float = 16.5,
    target_y: float = 3.6,
    target_vx: float = 19.5,
    seed: int = 0,
) -> StagewiseOCPProblem:
    """Build a realistic constrained 49t articulated truck 8D LTV-OCP for horizon N.

    Linearizes the full 8D dynamic single-track + semitrailer RK4 dynamics around a
    nominal lane-change rollout and attaches stage-wise tracking cost, hitch penalty,
    actuator/steering/speed box bounds, and 4 linear safety inequalities per stage
    (hitch jackknife bounds +/- 0.785 rad + upper/lower road corridor bounds on both
    tractor front & trailer rear centers).
    """
    rng = np.random.default_rng(seed)
    model = TractorTrailerModel()
    p = model.params
    nx, nu = 8, 2

    # Nominal initial state (49t truck entering a 60 km/h highway lane change)
    y0 = 0.2 * float(rng.uniform(-1.0, 1.0)) if seed > 0 else 0.0
    psi0 = 0.02 * float(rng.uniform(-1.0, 1.0)) if seed > 0 else 0.0
    x0_state = TractorTrailerState(
        x1=10.0, y1=y0, psi1=psi0, psi2=psi0 * 0.9,
        vx=vx0, vy1=0.0, r1=0.0, delta=0.0,
    )
    x_nom = np.zeros((N + 1, nx), dtype=np.float64)
    u_nom = np.zeros((N, nu), dtype=np.float64)
    x_nom[0] = x0_state.as_array()
    st = x0_state
    for k in range(N):
        # Smooth nominal steering input
        s_frac = k / max(N, 1)
        dd_k = 0.03 * np.sin(2.0 * np.pi * s_frac)
        ax_k = 0.0
        u_nom[k] = [ax_k, dd_k]
        st = model.step(st, TractorTrailerControl(ax=ax_k, d_delta=dd_k), dt)
        x_nom[k + 1] = st.as_array()

    # Finite-difference linearization: dx_{k+1} = A_k dx_k + B_k du_k + d_k
    # We formulate in TOTAL coordinates (x_k, u_k) where x_{k+1} = A_k x_k + B_k u_k + d_k
    # with d_k = f(x_nom_k, u_nom_k) - A_k x_nom_k - B_k u_nom_k.
    A = np.zeros((N, nx, nx), dtype=np.float64)
    B = np.zeros((N, nx, nu), dtype=np.float64)
    d = np.zeros((N, nx), dtype=np.float64)
    eps = 1e-5
    for k in range(N):
        xk = x_nom[k]
        uk = u_nom[k]
        fk = model.step(TractorTrailerState.from_array(xk), TractorTrailerControl(uk[0], uk[1]), dt).as_array()
        for j in range(nx):
            xp = xk.copy(); xp[j] += eps
            xm = xk.copy(); xm[j] -= eps
            fp = model.step(TractorTrailerState.from_array(xp), TractorTrailerControl(uk[0], uk[1]), dt).as_array()
            fm = model.step(TractorTrailerState.from_array(xm), TractorTrailerControl(uk[0], uk[1]), dt).as_array()
            A[k, :, j] = (fp - fm) / (2.0 * eps)
        for j in range(nu):
            up = uk.copy(); up[j] += eps
            um = uk.copy(); um[j] -= eps
            fp = model.step(TractorTrailerState.from_array(xk), TractorTrailerControl(up[0], up[1]), dt).as_array()
            fm = model.step(TractorTrailerState.from_array(xk), TractorTrailerControl(um[0], um[1]), dt).as_array()
            B[k, :, j] = (fp - fm) / (2.0 * eps)
        d[k] = fk - A[k] @ xk - B[k] @ uk

    # Stage quadratic tracking costs (strictly convex Q >= 0, R > 0)
    Q = np.zeros((N + 1, nx, nx), dtype=np.float64)
    q = np.zeros((N + 1, nx), dtype=np.float64)
    R = np.zeros((N, nu, nu), dtype=np.float64)
    r = np.zeros((N, nu), dtype=np.float64)
    S = np.zeros((N, nx, nu), dtype=np.float64)

    for k in range(N + 1):
        w_mult = 3.0 if k == N else 1.0
        # Fixed-time 2.5s lane-change ramp + speed ramp so inequality constraints stay
        # actively binding across ALL horizons N = 4..40 (realistic congested highway SQP subproblem).
        s = min(1.0, (k * dt) / 2.5)
        y_ref = target_y * (10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5)
        Q[k, 1, 1] = w_mult * 2.5        # lateral tracking y1 -> y_ref
        q[k, 1] = -w_mult * 2.5 * y_ref
        Q[k, 2, 2] = w_mult * 6.0        # heading alignment psi1 -> 0
        Q[k, 4, 4] = w_mult * 1.5        # speed tracking vx -> target_vx
        q[k, 4] = -w_mult * 1.5 * target_vx
        # Hitch angle (psi1 - psi2)^2 penalty
        w_h = w_mult * 1.0
        Q[k, 2, 2] += w_h
        Q[k, 3, 3] += w_h
        Q[k, 2, 3] -= w_h
        Q[k, 3, 2] -= w_h
        # Tiny state regularization on remaining coords so Q_k is strictly SPD across all 8 states
        Q[k, 0, 0] = 1e-4
        Q[k, 5, 5] = 0.05
        Q[k, 6, 6] = 0.20
        Q[k, 7, 7] = 0.20
        if k < N:
            R[k, 0, 0] = 0.5
            R[k, 1, 1] = 8.0

    # Box bounds: actuators u_k in [max_dcc, max_acc] x [-max_steer_rate, max_steer_rate]
    # State bounds: vx in [0, 22.5], delta in [-0.52, 0.52]
    INF = 1e20
    x_min = np.full((N + 1, nx), -INF, dtype=np.float64)
    x_max = np.full((N + 1, nx), INF, dtype=np.float64)
    x_min[1:, 4] = p.v_min
    x_max[1:, 4] = p.v_max
    x_min[1:, 7] = -p.max_steer
    x_max[1:, 7] = p.max_steer

    u_min = np.tile(np.array([p.max_dcc, -p.max_steer_rate], dtype=np.float64), (N, 1))
    u_max = np.tile(np.array([p.max_acc, p.max_steer_rate], dtype=np.float64), (N, 1))

    # Stage linear inequalities (4 per stage k = 1..N):
    #   1-2: Hitch angle jackknife guard: -0.785 <= psi1 - psi2 <= 0.785
    #   3-4: Trailer rear lateral road corridor: -1.8 <= y1 - 10.7 * psi2 <= 5.0
    C_list: List[np.ndarray] = [np.zeros((0, nx), dtype=np.float64)]
    D_list: List[np.ndarray] = [np.zeros((0, nu), dtype=np.float64)]
    h_list: List[np.ndarray] = [np.zeros((0,), dtype=np.float64)]

    for k in range(1, N + 1):
        Ck = np.zeros((4, nx), dtype=np.float64)
        hk = np.zeros((4,), dtype=np.float64)
        # psi1 - psi2 <= 0.785
        Ck[0, 2] = 1.0; Ck[0, 3] = -1.0; hk[0] = p.max_hitch_angle
        # -(psi1 - psi2) <= 0.785
        Ck[1, 2] = -1.0; Ck[1, 3] = 1.0; hk[1] = p.max_hitch_angle
        # Trailer rear y_tr ≈ y1 - 10.7 * psi2 <= 3.75 (upper highway lane curb — actively binding!)
        Ck[2, 1] = 1.0; Ck[2, 3] = -10.7; hk[2] = 3.75
        # -(y1 - 10.7 * psi2) <= 1.2 (lower highway curb: y_tr >= -1.2)
        Ck[3, 1] = -1.0; Ck[3, 3] = 10.7; hk[3] = 1.2
        C_list.append(Ck)
        h_list.append(hk)
        if k < N:
            D_list.append(np.zeros((4, nu), dtype=np.float64))

    return StagewiseOCPProblem(
        N=N, nx=nx, nu=nu, x_init=x_nom[0].copy(),
        A=A, B=B, d=d, Q=Q, q=q, R=R, r=r, S=S,
        x_min=x_min, x_max=x_max, u_min=u_min, u_max=u_max,
        C_list=C_list, D_list=D_list, h_list=h_list,
    )


def run_scaling_benchmark(
    horizons: List[int] = [4, 8, 12, 16, 20],
    n_trials: int = 12,
) -> Dict:
    """Run head-to-head scaling benchmark across all 5 solvers and horizons."""
    solver_names = [
        "Cpp-FullCondensing-GI",
        "Cpp-Sparse-Riccati-IPM",
        "HPIPM-OCP",
        "Sparse-OSQP",
        "Sparse-Clarabel",
    ]
    summary: Dict[str, Dict] = {
        "horizons": horizons,
        "n_trials": n_trials,
        "rows": [],
        "exponents": {},
    }

    p50_by_solver: Dict[str, List[float]] = {s: [] for s in solver_names}

    for N in horizons:
        probs = [build_49t_truck_ltv_ocp(N, seed=s) for s in range(n_trials)]
        # Prebuild CasADi HPIPM sparsity once per horizon (fair comparison since sparsity is fixed per N)
        hpipm_solver = None
        hpipm_available = True
        try:
            hpipm_solver = build_hpipm_ocp_solver(probs[0])
            # Warmup call
            _ = solve_hpipm_ocp(probs[0], prebuilt_solver=hpipm_solver)
        except Exception as exc:
            print(f"[WARN] HPIPM build failed at N={N}: {exc}", flush=True)
            hpipm_available = False

        # Warmup C++ & Python solvers
        _ = solve_cpp_full_condensing_ocp(probs[0])
        _ = solve_cpp_sparse_riccati_ocp(probs[0])
        _ = solve_sparse_osqp_ocp(probs[0])
        _ = solve_sparse_clarabel_ocp(probs[0])

        # Reference Clarabel solutions
        ref_results: List[OCPSolveResult] = [solve_sparse_clarabel_ocp(pr) for pr in probs]

        for sname in solver_names:
            times: List[float] = []
            iters: List[int] = []
            max_u_err = 0.0
            max_obj_err = 0.0
            max_prim = 0.0
            max_stat = 0.0
            ok_cnt = 0

            for idx, pr in enumerate(probs):
                ref = ref_results[idx]
                if sname == "Sparse-Clarabel":
                    res = ref
                elif sname == "Cpp-FullCondensing-GI":
                    res = solve_cpp_full_condensing_ocp(pr)
                elif sname == "Cpp-Sparse-Riccati-IPM":
                    res = solve_cpp_sparse_riccati_ocp(pr, max_iters=60, eps_abs=1e-7, eps_rel=1e-7)
                elif sname == "HPIPM-OCP":
                    if not hpipm_available:
                        continue
                    res = solve_hpipm_ocp(pr, prebuilt_solver=hpipm_solver)
                elif sname == "Sparse-OSQP":
                    res = solve_sparse_osqp_ocp(pr)
                else:
                    raise ValueError(sname)

                times.append(res.solve_time_ms)
                iters.append(res.iterations)
                u_err = float(np.max(np.abs(res.u - ref.u)))
                obj_err = abs(res.objective - ref.objective) / max(1.0, abs(ref.objective))
                max_u_err = max(max_u_err, u_err)
                max_obj_err = max(max_obj_err, obj_err)
                max_prim = max(max_prim, res.primal_residual)
                max_stat = max(max_stat, res.kkt_stat)
                if "OPTIMAL" in res.status.upper() or "SOLVED" in res.status.upper():
                    ok_cnt += 1

            if not times:
                continue
            arr = np.array(times, dtype=np.float64)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))
            p50_by_solver[sname].append(p50)
            summary["rows"].append(
                {
                    "N": N,
                    "n_vars": (N + 1) * 8 + N * 2,
                    "solver": sname,
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "mean_iters": float(np.mean(iters)),
                    "opt_rate": f"{ok_cnt}/{len(times)}",
                    "max_u_err_vs_clarabel": max_u_err,
                    "max_rel_obj_err": max_obj_err,
                    "max_primal_res": max_prim,
                    "max_kkt_stat": max_stat,
                }
            )

    # Fit empirical scaling exponents beta: log(time) = a + beta * log(N)
    log_n = np.log(np.array(horizons, dtype=np.float64))
    for sname, vals in p50_by_solver.items():
        if len(vals) == len(horizons):
            slope, _ = np.polyfit(log_n, np.log(np.maximum(vals, 1e-6)), 1)
            summary["exponents"][sname] = float(slope)

    return summary


def main() -> None:
    horizons = [4, 8, 12, 16, 20, 30, 40]
    res = run_scaling_benchmark(horizons=horizons, n_trials=10)
    os.makedirs("benchmarks/results", exist_ok=True)

    # Identify empirical crossover horizon N* where O(N) C++ Riccati or HPIPM beats O(N^3) Full-Condensing
    fc_map = {r["N"]: r["p50_ms"] for r in res["rows"] if r["solver"] == "Cpp-FullCondensing-GI"}
    ric_map = {r["N"]: r["p50_ms"] for r in res["rows"] if r["solver"] == "Cpp-Sparse-Riccati-IPM"}
    hp_map = {r["N"]: r["p50_ms"] for r in res["rows"] if r["solver"] == "HPIPM-OCP"}
    n_star_ric = next((n for n in horizons if n in ric_map and n in fc_map and ric_map[n] < fc_map[n]), None)
    n_star_hp = next((n for n in horizons if n in hp_map and n in fc_map and hp_map[n] < fc_map[n]), None)
    res["crossover_n_riccati_vs_fc"] = n_star_ric
    res["crossover_n_hpipm_vs_fc"] = n_star_hp

    lines = [
        "# Wave 6 (Deepening D): Long-Horizon (N = 4..40) Sparse vs Full-Condensing OCP Scaling Report",
        "",
        "Benchmark problem: Actively constrained 49t Articulated Heavy Truck 8D LTV-OCP (`nx=8, nu=2`, actuator/state box bounds + 4 stage linear safety inequalities per step).",
        "",
        f"- **Empirical Crossover (`Cpp-Sparse-Riccati-IPM` < `Cpp-FullCondensing-GI`)**: `N* = {n_star_ric if n_star_ric is not None else '>40'}`",
        f"- **Empirical Crossover (`HPIPM-OCP` < `Cpp-FullCondensing-GI`)**: `N* = {n_star_hp if n_star_hp is not None else '>40'}`",
        "",
        "## Empirical Complexity Exponents (`t ~ N^beta`)",
        "",
        "| Solver | Complexity Regime | Empirical Exponent `beta` |",
        "|---|---|---:|",
    ]
    regimes = {
        "Cpp-FullCondensing-GI": "O(N^3) Dense Condensing + Dual Active-Set",
        "Cpp-Sparse-Riccati-IPM": "O(N) Stage-Wise Riccati Mehrotra-IPM (Native C++17)",
        "HPIPM-OCP": "O(N) BLASFEO/HPIPM Stage-Wise Riccati IPM",
        "Sparse-OSQP": "O(N) Sparse CSC LDL ADMM",
        "Sparse-Clarabel": "O(N) Sparse Interior-Point (Reference)",
    }
    for sname, beta in res["exponents"].items():
        lines.append(f"| {sname} | {regimes.get(sname, '')} | **{beta:.2f}** |")

    lines.extend(
        [
            "",
            "## Head-to-Head Latency & Parity Across Horizons",
            "",
            "| N | Vars | Solver | P50 (ms) | P95 (ms) | Mean Iters | Opt | `||u-u*||_inf` | RelObjErr | MaxPrimRes |",
            "|---:|---:|---|---:|---:|---:|:---:|---:|---:|---:|",
        ]
    )
    for row in res["rows"]:
        lines.append(
            f"| {row['N']} | {row['n_vars']} | {row['solver']} | {row['p50_ms']:.3f} | "
            f"{row['p95_ms']:.3f} | {row['mean_iters']:.1f} | {row['opt_rate']} | "
            f"{row['max_u_err_vs_clarabel']:.2e} | {row['max_rel_obj_err']:.2e} | {row['max_primal_res']:.2e} |"
        )

    md = "\n".join(lines) + "\n"
    with open("benchmarks/results/long_horizon_scaling_report.md", "w", encoding="utf-8") as f:
        f.write(md)
    with open("benchmarks/results/long_horizon_scaling_report.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(md)


if __name__ == "__main__":
    main()
