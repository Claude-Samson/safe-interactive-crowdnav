"""Tests for Wave 6 (Deepening D): C++17 O(N) Sparse Riccati-IPM, HPIPM & Full-Condensing Parity."""

from __future__ import annotations

import numpy as np

from benchmarks.long_horizon_scaling_benchmark import build_49t_truck_ltv_ocp
from sicnav_core.solvers.sparse_ocp import (
    build_hpipm_ocp_solver,
    solve_cpp_full_condensing_ocp,
    solve_cpp_sparse_riccati_ocp,
    solve_hpipm_ocp,
    solve_sparse_clarabel_ocp,
    solve_sparse_osqp_ocp,
)


def test_sparse_riccati_and_full_condensing_match_clarabel_n8() -> None:
    """At N=8 on constrained 49t truck OCP, all 5 solvers agree to high precision."""
    prob = build_49t_truck_ltv_ocp(N=8, seed=0)
    ref = solve_sparse_clarabel_ocp(prob)
    fc = solve_cpp_full_condensing_ocp(prob)
    ric = solve_cpp_sparse_riccati_ocp(prob, max_iters=60, eps_abs=1e-7, eps_rel=1e-7)
    osqp_r = solve_sparse_osqp_ocp(prob)
    hpipm_r = solve_hpipm_ocp(prob, prebuilt_solver=build_hpipm_ocp_solver(prob))

    assert "Solved" in ref.status
    assert fc.status == "OPTIMAL"
    assert ric.status == "OPTIMAL"
    assert hpipm_r.status in ("OPTIMAL", "MAX_ITER_FEASIBLE")

    # Primal & objective parity against Clarabel interior-point reference
    assert np.max(np.abs(fc.u - ref.u)) < 1e-4
    assert np.max(np.abs(ric.u - ref.u)) < 1e-4
    assert np.max(np.abs(osqp_r.u - ref.u)) < 1e-4
    assert np.max(np.abs(hpipm_r.u - ref.u)) < 1e-4

    # Exact 4-way KKT audit on native C++17 Sparse Riccati-IPM solver
    assert ric.primal_residual < 1e-7
    assert ric.kkt_dual < 1e-9
    assert ric.kkt_stat < 1e-6
    assert ric.kkt_comp < 1e-6
    assert hpipm_r.primal_residual < 1e-8


def test_sparse_riccati_long_horizon_n20_and_n40_beats_full_condensing() -> None:
    """At long horizons N=20 & N=40 (408 sparse vars), O(N) C++ Riccati-IPM matches Clarabel and beats O(N^3) FC at N=40."""
    for N in (20, 40):
        prob = build_49t_truck_ltv_ocp(N=N, seed=1)
        ref = solve_sparse_clarabel_ocp(prob)
        fc = solve_cpp_full_condensing_ocp(prob)
        # Warmup once then measure cleanly
        _ = solve_cpp_sparse_riccati_ocp(prob, max_iters=60, eps_abs=1e-7, eps_rel=1e-7)
        ric = solve_cpp_sparse_riccati_ocp(prob, max_iters=60, eps_abs=1e-7, eps_rel=1e-7)
        hpipm_r = solve_hpipm_ocp(prob, prebuilt_solver=build_hpipm_ocp_solver(prob))

        assert fc.status == "OPTIMAL"
        assert ric.status == "OPTIMAL"
        assert hpipm_r.status in ("OPTIMAL", "MAX_ITER_FEASIBLE")
        assert np.max(np.abs(ric.u - ref.u)) < 2e-4
        assert np.max(np.abs(hpipm_r.u - ref.u)) < 2e-4
        assert ric.primal_residual < 1e-7
        assert hpipm_r.primal_residual < 1e-8
        assert ric.solve_time_ms < 2.0
        if N == 40:
            # Empirically confirm O(N) Riccati-IPM beats O(N^3) Full-Condensing at long horizon N=40
            fc_runs = [solve_cpp_full_condensing_ocp(prob).solve_time_ms for _ in range(3)]
            ric_runs = [solve_cpp_sparse_riccati_ocp(prob, max_iters=60, eps_abs=1e-7, eps_rel=1e-7).solve_time_ms for _ in range(3)]
            assert np.median(ric_runs) < np.median(fc_runs)
