"""Pytest gate for the 16-scenario adversarial long-tail regression suite (Deepening C)."""

from __future__ import annotations

from benchmarks.adversarial_regression_suite import run_all_adversarial


def test_16_scenario_adversarial_regression_gate() -> None:
    """All 6 VRU + 10 49t Truck adversarial scenarios must pass hard safety & latency gates."""
    results, all_pass = run_all_adversarial()
    assert len(results) == 16
    failed = [
        (r.name, r.collision, r.boundary_ok, r.reached_goal, r.min_agent_clear_m, r.p95_ms)
        for r in results
        if not r.passed
    ]
    assert all_pass, f"Adversarial regression gate failed: {failed}"
