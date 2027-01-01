"""Phase 4: Independent Hard Safety Layer (swept-volume, TTC, DCBF-QP, verified fallback)."""

from sicnav_core.safety.geometry_and_cbf import (
    DynamicVehicleFallbackState,
    VerifiedBrakingFallback,
    compute_stopping_distance,
    compute_ttc,
    dcbf_margin,
    swept_circle_pair_min_distance,
    swept_circle_segment_min_distance,
)
from sicnav_core.safety.safety_filter import (
    IndependentSafetyFilter,
    SafetyFilterConfig,
    SafetyFilterReport,
)

__all__ = [
    "DynamicVehicleFallbackState",
    "IndependentSafetyFilter",
    "SafetyFilterConfig",
    "SafetyFilterReport",
    "VerifiedBrakingFallback",
    "compute_stopping_distance",
    "compute_ttc",
    "dcbf_margin",
    "swept_circle_pair_min_distance",
    "swept_circle_segment_min_distance",
]
