"""Independent KKT residual and hard safety auditing utilities."""

from sicnav_core.audit.kkt_safety_audit import (
    HardSafetyAuditor,
    audit_acados_residuals,
    audit_trajectory_safety,
    compute_general_kkt_residuals,
    compute_qp_kkt_residuals,
    point_to_segment_distance,
)

__all__ = [
    "HardSafetyAuditor",
    "audit_acados_residuals",
    "audit_trajectory_safety",
    "compute_general_kkt_residuals",
    "compute_qp_kkt_residuals",
    "point_to_segment_distance",
]
