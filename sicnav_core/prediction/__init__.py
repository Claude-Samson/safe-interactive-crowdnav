"""Phase 3: Multi-modal trajectory prediction, calibration, and scenario-based interactive MPC."""

from sicnav_core.prediction.multimodal import (
    BehaviorHypothesis,
    CalibrationReport,
    IntentMode,
    IntentMultiModalPredictor,
    MIDSampleClusterPredictor,
    MultiModalPrediction,
    TemperatureCalibrator,
    bayesian_update_mode_weights,
    compute_calibration_metrics,
    compute_min_ade_fde,
)
from sicnav_core.prediction.scenario_mpc import (
    MultiModalBilevelMPC,
    ScenarioBranchResult,
    ScenarioMPCConfig,
    ScenarioMPCPlan,
)

__all__ = [
    "BehaviorHypothesis",
    "CalibrationReport",
    "IntentMode",
    "IntentMultiModalPredictor",
    "MIDSampleClusterPredictor",
    "MultiModalBilevelMPC",
    "MultiModalPrediction",
    "ScenarioBranchResult",
    "ScenarioMPCConfig",
    "ScenarioMPCPlan",
    "TemperatureCalibrator",
    "bayesian_update_mode_weights",
    "compute_calibration_metrics",
    "compute_min_ade_fde",
]
