"""AI control of a 6-DOF robot arm in MuJoCo."""

from arm_ai.paths import ROOT, MODELS_DIR, default_model_path
from arm_ai.sim import ARM_JOINTS, ArmSim

__all__ = ["ROOT", "MODELS_DIR", "default_model_path", "ARM_JOINTS", "ArmSim"]
