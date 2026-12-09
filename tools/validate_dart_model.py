"""Laptop check: the DART numpy model must match the MuJoCo twin (run after export_dart_model.py).

    .venv/bin/python tools/validate_dart_model.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "DART"))
from arm_ai import ArmSim  # noqa: E402
from arm_ai.safety import SafetyChecker  # noqa: E402
from arm_ai.sim import SimToRobot  # noqa: E402
from dart.kinematics import Arm  # noqa: E402

sim = ArmSim(calibration=True, geometry=True)
conv, saf, arm = SimToRobot(sim), SafetyChecker(sim), Arm()
rng = np.random.default_rng(0)
e = []
for _ in range(500):
    q = rng.uniform(arm.q_min, arm.q_max)
    saf.is_safe(q)
    e.append((np.linalg.norm(arm.tcp(q) - conv.point(sim.fk(q))),
              np.abs(np.abs(saf.last_torque) / 9.81 * 100 - arm.gravity_torque_kgcm(q)).max()))
e = np.array(e)
print(f"500 poses: TCP max diff {e[:, 0].max():.4f} mm, load max diff {e[:, 1].max():.4f} kg·cm")
sys.exit(0 if e[:, 0].max() < 0.1 and e[:, 1].max() < 0.05 else 1)
