"""Servo calibration: a single file defines the REAL arm AND the simulation joint limits.

    servo_degrees = center + direction * degrees(q_sim)

So the real servo range [min, max] maps to the simulated joint range:
    q_sim ∈ [(min - center) / direction, (max - center) / direction].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from arm_ai.paths import ROOT

CALIBRATION_FILE = ROOT / "config" / "servo_calibration.yaml"


def load_calibration(path: str | Path | None = None) -> dict:
    import yaml

    with open(Path(path) if path else CALIBRATION_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def sim_range_rad(c: dict) -> tuple[float, float]:
    """[lo, hi] range in radians of the simulated joint for a calibrated servo."""
    a = (c["min"] - c["center"]) / c["direction"]
    b = (c["max"] - c["center"]) / c["direction"]
    lo, hi = sorted((a, b))
    return float(np.radians(lo)), float(np.radians(hi))

