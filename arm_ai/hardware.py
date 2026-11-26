"""Send the simulation joint positions to the real arm over a serial port.

Protocol (understood by hardware/arduino_servo_bridge), one line per command:
    J <ch0_deg> <ch1_deg> ... <ch5_deg>\n
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from arm_ai.calibration import load_calibration
from arm_ai.sim import ARM_JOINTS


def sim_to_servo_degrees(q: np.ndarray, gripper: float, cal: dict) -> list[float]:
    """q (rad, ARM_JOINTS order) + gripper opening [0, 1] → degrees per channel."""
    n_ch = 1 + max([c["channel"] for c in cal["joints"].values()] + [cal["gripper"]["channel"]])
    out = [90.0] * n_ch
    for name, qi in zip(ARM_JOINTS, q):
        c = cal["joints"][name]
        deg = c["center"] + c["direction"] * np.degrees(qi)
        out[c["channel"]] = float(np.clip(deg, c["min"], c["max"]))
    g = cal["gripper"]
    out[g["channel"]] = float(g["closed"] + np.clip(gripper, 0, 1) * (g["open"] - g["closed"]))
    return out


class ServoBridge:
    def __init__(self, port: str, calibration: str | Path | None = None):
        import serial  # pyserial

        self.cal = load_calibration(calibration)
        self.ser = serial.Serial(port, self.cal.get("baudrate", 115200), timeout=0.1)

    def send(self, q: np.ndarray, gripper: float = 1.0) -> None:
        degs = sim_to_servo_degrees(q, gripper, self.cal)
        self.ser.write(("J " + " ".join(f"{d:.1f}" for d in degs) + "\n").encode())

    def close(self) -> None:
        self.ser.close()
