"""Send the simulation joint positions to the real arm over a serial port.

Protocol (understood by hardware/arduino_servo_bridge), one line per command:
    J <ch0_deg> <ch1_deg> ... <ch5_deg>\n
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from arm_ai.calibration import load_calibration
from arm_ai.sim import ARM_JOINTS



def sim_to_servo_degrees(q: np.ndarray, gripper: float, cal: dict) -> list[float]:
    """q (rad, ARM_JOINTS order) + gripper opening [0, 1] → degrees per channel."""
    from arm_ai import play

    n_ch = 1 + max([c["channel"] for c in cal["joints"].values()] + [cal["gripper"]["channel"]])
    out = [90.0] * n_ch
    q = play.command(q)                      # servo play pre-compensation (no-op until measured)
    for name, qi in zip(ARM_JOINTS, q):
        c = cal["joints"][name]
        deg = c["center"] + c["direction"] * np.degrees(qi)
        out[c["channel"]] = float(np.clip(deg, c["min"], c["max"]))
    g = cal["gripper"]
    out[g["channel"]] = float(g["closed"] + np.clip(gripper, 0, 1) * (g["open"] - g["closed"]))
    return out


def servo_degrees_to_sim(degs, cal: dict) -> tuple[np.ndarray, float]:
    """Inverse of sim_to_servo_degrees: degrees per channel → (q rad, gripper opening [0, 1])."""
    from arm_ai import play

    q = np.array([np.radians((degs[c["channel"]] - c["center"]) / c["direction"])
                  for c in (cal["joints"][n] for n in ARM_JOINTS)])
    q = play.uncommand(q)                    # where the arm really is, inside the servo play
    g = cal["gripper"]
    return q, float(np.clip((degs[g["channel"]] - g["closed"]) / (g["open"] - g["closed"]), 0, 1))


def find_serial_port() -> str:
    """First USB serial port that looks like an Arduino (macOS, Linux or Windows)."""
    from serial.tools import list_ports

    ports = list(list_ports.comports())
    keys = ("usbmodem", "usbserial", "wchusbserial", "SLAB_USBtoUART", "ttyACM", "ttyUSB", "Arduino", "CH340", "CP210")
    for p in ports:
        if any(k.lower() in f"{p.device} {p.description}".lower() for k in keys):
            return p.device
    raise RuntimeError("No Arduino serial port found. Ports: " + (", ".join(p.device for p in ports) or "none"))


class ServoBridge:
    def __init__(self, port: str = "auto", calibration: str | Path | None = None, wait_ready: float = 4.0):
        import serial  # pyserial

        self.cal = load_calibration(calibration)
        if port in (None, "auto"):
            port = find_serial_port()
        self.port = port
        # DTR/RTS low: on ESP32 boards (NodeMCU-32S) they drive EN/GPIO0 and could hold the
        # chip in reset or in bootloader mode. Arduino Unos may still reset on open.
        self.ser = serial.Serial()
        self.ser.port, self.ser.baudrate, self.ser.timeout = port, self.cal.get("baudrate", 115200), 0.1
        self.ser.dtr = self.ser.rts = False
        self.ser.open()
        # Wait until the sketch answers: "arm bridge ready" after a reset, or the reply to "?"
        # (only the ESP32 sketch understands "?"; the Uno one ignores it).
        t0, last_ping = time.time(), 0.0
        self.firmware_positions: list[float] | None = None
        while time.time() - t0 < wait_ready:
            if time.time() - last_ping > 0.5:
                self.ser.write(b"?\n")
                last_ping = time.time()
            line = self.ser.readline().decode(errors="ignore").strip()
            if line.startswith("OK POS"):
                self.firmware_positions = [float(x) for x in line.split("TGT")[0].split()[2:]]
                break
            if "ready" in line and "ESP32" not in line:
                break  # Arduino/PCA9685 sketch
        else:
            print(f"WARNING: no answer from {port} (continuing anyway)")
        time.sleep(0.05)
        self.ser.reset_input_buffer()
        self.last_degrees: list[float] | None = None

    def command(self, line: str) -> str:
        """Send a non-J command (ESP32 sketch) and return its one-line answer."""
        self.ser.reset_input_buffer()
        self.ser.write((line.strip() + "\n").encode())
        t0 = time.time()
        while time.time() - t0 < 1.0:
            ans = self.ser.readline().decode(errors="ignore").strip()
            if ans.startswith(("OK", "ERR")):
                return ans
        return ""

    def send(self, q: np.ndarray, gripper: float = 1.0) -> None:
        self.send_degrees(sim_to_servo_degrees(q, gripper, self.cal))

    def send_degrees(self, degs) -> None:
        """Raw servo degrees per channel (already clipped by the caller)."""
        self.last_degrees = [float(d) for d in degs]
        self.ser.write(("J " + " ".join(f"{d:.1f}" for d in degs) + "\n").encode())

    def close(self) -> None:
        self.ser.close()
