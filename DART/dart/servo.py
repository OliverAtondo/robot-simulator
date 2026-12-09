"""Serial link to the ESP32 + PCA9685 servo bridge (hardware/esp32_servo_bridge firmware).

Protocol (115200 baud, one line per command):
    J d0 d1 d2 d3 d4 d5   all channels to these servo degrees (the firmware ramps at its speed S)
    M ch deg              one channel
    S deg_per_s           ramp speed            U   release the gripper pressure latch
    ?                     report: "OK POS ... TGT ... SPD ... PCA ... PRES n PMAX n LIM n GRIP n FIX n"
Opening the port resets the ESP32; it restores its last pose from flash, so nothing jumps.
The firmware itself limits the gripper to 70-115 and stops closing when the pad pressure > LIM.
"""

from __future__ import annotations

import glob
import time

import serial


def find_port() -> str:
    for pat in ("/dev/ttyUSB*", "/dev/ttyACM*", "/dev/cu.usbserial*", "/dev/cu.SLAB*"):
        ports = sorted(glob.glob(pat))
        if ports:
            return ports[0]
    raise RuntimeError("no serial port for the ESP32 found")


class ServoBridge:
    def __init__(self, port: str = "auto", baud: int = 115200, wait_ready: float = 6.0):
        self.ser = serial.Serial(find_port() if port == "auto" else port, baud, timeout=0.3)
        self.positions = None
        t0, last = time.time(), 0.0
        while time.time() - t0 < wait_ready:
            if time.time() - last > 0.5:
                self.ser.write(b"?\n")
                last = time.time()
            line = self.ser.readline().decode(errors="ignore").strip()
            if line.startswith("OK POS"):
                self.positions = [float(x) for x in line.split("TGT")[0].split()[2:]]
                break
        if self.positions is None:
            raise RuntimeError("the ESP32 did not report its position")

    def command(self, line: str) -> str:
        self.ser.reset_input_buffer()
        self.ser.write((line.strip() + "\n").encode())
        t0 = time.time()
        while time.time() - t0 < 1.0:
            ans = self.ser.readline().decode(errors="ignore").strip()
            if ans:
                return ans
        return ""

    def send(self, degs) -> None:
        self.ser.write(("J " + " ".join(f"{d:.1f}" for d in degs) + "\n").encode())

    def report(self) -> dict:
        r = self.command("?")
        p = r.split()
        out = {"raw": r}
        if "POS" in p:
            i = p.index("POS")
            out["pos"] = [float(x) for x in p[i + 1:i + 7]]
        for k in ("PRES", "PMAX", "LIM", "GRIP", "FIX", "I2CERR", "SPD"):
            if k in p:
                try:
                    out[k.lower()] = float(p[p.index(k) + 1])
                except ValueError:
                    pass
        out["pca_ok"] = " PCA " in r and "PCA ?" not in r
        return out

    def close(self):
        self.ser.close()
