"""The fixed overhead camera (Logitech C920) with locked focus / exposure / white balance.

On the DART (Linux) the settings are applied with v4l2-ctl; the lens calibration
(config/camera.yaml) is only valid with the locked focus in config/webcam_lock.yaml.
"""

from __future__ import annotations

import platform
import subprocess
import time
from pathlib import Path

import cv2
import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config"


def lock_settings(device: str = "/dev/video0") -> None:
    """Focus, exposure and white balance fixed to the calibrated values (Linux / v4l2-ctl)."""
    if platform.system() != "Linux":
        return
    v = yaml.safe_load((CONFIG / "webcam_lock.yaml").read_text())
    ctrls = {"focus_automatic_continuous": 0, "focus_absolute": v["focus"],
             "auto_exposure": 1, "exposure_time_absolute": v["exposure"],          # 1 = manual; units of 100 µs
             "white_balance_automatic": 0, "white_balance_temperature": v["wb_temp"]}
    for k, val in ctrls.items():                 # one by one: older kernels name some controls differently
        subprocess.run(["v4l2-ctl", "-d", device, "-c", f"{k}={val}"], capture_output=True)


class Camera:
    def __init__(self, device="/dev/video0", width=1920, height=1080):
        if platform.system() == "Linux":
            lock_settings(device)
            self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        else:                                    # laptop tests: index 0
            self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {device} not available")

    def snapshot(self):
        """A fresh full-resolution frame (drops the buffered ones)."""
        for _ in range(5):
            self.cap.grab()
        ok, img = self.cap.read()
        t0 = time.time()
        while not ok and time.time() - t0 < 3:
            ok, img = self.cap.read()
        if not ok:
            raise RuntimeError("no frame from the camera")
        return img

    def close(self):
        self.cap.release()
