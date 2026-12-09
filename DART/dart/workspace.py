"""Camera ↔ table geometry: pixel ↔ robot frame (mm). Uses config/camera.yaml (lens) and
config/workspace.yaml (camera pose, from the ChArUco board at several places + the base edge)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config"


class Workspace:
    def __init__(self, camera_file=None, workspace_file=None):
        cam = yaml.safe_load(Path(camera_file or CONFIG / "camera.yaml").read_text())
        ws = yaml.safe_load(Path(workspace_file or CONFIG / "workspace.yaml").read_text())
        self.K = np.array(cam["K"], float)
        self.dist = np.array(cam["dist"], float).ravel()
        self.rvec = np.array(ws["rvec"], float)
        self.tvec = np.array(ws["tvec_mm"], float)
        self.R = cv2.Rodrigues(self.rvec)[0]
        self.size = tuple(ws["image_size"])

    def camera_position(self):
        return -self.R.T @ self.tvec

    def robot_to_pixel(self, pts):
        p, _ = cv2.projectPoints(np.asarray(pts, np.float64).reshape(-1, 3), self.rvec, self.tvec, self.K, self.dist)
        return p.reshape(-1, 2)

    def pixel_to_robot(self, uv, height_mm=0.0):
        """Pixels (N,2) → points (N,3) mm on the plane z = height_mm (e.g. an object's top face)."""
        uv = np.asarray(uv, np.float64).reshape(-1, 2)
        n = cv2.undistortPoints(uv.reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        d = (self.R.T @ np.c_[n, np.ones(len(n))].T).T
        C = self.camera_position()
        s = (height_mm - C[2]) / d[:, 2]
        return C + s[:, None] * d
