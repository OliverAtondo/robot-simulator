"""Camera geometry: pixel → point on the table, using ArUco markers taped to the table.

The camera is fixed (iPhone on a tripod). Its pose relative to the table is estimated
with solvePnP from the corners of 4 ArUco markers at known table-frame positions, so the
camera can be moved: it re-localizes itself every time the markers are visible.

A detected ball center is a ray through the camera; intersecting it with the horizontal
plane z = ball radius gives the ball position without the parallax error a plain
table homography would have (≈ 1 cm with a 5 cm ball seen at an angle).

Table frame: origin at the base_yaw axis on the table, +X forward, +Y left, +Z up
(see config/pick_place.yaml).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

def marker_corners_table(center_xy, size: float) -> np.ndarray:
    """3D corners (TL, TR, BR, BL in ArUco order) of a marker lying flat with its printed
    top edge facing +X. Image "up" → +X, image "right" → -Y."""
    cx, cy = center_xy
    h = size / 2
    return np.array([[cx + h, cy + h, 0], [cx + h, cy - h, 0],
                     [cx - h, cy - h, 0], [cx - h, cy + h, 0]], dtype=np.float64)


@dataclass
class CameraModel:
    K: np.ndarray                 # 3x3 intrinsics
    dist: np.ndarray              # distortion coefficients
    rvec: np.ndarray | None = None  # table → camera (OpenCV convention)
    tvec: np.ndarray | None = None

    @property
    def located(self) -> bool:
        return self.rvec is not None

    def R(self) -> np.ndarray:
        import cv2

        return cv2.Rodrigues(self.rvec)[0]

    def position(self) -> np.ndarray:
        """Camera center in the table frame."""
        return (-self.R().T @ self.tvec.reshape(3)).ravel()

    def project(self, pts: np.ndarray) -> np.ndarray:
        import cv2

        p, _ = cv2.projectPoints(np.asarray(pts, np.float64).reshape(-1, 3), self.rvec, self.tvec,
                                 self.K, self.dist)
        return p.reshape(-1, 2)

    def pixel_to_plane(self, uv, z: float = 0.0) -> np.ndarray:
        """Intersect the ray through pixel(s) uv with the plane Z = z (table frame)."""
        import cv2

        uv = np.asarray(uv, np.float64).reshape(-1, 1, 2)
        n = cv2.undistortPoints(uv, self.K, self.dist).reshape(-1, 2)  # normalized coords
        R = self.R()
        C = self.position()
        rays = (R.T @ np.c_[n, np.ones(len(n))].T).T                     # in the table frame
        s = (z - C[2]) / rays[:, 2]
        return C + s[:, None] * rays

    # ------------------------------------------------------------------ I/O
    @classmethod
    def from_file(cls, path: str | Path) -> "CameraModel":
        import yaml

        d = yaml.safe_load(Path(path).read_text())
        return cls(np.array(d["K"], float), np.array(d["dist"], float).ravel())

    def save_intrinsics(self, path: str | Path, image_size, rms: float) -> None:
        import yaml

        Path(path).write_text(yaml.safe_dump({
            "image_size": [int(image_size[0]), int(image_size[1])],
            "rms_px": float(rms),
            "K": np.asarray(self.K).tolist(),
            "dist": np.asarray(self.dist).ravel().tolist(),
        }, sort_keys=False))

    @classmethod
    def approximate(cls, width: int, height: int, hfov_deg: float = 68.0) -> "CameraModel":
        """Rough intrinsics when the camera has not been calibrated (iPhone wide ≈ 68° h-FOV
        in 16:9 video). Good to a few mm; calibrate for better."""
        f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
        K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
        return cls(K, np.zeros(5))


class MarkerLocalizer:
    """Finds the table markers in an image and estimates the camera pose."""

    def __init__(self, cfg: dict):
        import cv2

        m = cfg["markers"]
        self.size = float(m["size"])
        self.positions = {int(k): v for k, v in m["positions"].items()}
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, m.get("dictionary", "DICT_4X4_50")))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)

    def detect(self, image) -> dict[int, np.ndarray]:
        import cv2

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return {}
        return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners) if int(i) in self.positions}

    def locate(self, image, cam: CameraModel, min_markers: int = 2) -> tuple[bool, float, dict]:
        """Estimate cam.rvec/tvec. Returns (ok, reprojection RMS in px, detected markers)."""
        import cv2

        found = self.detect(image)
        if len(found) < min_markers:
            return False, np.inf, found
        obj = np.concatenate([marker_corners_table(self.positions[i], self.size) for i in found])
        img = np.concatenate([found[i] for i in found]).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img, cam.K, cam.dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return False, np.inf, found
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, cam.K, cam.dist, rvec, tvec)
        cam.rvec, cam.tvec = rvec, tvec
        err = np.sqrt(np.mean(np.sum((cam.project(obj) - img) ** 2, axis=1)))
        return True, float(err), found
