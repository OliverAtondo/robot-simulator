"""Workspace calibration: where the camera is relative to the ROBOT, and pixel → millimeters.

Frames (see config/vision.yaml): robot R = base_yaw axis on the table, +X forward, +Y left,
+Z up, millimeters. The camera pose is stored as robot → camera: p_C = R_cr · p_R + t_cr.

Why each piece exists:
  - BASE marker (taped flat at a measured spot next to the arm): it is what ties the image to
    the ROBOT. Without it we would only know the table, not where the arm stands on it.
  - TABLE markers (spread out): one marker is small, so its rotation is uncertain (≈ 0.1°,
    i.e. several mm half a meter away). Markers far apart fix the camera's orientation much
    better. Their positions are SURVEYED by the camera itself (no tape measure): all markers
    lie on one plane and have a known printed size, so a joint least-squares fit finds the
    camera pose and every table marker at once, with the base marker fixing the frame.
  - LOCATE on every start: with the surveyed positions, any visible markers give the camera
    pose again, so a bumped camera is detected and corrected.
  - Height correction: a pixel is a RAY. A 40 mm tall object seen off-center is displaced
    along that ray; intersecting it with the plane z = object height (not z = 0) removes it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------- markers
def marker_corners(center_xy, yaw_deg: float, size: float, z: float = 0.0) -> np.ndarray:
    """3-D corners (ArUco order TL, TR, BR, BL) of a marker lying flat, its printed TOP edge
    facing the direction yaw_deg (0 = +X, 90 = +Y)."""
    h = size / 2
    local = np.array([[h, h], [h, -h], [-h, -h], [-h, h]])       # (x = up edge, y = left)
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    xy = local @ np.array([[c, s], [-s, c]]) + np.asarray(center_xy, float)
    return np.c_[xy, np.full(4, z)]


@dataclass
class MarkerLayout:
    dictionary: str
    base_id: int
    base_size: float
    base_center: tuple[float, float]
    table_ids: list[int]
    table_size: float
    gripper_id: int | None = None
    gripper_size: float | None = None

    @classmethod
    def from_cfg(cls, cfg: dict) -> "MarkerLayout":
        m = cfg["markers"]
        g = m.get("gripper") or {}
        return cls(m.get("dictionary", "DICT_4X4_50"), int(m["base"]["id"]), float(m["base"]["size_mm"]),
                   tuple(m["base"]["center_mm"]), [int(i) for i in m["table"]["ids"]],
                   float(m["table"]["size_mm"]), g.get("id"), g.get("size_mm"))

    def detector(self):
        import cv2

        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        p.cornerRefinementWinSize = 4
        return cv2.aruco.ArucoDetector(d, p)


def detect_markers(image, detector) -> dict[int, np.ndarray]:
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.ravel(), corners)}


# ---------------------------------------------------------------------------- workspace
@dataclass
class Workspace:
    K: np.ndarray
    dist: np.ndarray
    rvec: np.ndarray                 # robot → camera
    tvec: np.ndarray                 # mm
    image_size: tuple[int, int]
    markers: dict = field(default_factory=dict)   # id → {center_mm, yaw_deg, size_mm, role}
    rms_px: float = float("nan")
    meta: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- geometry
    @property
    def R(self) -> np.ndarray:
        import cv2

        return cv2.Rodrigues(np.asarray(self.rvec, float))[0]

    def camera_position(self) -> np.ndarray:
        """Camera center in the robot frame (mm)."""
        return -self.R.T @ np.asarray(self.tvec, float).reshape(3)

    def robot_to_pixel(self, pts) -> np.ndarray:
        import cv2

        p, _ = cv2.projectPoints(np.asarray(pts, np.float64).reshape(-1, 3), np.asarray(self.rvec, float),
                                 np.asarray(self.tvec, float), self.K, self.dist)
        return p.reshape(-1, 2)

    def rays(self, uv) -> np.ndarray:
        """Unit ray directions (robot frame) through pixels uv (N, 2), lens distortion removed."""
        import cv2

        n = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        d = (self.R.T @ np.c_[n, np.ones(len(n))].T).T
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def pixel_to_robot(self, u, v=None, h_obj: float = 0.0) -> np.ndarray:
        """Pixel(s) → (x, y, z) mm in the robot frame, on the plane z = h_obj.

        h_obj = height above the table of the point you see in that pixel (for an object seen
        from above: its TOP face). With h_obj = 0 a tall object would come out displaced away
        from the camera's foot point by h · (distance from the foot point) / camera height.
        Accepts pixel_to_robot(u, v) or pixel_to_robot([[u, v], ...]).
        """
        uv = np.array([[u, v]], float) if v is not None else np.asarray(u, float).reshape(-1, 2)
        C = self.camera_position()
        d = self.rays(uv)
        s = (h_obj - C[2]) / d[:, 2]
        out = C + s[:, None] * d
        return out[0] if v is not None else out

    def homography(self) -> np.ndarray:
        """3x3 H: UNDISTORTED pixel (homogeneous) → table point (x, y, 1) mm on z = 0.
        Equivalent to pixel_to_robot(h_obj=0) but as a single matrix (only valid on the table)."""
        R, t = self.R, np.asarray(self.tvec, float).reshape(3)
        G = self.K @ np.c_[R[:, 0], R[:, 1], t]          # table (x, y, 1) → pixel
        H = np.linalg.inv(G)
        return H / H[2, 2]

    def homography_to_table(self, uv) -> np.ndarray:
        import cv2

        und = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), self.K, self.dist,
                                  P=self.K).reshape(-1, 2)
        p = (self.homography() @ np.c_[und, np.ones(len(und))].T).T
        return p[:, :2] / p[:, 2:3]

    def mm_per_px(self, xy=(150.0, 0.0)) -> float:
        """Ground resolution near a table point (mm per pixel)."""
        p = self.robot_to_pixel([[xy[0], xy[1], 0], [xy[0] + 10, xy[1], 0]])
        return 10.0 / float(np.linalg.norm(p[1] - p[0]))

    # ---------------------------------------------------------------- markers in robot frame
    def marker_points(self, layout: MarkerLayout) -> dict[int, np.ndarray]:
        pts = {layout.base_id: marker_corners(layout.base_center, 0.0, layout.base_size)}
        for mid, m in self.markers.items():
            if m.get("role") == "table":
                pts[int(mid)] = marker_corners(m["center_mm"], m["yaw_deg"], m["size_mm"])
        return pts

    def reprojection(self, found: dict[int, np.ndarray], points: dict[int, np.ndarray]) -> dict[int, float]:
        """RMS reprojection error per marker (px)."""
        out = {}
        for mid, obs in found.items():
            if mid in points:
                e = self.robot_to_pixel(points[mid]) - obs
                out[mid] = float(np.sqrt(np.mean(np.sum(e * e, axis=1))))
        return out

    # ---------------------------------------------------------------- I/O
    def save(self, path: str | Path) -> None:
        import yaml

        C = self.camera_position()
        d = {
            "# written by": "scripts/calibrate_workspace.py: do not edit by hand. Units: mm, degrees.",
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "frames": "robot: origin base_yaw axis on the table, +X forward, +Y left, +Z up. "
                      "camera: OpenCV (x right, y down, z forward). Pose robot→camera: p_C = R·p_R + t",
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "rms_px": round(float(self.rms_px), 4),
            "camera_position_mm": np.round(C, 2).tolist(),
            "camera_tilt_deg": round(float(np.degrees(np.arccos(abs(self.R[2, 2])))), 2),
            "rvec": np.asarray(self.rvec, float).ravel().round(8).tolist(),
            "tvec_mm": np.asarray(self.tvec, float).ravel().round(4).tolist(),
            "R": self.R.round(8).tolist(),
            "homography_undistorted_px_to_table_mm": self.homography().round(10).tolist(),
            "mm_per_px_at_x150": round(self.mm_per_px(), 4),
            "markers": {int(k): {kk: (np.round(vv, 3).tolist() if isinstance(vv, (list, tuple, np.ndarray)) else vv)
                                 for kk, vv in v.items()} for k, v in self.markers.items()},
        }
        if self.meta:
            d["meta"] = self.meta
        Path(path).write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True))

    @classmethod
    def load(cls, path: str | Path, camera_path: str | Path) -> "Workspace":
        import yaml

        from arm_ai.vision.charuco import load_camera_yaml

        K, dist, size = load_camera_yaml(camera_path)
        d = yaml.safe_load(Path(path).read_text())
        if tuple(d["image_size"]) != tuple(size):
            raise ValueError(f"workspace was calibrated at {d['image_size']} but the camera at {size}")
        return cls(K, dist, np.array(d["rvec"], float), np.array(d["tvec_mm"], float), tuple(size),
                   {int(k): v for k, v in (d.get("markers") or {}).items()}, d.get("rms_px", np.nan),
                   d.get("meta") or {})

    def to_camera_model(self):
        """Same camera for the older ball-sorting code (meters, arm_ai.vision.geometry)."""
        from arm_ai.vision.geometry import CameraModel

        return CameraModel(self.K, self.dist, np.asarray(self.rvec, float).reshape(3, 1),
                           np.asarray(self.tvec, float).reshape(3, 1) / 1000.0)


def pixel_to_robot(u: float, v: float, h_obj: float = 0.0, ws: Workspace | None = None) -> np.ndarray:
    """(x, y, z) mm in the robot frame of pixel (u, v), for a point h_obj mm above the table.
    Loads config/camera.yaml + config/workspace.yaml the first time if ws is not given."""
    global _DEFAULT_WS
    if ws is None:
        if _DEFAULT_WS is None:
            from arm_ai.paths import ROOT

            _DEFAULT_WS = Workspace.load(ROOT / "config" / "workspace.yaml", ROOT / "config" / "camera.yaml")
        ws = _DEFAULT_WS
    return ws.pixel_to_robot(u, v, h_obj)


_DEFAULT_WS: Workspace | None = None


# ---------------------------------------------------------------------------- solving
def _lm(fun, x0, iters: int = 50, eps: float = 1e-6):
    """Small Levenberg-Marquardt with a numeric Jacobian (no scipy needed)."""
    x = np.asarray(x0, float).copy()
    r = fun(x)
    cost = r @ r
    lam = 1e-3
    for _ in range(iters):
        J = np.empty((len(r), len(x)))
        for j in range(len(x)):
            dx = np.zeros_like(x)
            dx[j] = eps * max(1.0, abs(x[j]))
            J[:, j] = (fun(x + dx) - r) / dx[j]
        A, g = J.T @ J, J.T @ r
        improved = False
        for _ in range(10):
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            r2 = fun(x + step)
            c2 = r2 @ r2
            if c2 < cost:
                x, r, lam = x + step, r2, max(lam / 3, 1e-9)
                improved = cost - c2 > 1e-12 * cost
                cost = c2
                break
            lam *= 4
        if not improved:
            break
    return x, r


def _average_detections(frames: list[dict[int, np.ndarray]], min_frac: float = 0.5) -> dict[int, np.ndarray]:
    ids = {i for f in frames for i in f}
    out = {}
    for i in ids:
        seen = [f[i] for f in frames if i in f]
        if len(seen) >= max(1, min_frac * len(frames)):
            out[i] = np.median(np.stack(seen), axis=0)       # median: one bad frame does not move it
    return out


def _pnp(obj: np.ndarray, img: np.ndarray, K, dist, rvec=None, tvec=None):
    import cv2

    if rvec is None:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE if len(obj) == 4
                                      else cv2.SOLVEPNP_SQPNP)
        if not ok:
            raise RuntimeError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, np.asarray(rvec, float).reshape(3, 1),
                                      np.asarray(tvec, float).reshape(3, 1))
    return rvec.ravel(), tvec.ravel()


def survey(frames: list[dict[int, np.ndarray]], K, dist, image_size, layout: MarkerLayout) -> Workspace:
    """Camera pose + table marker positions from images of a STILL scene (several frames
    are averaged). The base marker must be visible; it fixes the robot frame."""
    obs = _average_detections(frames)
    if layout.base_id not in obs:
        raise RuntimeError(f"base marker id {layout.base_id} not visible")
    base_pts = marker_corners(layout.base_center, 0.0, layout.base_size)
    rvec, tvec = _pnp(base_pts, obs[layout.base_id], K, dist)
    ws = Workspace(K, dist, rvec, tvec, image_size)

    table = [i for i in layout.table_ids if i in obs]
    init = []
    for mid in table:                                  # first guess: rays ∩ table plane
        c = ws.pixel_to_robot(obs[mid])
        top = (c[0] + c[1]) / 2 - (c[2] + c[3]) / 2
        init += [*c.mean(axis=0)[:2], np.degrees(np.arctan2(top[1], top[0]))]

    import cv2

    def residuals(p):
        rv, tv = p[:3], p[3:6]
        res = []
        pts = [(base_pts, obs[layout.base_id])]
        for k, mid in enumerate(table):
            x, y, yaw = p[6 + 3 * k: 9 + 3 * k]
            pts.append((marker_corners((x, y), yaw, layout.table_size), obs[mid]))
        for P, o in pts:
            proj, _ = cv2.projectPoints(P, rv, tv, K, dist)
            res.append((proj.reshape(-1, 2) - o).ravel())
        return np.concatenate(res)

    p, r = _lm(residuals, np.r_[rvec, tvec, init])
    ws.rvec, ws.tvec = p[:3], p[3:6]
    ws.rms_px = float(np.sqrt(np.mean(r.reshape(-1, 2) ** 2) * 2))
    ws.markers = {layout.base_id: {"role": "base", "center_mm": list(layout.base_center), "yaw_deg": 0.0,
                                   "size_mm": layout.base_size}}
    for k, mid in enumerate(table):
        x, y, yaw = p[6 + 3 * k: 9 + 3 * k]
        ws.markers[mid] = {"role": "table", "center_mm": [float(x), float(y)],
                           "yaw_deg": float((yaw + 180) % 360 - 180), "size_mm": layout.table_size}
    per = ws.reprojection(obs, ws.marker_points(layout))
    for mid, e in per.items():
        ws.markers[mid]["reproj_px"] = round(e, 3)
    return ws


def locate(found: dict[int, np.ndarray], ws: Workspace, layout: MarkerLayout, min_markers: int = 1) -> dict:
    """Re-estimate the camera pose from the surveyed markers visible now. Updates ws in place
    and returns how much the camera moved since the saved pose."""
    pts = ws.marker_points(layout)
    use = [i for i in found if i in pts]
    if len(use) < min_markers:
        raise RuntimeError(f"only {len(use)} known markers visible (need {min_markers})")
    obj = np.concatenate([pts[i] for i in use])
    img = np.concatenate([found[i] for i in use])
    C0, R0 = ws.camera_position(), ws.R
    rvec, tvec = _pnp(obj, img, ws.K, ws.dist)       # fresh solve: robust if the camera moved a lot
    ws.rvec, ws.tvec = rvec, tvec
    per = ws.reprojection({i: found[i] for i in use}, pts)
    ws.rms_px = float(np.sqrt(np.mean(np.square(list(per.values())))))
    dR = ws.R @ R0.T
    return {"markers": use, "rms_px": ws.rms_px, "per_marker_px": per,
            "moved_mm": float(np.linalg.norm(ws.camera_position() - C0)),
            "rotated_deg": float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))}


# ---------------------------------------------------------------------------- drawing
def visible_area(ws: Workspace, z: float = 0.0, margin: float = 0.0) -> tuple[float, float, float, float]:
    """Bounding box (xmin, xmax, ymin, ymax) mm of the table seen by the camera."""
    w, h = ws.image_size
    border = np.array([[u, v] for u in np.linspace(0, w - 1, 9) for v in (0, h - 1)]
                      + [[u, v] for v in np.linspace(0, h - 1, 9) for u in (0, w - 1)])
    p = ws.pixel_to_robot(border, h_obj=z)
    return (p[:, 0].min() - margin, p[:, 0].max() + margin, p[:, 1].min() - margin, p[:, 1].max() + margin)


class GridOverlay:
    """Virtual table grid (thin every `minor` mm, thick every `major` mm) projected through the
    calibrated camera, lens distortion included. Projected once, drawn on every frame."""

    def __init__(self, ws: Workspace, minor: float = 10.0, major: float = 50.0, z: float = 0.0):
        self.ws, self.minor, self.major, self.z = ws, minor, major, z
        x0, x1, y0, y1 = visible_area(ws, z)
        x0, y0 = np.floor(x0 / major) * major, np.floor(y0 / major) * major
        x1, y1 = np.ceil(x1 / major) * major, np.ceil(y1 / major) * major
        self.lines = []           # (pixel polyline, is_major)
        self.labels = []          # (pixel, text)
        for x in np.arange(x0, x1 + 0.1, minor):
            ys = np.linspace(y0, y1, 40)
            self._add(np.c_[np.full_like(ys, x), ys, np.full_like(ys, z)], abs(x / major - round(x / major)) < 1e-6)
        for y in np.arange(y0, y1 + 0.1, minor):
            xs = np.linspace(x0, x1, 40)
            self._add(np.c_[xs, np.full_like(xs, y), np.full_like(xs, z)], abs(y / major - round(y / major)) < 1e-6)
        for x in np.arange(x0, x1 + 0.1, major):
            for y in np.arange(y0, y1 + 0.1, major):
                if (x % (2 * major) == 0) and (y % (2 * major) == 0):
                    self.labels.append((ws.robot_to_pixel([[x, y, z]])[0], f"{x:.0f},{y:.0f}"))
        o = ws.robot_to_pixel([[0, 0, z], [100, 0, z], [0, 100, z]])
        self.axes = o

    def _add(self, pts, major):
        uv = self.ws.robot_to_pixel(pts)
        w, h = self.ws.image_size
        keep = (uv[:, 0] > -w) & (uv[:, 0] < 2 * w) & (uv[:, 1] > -h) & (uv[:, 1] < 2 * h)
        if keep.sum() > 1:
            self.lines.append((uv[keep], major))

    def draw(self, img, scale: float = 1.0):
        """scale = displayed image width / calibrated width (e.g. a 1280 stream vs 1920 calib)."""
        import cv2

        minor_layer = img.copy()
        for uv, major in self.lines:
            if not major:
                cv2.polylines(minor_layer, [np.round(uv * scale).astype(np.int32)], False, (200, 200, 200), 1,
                              cv2.LINE_AA)
        cv2.addWeighted(minor_layer, 0.5, img, 0.5, 0, img)
        for uv, major in self.lines:
            if major:
                cv2.polylines(img, [np.round(uv * scale).astype(np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)
        for p, t in self.labels:
            q = tuple(np.round(p * scale).astype(int))
            cv2.putText(img, t, (q[0] + 3, q[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * max(scale, 0.6),
                        (255, 255, 0), 1, cv2.LINE_AA)
        o = np.round(self.axes * scale).astype(int)
        cv2.arrowedLine(img, tuple(o[0]), tuple(o[1]), (0, 0, 255), 3, tipLength=0.15)   # +X red
        cv2.arrowedLine(img, tuple(o[0]), tuple(o[2]), (0, 255, 0), 3, tipLength=0.15)   # +Y green
        return img
