"""Workspace calibration WITHOUT printed markers: a round plate of known diameter, photographed
at several places on the table, plus the two top corners of the robot's square base.

Why it works:
  - A circle of known size seen by a calibrated camera tells how far away it is (its apparent
    size) and where it is. The SAME plate at 5-6 places spread over the table gives points of
    one plane (the plate rims): that fixes the table's height and tilt under the camera. The
    fit back-projects every rim edge pixel onto the candidate plane and asks each rim to be a
    circle of the known radius; least squares does the rest.
  - The square base's two front corners where it touches the table (clicked) give the robot's
    origin (the square's center) and its forward direction (perpendicular to the front edge).
  - A plate placed straight in front of the arm only CHECKS the direction (an eye placement is
    a few degrees off; the base edge is better). The servo's own zero is refined later by
    moving the arm and watching the claw (part 4).

Units: mm. Frames as in config/vision.yaml (robot: base axis on the table, +X forward, +Y left).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arm_ai.vision.workspace import Workspace, _lm


# ---------------------------------------------------------------------------- detection
@dataclass
class PlateView:
    center: np.ndarray          # px, ellipse center
    radius_px: float            # mean radius
    edge: np.ndarray            # (N, 2) px, rim edge points (outliers removed)
    rms_px: float               # ellipse fit residual


def detect_plate(img, min_r: float = 60, max_r: float = 300, hint=None, s_max: int = 40,
                 v_min: int = 160) -> PlateView | None:
    """The plate's OUTER rim: a bright, colorless round blob, refined with radial edge search.
    s_max: max saturation (0-255) of the plate. Worn / sun-bleached wood is ~70, a white-pink
    plate ~10: keep it well below the wood. hint: (u, v) px near the plate."""
    import cv2

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = ((hsv[..., 1] < s_max) & (hsv[..., 2] > v_min)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    h, w = gray.shape
    best, best_score = None, -1.0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        r = np.sqrt(area / np.pi)
        if not (min_r <= r <= max_r) or x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue                               # touching the border = not a whole plate
        roundness = area / (np.pi * (max(bw, bh) / 2) ** 2)
        if roundness < 0.75 or min(bw, bh) / max(bw, bh) < 0.85:
            continue
        score = roundness
        if hint is not None:
            score -= np.linalg.norm(cent[i] - hint) / max(w, h)
        if score > best_score:
            best, best_score = (cent[i], (bw + bh) / 4), score
    if best is None:
        return None
    # Edge image = brightness minus color: the plate is bright AND colorless, the table is
    # colored. On sun-bleached wood brightness alone differs by ~20 levels, this by ~80.
    feat = np.clip(gray.astype(np.int16) - hsv[..., 1].astype(np.int16), 0, 255).astype(np.uint8)
    return refine_rim(feat, np.asarray(best[0], float), float(best[1]))


def refine_rim(gray, c0: np.ndarray, r0: float, n_rays: int = 180) -> PlateView | None:
    """Radial search for the high → low transition (rim → table/shadow) of `gray` (any
    single-channel image where the plate is high) around c0, then an ellipse fit with outlier
    rejection, repeated once from the refined center."""
    import cv2

    g = cv2.GaussianBlur(gray, (5, 5), 1.2).astype(np.float32)
    c, r = c0, r0
    for _ in range(2):
        pts = []
        for a in np.linspace(0, 2 * np.pi, n_rays, endpoint=False):
            d = np.array([np.cos(a), np.sin(a)])
            s = np.arange(0.75 * r, 1.3 * r, 0.5)
            p = c + s[:, None] * d
            ok = (p[:, 0] >= 1) & (p[:, 0] < g.shape[1] - 2) & (p[:, 1] >= 1) & (p[:, 1] < g.shape[0] - 2)
            if ok.sum() < 10:
                continue
            p, s = p[ok], s[ok]
            prof = cv2.remap(g, p[:, 0:1].astype(np.float32), p[:, 1:2].astype(np.float32), cv2.INTER_LINEAR).ravel()
            drop = prof[:-2] - prof[2:]                # outward intensity drop
            k = int(np.argmax(drop))
            if drop[k] < 12:
                continue
            # sub-pixel: parabola through the peak
            if 0 < k < len(drop) - 1:
                y0, y1, y2 = drop[k - 1], drop[k], drop[k + 1]
                k = k + 0.5 * (y0 - y2) / max(y0 - 2 * y1 + y2, -1e9) if (y0 - 2 * y1 + y2) < 0 else k
            pts.append(c + (s[0] + (k + 1) * 0.5) * d)
        if len(pts) < n_rays * 0.4:
            return None
        pts = np.array(pts)
        for _ in range(3):                              # drop points off the ellipse (shadow, glare)
            (cx, cy), (A, B), ang = cv2.fitEllipse(pts.astype(np.float32))
            res = _ellipse_residual(pts, (cx, cy), (A, B), ang)
            keep = np.abs(res) < max(2.5 * np.median(np.abs(res)), 1.0)
            if keep.all() or keep.sum() < 30:
                break
            pts = pts[keep]
        c, r = np.array([cx, cy]), (A + B) / 4
    return PlateView(c, r, pts, float(np.sqrt(np.mean(res[keep] ** 2))))


def _ellipse_residual(pts, center, axes, angle_deg):
    """Approximate signed distance (px) of points to an ellipse."""
    t = np.radians(angle_deg)
    R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    q = (pts - center) @ R.T
    a, b = axes[0] / 2, axes[1] / 2
    rho = np.sqrt((q[:, 0] / a) ** 2 + (q[:, 1] / b) ** 2)
    return (rho - 1) * np.sqrt(a * b)


# ---------------------------------------------------------------------------- geometry
def _rays(K, dist, uv):
    import cv2

    n = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    return np.c_[n, np.ones(len(n))]


def _normal(ax, ay):
    """Plane normal (pointing at the camera) from two small tilt angles."""
    import cv2

    R = cv2.Rodrigues(np.array([ax, ay, 0.0]))[0]
    return R @ np.array([0.0, 0.0, -1.0])


def _basis(n):
    e1 = np.cross(n, [0.0, 1.0, 0.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(n, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


@dataclass
class RimPlane:
    n: np.ndarray            # unit normal in the camera frame, pointing at the camera
    D: float                 # camera → rim plane distance (mm)
    centers: np.ndarray      # (N, 3) rim centers, camera frame (mm)
    rms_mm: float            # how round the back-projected rims are
    per_plate_mm: np.ndarray

    def point(self, ray, height_above_rim: float = 0.0) -> np.ndarray:
        """Ray ∩ the plane parallel to the rims, height_above_rim above them (camera frame)."""
        lam = -(self.D - height_above_rim) / (self.n @ ray)
        return lam * ray


def fit_rim_plane(K, dist, views: list[PlateView], radius_mm: float) -> RimPlane:
    """All rims lie on one plane (same plate, same table). Unknowns: the plane (tilt 2 + distance
    1) and each rim center on it (2 each). Residual: back-projected rim point's distance to its
    center minus the radius, in mm."""
    rays = [_rays(K, dist, v.edge) for v in views]
    f = K[0, 0]
    D0 = float(np.median([f * radius_mm / v.radius_px for v in views]))
    n0 = _normal(0.0, 0.0)
    e1, e2 = _basis(n0)
    init = []
    for v in views:
        c = _rays(K, dist, [v.center])[0]
        P = -D0 / (n0 @ c) * c
        init += [(P + D0 * n0) @ e1, (P + D0 * n0) @ e2]

    def residuals(p):
        n = _normal(p[0], p[1])
        D = p[2]
        b1, b2 = _basis(n)
        out = []
        for k, r in enumerate(rays):
            C = -D * n + p[3 + 2 * k] * b1 + p[4 + 2 * k] * b2
            lam = -D / (r @ n)
            P = lam[:, None] * r
            out.append(np.linalg.norm(P - C, axis=1) - radius_mm)
        return np.concatenate(out)

    p, res = _lm(residuals, np.r_[0.0, 0.0, D0, init], iters=100)
    n, D = _normal(p[0], p[1]), p[2]
    b1, b2 = _basis(n)
    centers = np.array([-D * n + p[3 + 2 * k] * b1 + p[4 + 2 * k] * b2 for k in range(len(views))])
    per, i = [], 0
    for r in rays:
        per.append(float(np.sqrt(np.mean(res[i:i + len(r)] ** 2))))
        i += len(r)
    return RimPlane(n, float(D), centers, float(np.sqrt(np.mean(res ** 2))), np.array(per))


def robot_frame(K, dist, plane: RimPlane, rim_height: float, base_left_px, base_right_px, base_size: float,
                image_size, corner_height: float = 0.0) -> tuple[Workspace, dict]:
    """Robot frame from the two FRONT corners of the square base (front = the side facing the
    work area; left / right as seen in the image). By default the corners where the base
    TOUCHES the table (height 0): seen from above and in front, the base's front face is
    visible and its outer corners are exactly those, so the base's height does not matter."""
    import cv2

    n = plane.n                                       # up (robot +Z), camera frame
    TL, TR = (plane.point(_rays(K, dist, [p])[0], corner_height - rim_height) for p in (base_left_px, base_right_px))
    e = TR - TL
    e -= (e @ n) * n
    Y = -e / np.linalg.norm(e)                        # robot's left = from right corner to left corner
    X = np.cross(Y, n)
    mid = (TL + TR) / 2
    if (plane.centers.mean(axis=0) - mid) @ X < 0:    # corners clicked the other way round
        X, Y = -X, -Y
    O = mid - (base_size / 2) * X - corner_height * n  # square center, on the table
    R_cr = np.c_[X, Y, n]                             # robot axes in camera coordinates
    rvec = cv2.Rodrigues(R_cr)[0].ravel()
    ws = Workspace(K, dist, rvec, O, image_size)
    info = {"base_edge_mm": float(np.linalg.norm(TR - TL)),
            "plates_robot_mm": [(R_cr.T @ (c - rim_height * n - O)).round(1).tolist() for c in plane.centers]}
    return ws, info
