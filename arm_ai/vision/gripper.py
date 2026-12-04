"""Claw and object detection by COLOR (no printed markers needed).

Claw: a small ball of colored plasticine (default blue) on each fingertip. The camera finds the
two blobs; their midpoint is the claw tip and the line between them its opening direction. A
color blob gives only a RAY (no size-based depth like an ArUco), so its height comes from the
arm model (forward kinematics of the commanded angles) or from the task (e.g. touching the table).

Objects: HSV color threshold + contours → centroid and orientation. `Detector` is the interface
(a callable image → list[Detection]) that a YOLO model can replace later (arm_ai.vision.detectors).

OpenCV HSV ranges: H 0-179, S 0-255, V 0-255.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Plasticine is vivid: high saturation AND brightness. The brightness floor matters: black
# plastic, dark servos and shadows have a bluish hue (H ~105) at low brightness (V ~100).
COLORS = {                       # (low, high) HSV; red wraps around H = 0 → two ranges
    "blue": [((92, 170, 140), (125, 255, 255))],
    "green": [((40, 120, 110), (85, 255, 255))],
    "red": [((0, 150, 110), (8, 255, 255)), ((170, 150, 110), (179, 255, 255))],
    "yellow": [((20, 120, 140), (34, 255, 255))],
}


@dataclass
class Blob:
    uv: np.ndarray          # centroid, px
    area: float             # px²
    angle_deg: float        # orientation of the long side (image frame, minAreaRect)
    size: tuple[float, float]
    contour: np.ndarray


def color_mask(img, color: str | list = "blue"):
    import cv2

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ranges = COLORS[color] if isinstance(color, str) else color
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def color_blobs(img, color="blue", min_area: float = 25, max_area: float = 1e6) -> list[Blob]:
    """Connected blobs of one color, biggest first."""
    import cv2

    contours, _ = cv2.findContours(color_mask(img, color), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in contours:
        a = cv2.contourArea(c)
        if not (min_area <= a <= max_area):
            continue
        m = cv2.moments(c)
        (_, _), (w, h), ang = cv2.minAreaRect(c)
        if w < h:
            ang += 90
        out.append(Blob(np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]]), a, float(ang % 180),
                        (max(w, h), min(w, h)), c))
    return sorted(out, key=lambda b: -b.area)


@dataclass
class ClawObs:
    tips: list[np.ndarray]     # px, one or two fingertip blobs
    center: np.ndarray         # px, midpoint (= one tip if only one is visible)
    opening_px: float          # distance between the tips in the image (0 if one tip)

    def to_robot(self, ws, z_mm: float) -> tuple[np.ndarray, float | None]:
        """(x, y, z) mm of the claw tip on the plane z = z_mm, and the opening direction (deg,
        robot frame, 0 = along +X) when both tips are visible."""
        c = ws.pixel_to_robot(self.center[0], self.center[1], z_mm)
        if len(self.tips) < 2:
            return c, None
        a, b = (ws.pixel_to_robot(t[0], t[1], z_mm) for t in self.tips)
        return c, float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])) % 180)


def detect_claw(img, color="blue", min_area: float = 25, max_gap_px: float = 200,
                near: np.ndarray | None = None, near_px: float = 250) -> ClawObs | None:
    """The fingertip blobs. near: expected pixel (e.g. the model's prediction) to ignore
    same-colored things elsewhere on the table."""
    blobs = color_blobs(img, color, min_area)
    if near is not None:
        blobs = [b for b in blobs if np.linalg.norm(b.uv - near) < near_px]
    if not blobs:
        return None
    a = blobs[0]
    partner = next((b for b in blobs[1:] if np.linalg.norm(b.uv - a.uv) < max_gap_px
                    and b.area > 0.25 * a.area), None)
    if partner is None:
        return ClawObs([a.uv], a.uv.copy(), 0.0)
    return ClawObs([a.uv, partner.uv], (a.uv + partner.uv) / 2, float(np.linalg.norm(a.uv - partner.uv)))


# ---------------------------------------------------------------------------- objects
@dataclass
class Detection:
    cls: str
    uv: np.ndarray           # px centroid
    angle_deg: float         # long-side orientation in the image
    area: float
    box: tuple               # (x, y, w, h) px
    score: float = 1.0


class ColorObjectDetector:
    """Objects by color: {class name: color name or HSV ranges}. Same call signature a YOLO
    detector would have: detector(image) → list[Detection]."""

    def __init__(self, classes: dict, min_area: float = 300, max_area: float = 2e5):
        self.classes, self.min_area, self.max_area = classes, min_area, max_area

    def __call__(self, img) -> list[Detection]:
        import cv2

        out = []
        for name, color in self.classes.items():
            for b in color_blobs(img, color, self.min_area, self.max_area):
                out.append(Detection(name, b.uv, b.angle_deg, b.area, cv2.boundingRect(b.contour)))
        return out
