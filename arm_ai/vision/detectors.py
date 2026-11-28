"""Object detectors. Both return a list of Detection in pixel coordinates.

- ClassicBallDetector: white, round blob (threshold + circularity). No training. Good to
  start, and to pre-label images for YOLO (scripts/collect_dataset.py).
- YoloDetector: Ultralytics YOLO trained on your own images (scripts/train_yolo.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    cls: str
    u: float          # center, px
    v: float
    w: float          # box size, px
    h: float
    conf: float = 1.0

    @property
    def uv(self) -> np.ndarray:
        return np.array([self.u, self.v])


class ClassicBallDetector:
    """Bright, low-saturation, round blobs. Put the arm on a dark / colored table mat."""

    def __init__(self, min_area: int = 150, max_area: int = 60_000, min_circularity: float = 0.72,
                 v_min: int = 140, s_max: int = 60):
        self.min_area, self.max_area = min_area, max_area
        self.min_circ, self.v_min, self.s_max = min_circularity, v_min, s_max

    def mask(self, image):
        import cv2

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (0, 0, self.v_min), (180, self.s_max, 255))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

    def __call__(self, image) -> list[Detection]:
        import cv2

        contours, _ = cv2.findContours(self.mask(image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours:
            a = cv2.contourArea(c)
            if not (self.min_area <= a <= self.max_area):
                continue
            p = cv2.arcLength(c, True)
            circ = 4 * np.pi * a / (p * p + 1e-9)
            if circ < self.min_circ:
                out += self._split(c)  # maybe several touching balls
                continue
            x, y, w, h = cv2.boundingRect(c)
            if not 0.6 < w / h < 1.6:
                continue
            (u, v), _ = cv2.minEnclosingCircle(c)
            out.append(Detection("ball", float(u), float(v), float(w), float(h), float(min(circ, 1.0))))
        return out

    def _split(self, contour, max_balls: int = 4) -> list[Detection]:
        """Touching balls form one blob: find the circles inside it with a distance transform
        (each peak = one ball center, its value = the radius)."""
        import cv2

        x, y, w, h = cv2.boundingRect(contour)
        m = np.zeros((h + 2, w + 2), np.uint8)
        cv2.drawContours(m, [contour - [x - 1, y - 1]], -1, 255, -1)
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        r0 = float(dist.max())
        out = []
        for _ in range(max_balls):
            r = float(dist.max())
            if r < 0.75 * r0 or np.pi * r * r < self.min_area:
                break
            v, u = np.unravel_index(np.argmax(dist), dist.shape)
            # the circle must fill most of the blob around it (rejects long thin shapes)
            disk = np.zeros_like(m)
            cv2.circle(disk, (int(u), int(v)), int(r), 255, -1)
            fill = np.count_nonzero(disk & m) / max(np.count_nonzero(disk), 1)
            if fill > 0.9:
                out.append(Detection("ball", float(u + x - 1), float(v + y - 1), 2 * r, 2 * r, 0.6))
            cv2.circle(dist, (int(u), int(v)), int(1.6 * r), 0, -1)
        return out


class YoloDetector:
    def __init__(self, weights: str, conf: float = 0.5, device: str | None = None):
        from ultralytics import YOLO  # pip install -r requirements-vision.txt

        self.model = YOLO(weights)
        self.conf = conf
        self.device = device or _best_device()

    def __call__(self, image) -> list[Detection]:
        r = self.model.predict(image, conf=self.conf, device=self.device, verbose=False)[0]
        names = r.names
        out = []
        for (u, v, w, h), c, k in zip(r.boxes.xywh.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                      r.boxes.cls.cpu().numpy().astype(int)):
            out.append(Detection(names[k], float(u), float(v), float(w), float(h), float(c)))
        return out


def _best_device() -> str:
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"          # Apple Silicon GPU
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def make_detector(cfg: dict):
    d = cfg.get("detector", {})
    if d.get("type", "classic") == "yolo":
        from arm_ai.paths import ROOT

        return YoloDetector(str(ROOT / d["weights"]), conf=d.get("conf", 0.5))
    return ClassicBallDetector(v_min=d.get("v_min", 140), s_max=d.get("s_max", 60))
