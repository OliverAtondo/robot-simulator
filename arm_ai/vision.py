"""Overhead orthographic camera + object detectors (YOLO, or a ground-truth oracle).

The scene camera `overhead` (models/pick_place.xml) looks straight down with an
orthographic projection, so a pixel maps linearly to floor coordinates: no depth or
perspective correction is needed to turn a bounding box into an (x, y) pick point.

Detectors return a list of `Detection` with the class, confidence, pixel box and the
world (x, y) of the box center:

- `YoloDetector`: a trained Ultralytics YOLO model (see tools/make_yolo_dataset.py and
  scripts/train_yolo.py).
- `OracleDetector`: perfect detections from MuJoCo's segmentation render. Used to label
  the training dataset and to test the pipeline without a trained model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

CLASSES = ("red_cube", "green_cube", "red_tray", "green_tray")
CAMERA_NAME = "overhead"


@dataclass
class Detection:
    label: str                 # one of CLASSES
    conf: float
    box: np.ndarray            # pixel box (x1, y1, x2, y2)
    xy: np.ndarray             # world (x, y) of the box center

    @property
    def color(self) -> str:
        return self.label.split("_")[0]

    @property
    def is_cube(self) -> bool:
        return self.label.endswith("_cube")


def body_class(name: str) -> str | None:
    """Class of a scene body: cube_red_0 -> red_cube, tray_green -> green_tray."""
    parts = name.split("_")
    if len(parts) >= 2 and parts[0] in ("cube", "tray") and parts[1] in ("red", "green"):
        return f"{parts[1]}_{parts[0]}"
    return None


class OverheadCamera:
    """Renders the overhead camera and converts between pixels and world coordinates."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, name: str = CAMERA_NAME,
                 width: int = 640, height: int = 480):
        self.model, self.data = model, data
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0  # hide sites (TCP marker, etc.): a real camera does not see them
        self.cam_id = model.camera(name).id
        if model.cam_projection[self.cam_id] != mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC:
            raise ValueError(f"camera '{name}' must use projection=\"orthographic\"")
        self.width, self.height = width, height
        g = model.vis.global_
        g.offwidth, g.offheight = max(g.offwidth, width), max(g.offheight, height)
        self._rgb = mujoco.Renderer(model, height, width)
        self._seg = None

    def close(self):
        self._rgb.close()
        if self._seg is not None:
            self._seg.close()

    # ------------------------------------------------------------------ rendering
    def render(self) -> np.ndarray:
        """RGB image (H, W, 3) uint8 of the current state (call mj_forward first)."""
        self._rgb.update_scene(self.data, camera=self.cam_id, scene_option=self.opt)
        return self._rgb.render()

    def render_segmentation(self) -> np.ndarray:
        """(H, W) array with the geom id seen at each pixel (-1 = nothing / not a geom)."""
        if self._seg is None:
            self._seg = mujoco.Renderer(self.model, self.height, self.width)
            self._seg.enable_segmentation_rendering()
        self._seg.update_scene(self.data, camera=self.cam_id, scene_option=self.opt)
        seg = self._seg.render()
        ids = seg[..., 0].astype(np.int64)
        ids[seg[..., 1] != mujoco.mjtObj.mjOBJ_GEOM] = -1
        return ids

    # ------------------------------------------------------------------ geometry
    def _frame(self):
        pos = self.data.cam_xpos[self.cam_id]
        R = self.data.cam_xmat[self.cam_id].reshape(3, 3)  # columns: camera x, y, z axes
        half_h = self.model.cam_fovy[self.cam_id] / 2       # orthographic: fovy = height in m
        half_w = half_h * self.width / self.height
        return pos, R, half_w, half_h

    def world_to_pixel(self, p: np.ndarray) -> np.ndarray:
        """World point(s) (..., 3) -> pixel coordinates (..., 2) as (u right, v down)."""
        pos, R, half_w, half_h = self._frame()
        rel = np.asarray(p) - pos
        a, b = rel @ R[:, 0], rel @ R[:, 1]
        u = (a / half_w + 1) / 2 * self.width
        v = (1 - b / half_h) / 2 * self.height
        return np.stack([u, v], axis=-1)

    def pixel_to_world(self, uv: np.ndarray, z: float = 0.0) -> np.ndarray:
        """Pixel (u, v) -> world point on the horizontal plane at height z."""
        pos, R, half_w, half_h = self._frame()
        u, v = np.asarray(uv, dtype=float)[..., 0], np.asarray(uv, dtype=float)[..., 1]
        a = (2 * u / self.width - 1) * half_w
        b = (1 - 2 * v / self.height) * half_h
        origin = pos + a[..., None] * R[:, 0] + b[..., None] * R[:, 1]
        t = (origin[..., 2] - z) / R[2, 2]            # move along the viewing ray (-z_cam)
        return origin - t[..., None] * R[:, 2]

    def box_center_xy(self, box) -> np.ndarray:
        x1, y1, x2, y2 = box
        return self.pixel_to_world(np.array([(x1 + x2) / 2, (y1 + y2) / 2]))[:2]


class OracleDetector:
    """Perfect detections from the segmentation render (ground truth).

    A cube or tray is reported when at least `min_visible` of its projected area is
    visible (the arm can hide objects from the camera)."""

    def __init__(self, camera: OverheadCamera, min_visible: float = 0.4):
        self.camera, self.min_visible = camera, min_visible
        m = camera.model
        self.objects: dict[int, tuple[str, list[int]]] = {}   # body id -> (class, geom ids)
        for b in range(m.nbody):
            cls = body_class(m.body(b).name)
            if cls:
                geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
                self.objects[b] = (cls, geoms)
        self.geom_body = np.full(m.ngeom + 1, -1)
        for b, (_, geoms) in self.objects.items():
            self.geom_body[geoms] = b

    def _expected_area(self, body: int) -> float:
        """Projected area (pixels) of the body's bounding box, seen from above."""
        cam, d = self.camera, self.camera.data
        _, geoms = self.objects[body]
        pts = []
        for g in geoms:
            size = cam.model.geom_size[g]
            R = d.geom_xmat[g].reshape(3, 3)
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            pts.append(d.geom_xpos[g] + (corners * size) @ R.T)
        uv = cam.world_to_pixel(np.concatenate(pts))
        (u0, v0), (u1, v1) = uv.min(0), uv.max(0)
        return max((u1 - u0) * (v1 - v0), 1.0)

    def detect(self, image=None) -> list[Detection]:
        ids = self.camera.render_segmentation()
        bodies = self.geom_body[ids]  # -1 where background / non-target geoms
        out = []
        for b, (cls, _) in self.objects.items():
            vs, us = np.nonzero(bodies == b)
            if len(us) == 0:
                continue
            area = (us.max() - us.min() + 1) * (vs.max() - vs.min() + 1)
            if area < self.min_visible * self._expected_area(b):
                continue
            box = np.array([us.min(), vs.min(), us.max() + 1, vs.max() + 1], dtype=float)
            out.append(Detection(cls, 1.0, box, self.camera.box_center_xy(box)))
        return out


class YoloDetector:
    """Ultralytics YOLO model trained on the overhead camera images."""

    def __init__(self, camera: OverheadCamera, weights: str | Path, conf: float = 0.5,
                 device: str | None = None):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise ImportError("YOLO needs the 'ultralytics' package: pip install ultralytics") from e
        self.camera, self.conf, self.device = camera, conf, device
        self.model = YOLO(str(weights))

    def detect(self, image: np.ndarray | None = None) -> list[Detection]:
        if image is None:
            image = self.camera.render()
        # Ultralytics expects numpy images in BGR order
        res = self.model.predict(image[..., ::-1], conf=self.conf, imgsz=max(image.shape[:2]),
                                 device=self.device, verbose=False)[0]
        names = res.names
        out = []
        for box, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                             res.boxes.cls.cpu().numpy().astype(int)):
            label = names[k]
            if label in CLASSES:
                out.append(Detection(label, float(c), box, self.camera.box_center_xy(box)))
        return out


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Copy of the RGB image with the boxes drawn (needs OpenCV, installed with ultralytics)."""
    import cv2

    img = np.ascontiguousarray(image[..., ::-1])  # to BGR for OpenCV
    colors = {"red": (40, 40, 230), "green": (40, 170, 40)}
    for det in detections:
        x1, y1, x2, y2 = det.box.astype(int)
        col = colors[det.color]
        thick = 2 if det.is_cube else 1
        cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
        cv2.putText(img, f"{det.label} {det.conf:.2f}", (x1, max(y1 - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    return img  # BGR
