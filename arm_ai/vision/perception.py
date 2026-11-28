"""Perception: image → ball/plate positions in the table frame.

CameraPerception  real iPhone camera + ArUco markers on the table
SimPerception     renders a MuJoCo camera and runs the SAME detector + geometry, so the
                  whole vision pipeline can be tested without hardware.
"""

from __future__ import annotations

import numpy as np

from arm_ai.task import Observation
from arm_ai.vision.geometry import CameraModel, MarkerLocalizer


def detections_to_table(dets, cam: CameraModel, cfg: dict) -> Observation:
    d = cfg.get("detector", {})
    ball_cls, plate_cls = d.get("ball_class", "ball"), d.get("plate_class", "plate")
    r = cfg["ball"]["diameter"] / 2
    obs = Observation()
    balls = [x for x in dets if x.cls == ball_cls]
    plates = [x for x in dets if x.cls == plate_cls]
    if balls:
        pts = cam.pixel_to_plane([b.uv for b in balls], z=r)
        C, f = cam.position(), cam.K[0, 0]
        for b, p in zip(balls, pts):
            # size check: a white plate or a reflection is not 5 cm wide where it appears
            expected = f * 2 * r / np.linalg.norm(p - C)
            if 0.6 < max(b.w, b.h) / expected < 1.6:
                obs.balls.append(p[:2])
    for i, p in enumerate(plates):
        obs.plates[f"det{i}"] = cam.pixel_to_plane(p.uv, z=0.0)[0][:2]
    return obs


class CameraPerception:
    def __init__(self, cfg: dict, cap, detector, cam: CameraModel):
        self.cfg, self.cap, self.detector, self.cam = cfg, cap, detector, cam
        self.localizer = MarkerLocalizer(cfg)
        self.last_rms = np.inf

    def observe(self) -> Observation:
        from arm_ai.vision import read_frame

        frame = read_frame(self.cap)
        ok, rms, _ = self.localizer.locate(frame, self.cam)
        if ok:
            self.last_rms = rms
        elif not self.cam.located:
            raise RuntimeError("Table markers not visible: cannot locate the camera")
        obs = detections_to_table(self.detector(frame), self.cam, self.cfg)
        obs.image = frame
        return obs


def mujoco_camera_model(model, data, cam_name: str, width: int, height: int, origin_xy) -> CameraModel:
    """Exact CameraModel of a MuJoCo camera, expressed in the table frame (origin_xy = base axis)."""
    import cv2

    cid = model.camera(cam_name).id
    fovy = np.radians(model.cam_fovy[cid])
    f = (height / 2) / np.tan(fovy / 2)
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
    R_mj = data.cam_xmat[cid].reshape(3, 3)           # columns: camera x, y, z (looks along -z)
    R_cv = R_mj @ np.diag([1.0, -1.0, -1.0])          # OpenCV: y down, z forward
    C = data.cam_xpos[cid] - np.r_[origin_xy, 0.0]
    Rt = R_cv.T
    rvec = cv2.Rodrigues(Rt)[0]
    tvec = (-Rt @ C).reshape(3, 1)
    return CameraModel(K, np.zeros(5), rvec, tvec)


class SimPerception:
    def __init__(self, cfg: dict, sim, detector, origin_xy, cam_name: str = "task_cam",
                 width: int = 1280, height: int = 720):
        import mujoco

        self.cfg, self.sim, self.detector = cfg, sim, detector
        self.renderer = mujoco.Renderer(sim.model, height, width)
        self.cam_name, self.size, self.origin = cam_name, (width, height), np.asarray(origin_xy)

    def observe(self) -> Observation:
        import cv2

        self.renderer.update_scene(self.sim.data, camera=self.cam_name)
        frame = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        cam = mujoco_camera_model(self.sim.model, self.sim.data, self.cam_name, *self.size, self.origin)
        obs = detections_to_table(self.detector(frame), cam, self.cfg)
        obs.image = frame
        return obs
