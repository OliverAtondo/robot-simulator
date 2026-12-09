"""The task: "meter <objeto>" (table → basket) and "sacar <objeto>" (basket → a free spot on the table).

Vision only finds the objects and the basket (before) and checks the scene (after); the arm is
driven by its kinematic model and the grasp planner (dart/grasp.py). Every motion is checked
before anything is sent: servo ranges, load ≤ 9 kg·cm, claw above the table, claw outside the
basket walls / posts, fingertips clear of the objects. The gripper closes to the object's width
minus a small squeeze (≤ 110.5); the ESP32 also stops it if the pad pressure exceeds its limit.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .detector import Detector, load_objects
from .grasp import Basket, GraspError, GraspPlanner, plan_release_in_basket, plan_release_on_table, rect_poly
from .ik import IK, IKError
from .kinematics import Arm
from .motion import Motion, MotionStopped

REST_Q = np.radians([0, 15, -30, 25, 0])      # folded up, out of the camera's way
SNAP = Path(__file__).resolve().parent.parent / "snapshots"


class TaskError(RuntimeError):
    pass


def resolve(name, cfg):
    n = name.strip().lower().replace("_", " ")
    for key, spec in cfg["objects"].items():
        if n == key.replace("_", " ") or n in [a.lower() for a in spec.get("names", [])]:
            return key
    raise TaskError(f"unknown object '{name}'. Known: {', '.join(cfg['objects'])}")


class Task:
    def __init__(self, ws, camera=None, bridge=None, max_speed=8.0, dry=False):
        self.arm = Arm()
        self.ik = IK(self.arm)
        self.ws, self.camera, self.bridge = ws, camera, bridge
        self.motion = Motion(self.ik, bridge, max_speed)
        self.det = Detector(ws)
        self.cfg = load_objects()
        self.planner = GraspPlanner(self.ik, self.cfg)
        self.dry = dry
        self.basket = None
        self.manual_basket = None
        SNAP.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ state
    def current(self):
        if self.bridge is None:
            return REST_Q.copy(), 90.0
        pos = self.bridge.report()["pos"]
        return self.arm.from_servo(pos[:5]), float(pos[5])

    def arm_mask(self, q, shape, grow=45):
        """Image pixels covered by the arm at pose q (so it is not taken for an object)."""
        mask = np.zeros(shape[:2], np.uint8)
        joints = np.array([self.arm.to_robot(p) for _, p in self.arm.forward(q)])
        J = self.ws.robot_to_pixel(joints).astype(np.int32)
        for u, v in self.ws.robot_to_pixel(self.arm.surface_points(q)).astype(int):
            cv2.circle(mask, (u, v), grow, 255, -1)
        for a, b in zip(J[:-1], J[1:]):
            cv2.line(mask, tuple(a), tuple(b), 255, 2 * grow)
        return mask

    def set_basket(self, x, y, angle_deg):
        """Basket placed by hand (until YOLO knows it): centre (mm) and the angle of its long side."""
        a = np.radians(angle_deg)
        self.manual_basket = Basket(self.cfg["basket"], (x, y), (np.cos(a), np.sin(a)))
        self.basket = self.manual_basket

    # ------------------------------------------------------------------ vision
    def scene(self, img=None, save=True):
        q, _ = self.current()
        if img is None:
            img = self.camera.snapshot()
        dets = self.det.detect(img, exclude=self.arm_mask(q, img.shape))
        baskets = [d for d in dets if d["cls"] == "canasta"]
        objs = [d for d in dets if d["cls"] != "canasta"]
        if baskets:
            b = max(baskets, key=lambda d: d["conf"])
            self.basket = Basket(self.cfg["basket"], b["centre"], (-b["close_dir"][1], b["close_dir"][0]))
        else:                                     # not seen in THIS photo: never reuse an old pose (it gets moved)
            self.basket = self.manual_basket
        for o in objs:
            o["in_basket"] = self.basket is not None and self.basket.contains(o["centre"])
        self.last_dets = dets
        if not save:
            return objs
        vis = img.copy()
        for d in dets:
            cv2.polylines(vis, [d["poly_px"].astype(np.int32)], True, (0, 255, 0) if d["cls"] != "canasta" else (255, 0, 0), 3)
            u, v = d["poly_px"].mean(0).astype(int)
            cv2.putText(vis, f"{d['cls']} {d['conf']:.2f}", (u - 60, v - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imwrite(str(SNAP / time.strftime("scene_%Y%m%d_%H%M%S.jpg")), vis)
        return objs

    def _pick(self, key, objs, inside, near=None):
        cands = [o for o in objs if o["cls"] in (key, "objeto") and bool(o.get("in_basket")) == inside]
        if not cands:
            raise TaskError(f"I do not see '{key}' {'in the basket' if inside else 'on the table'}")
        if near is not None:                      # the one that was clicked (seen again in a fresh photo)
            obj = min(cands, key=lambda o: np.linalg.norm(o["centre"] - np.asarray(near, float)))
            if np.linalg.norm(obj["centre"] - np.asarray(near, float)) > 40:
                raise TaskError(f"'{key}' moved: it is no longer where it was clicked")
        else:
            obj = max(cands, key=lambda o: o["conf"])
        others = [o for o in objs if o is not obj]
        neigh = [(rect_poly(o["centre"], (-o["close_dir"][1], o["close_dir"][0]), o["long"], o["short"]), self._height(o))
                 for o in others]
        return obj, others, neigh

    def _height(self, o):
        """How tall a detected object is (its resting pose from the footprint); unknown class: assume tall."""
        if o["cls"] in self.cfg["objects"]:
            return float(self.planner.infer_pose(o["cls"], o)[1]["height"])
        return 130.0

    def free_spot(self, others, keep=75.0, obj_long=60.0):
        pts = [o["centre"] for o in others] + ([self.basket.c] if self.basket is not None else [])
        for R in (215, 235, 195, 255):
            for th in np.radians([0, -20, 20, -40, 40, -55, 55]):
                p = np.array([R * np.cos(th), R * np.sin(th)])
                if self.basket is not None and np.linalg.norm(p - self.basket.c) < 90 + obj_long / 2 + 20:
                    continue
                if all(np.linalg.norm(p - o) > keep for o in pts):
                    return p
        raise TaskError("no free spot on the table")

    # ------------------------------------------------------------------ actions
    def _execute(self, steps, label):
        q0, g0 = self.current()
        segs = self.motion.plan(q0, g0, steps)
        ok, msg = self.motion.check(segs)
        if ok and self.basket is not None:
            for name, pts, _ in segs:
                if any(self.basket.hits(self.arm.surface_points(q), 3.0) for q, _ in pts[::4]):
                    ok, msg = False, f"{name}: the claw would touch the basket"
                    break
        print(f"  check: {'OK' if ok else 'REJECTED'} ({msg})")
        if not ok:
            raise TaskError(f"{label}: {msg}: nothing sent")
        for name, q, g, _, _ in steps:
            print(f"    {name:14s} servos {np.round(self.arm.channels(q, g)[:6], 1)}")
        if self.dry:
            print("  DRY RUN: nothing moved")
            return
        if self.motion.stop.is_set():
            raise MotionStopped("stopped before moving")
        self.bridge.command("U")
        self.bridge.command(f"S {2 * self.motion.max_speed * 1.4:.0f}")
        self.motion.run(segs)

    def _report(self, key, obj, grasp):
        print(f"{key}: at X {obj['centre'][0]:.0f} Y {obj['centre'][1]:+.0f} mm, seen {obj['short']:.0f} x {obj['long']:.0f}"
              f" → resting '{grasp['pose']}', {grasp['height']:.0f} mm tall")
        print(f"  grasp: TCP {grasp['z']:.0f} mm up{', off-centre ' + str(int(grasp['offset'] * 100)) + ' %' if grasp['offset'] else ''};"
              f" fingers clear by LEFT(pad) {grasp['clear_left']:.0f} / RIGHT {grasp['clear_right']:.0f} mm;"
              f" close to servo {grasp['grip']:.1f}")

    def put_in_basket(self, name, img=None, near=None):
        key = resolve(name, self.cfg)
        objs = self.scene(img)
        if self.basket is None:
            raise TaskError("I do not see the basket")
        obj, others, neigh = self._pick(key, objs, inside=False, near=near)
        gr = self.planner.plan(key, obj, neigh, self.basket, inside_basket=False)
        self._report(key, obj, gr)
        rel = plan_release_in_basket(self.planner, gr, self.basket, self.cfg["objects"][key]["poses"][gr["pose"]]["long"])
        print(f"  release inside the basket, object {rel['fall_mm']:.0f} mm above its floor")
        o = self.cfg["gripper"]["servo_open"]
        steps = [("open + over", gr["q_up"], o, 0.4, 5), ("down", gr["q"], o, 0.4, 2), ("close", gr["q"], gr["grip"], 0.8, 2),
                 ("lift", gr["q_up"], gr["grip"], 0.3, 5), ("over basket", rel["q_over"], gr["grip"], 0.3, 5),
                 ("into basket", rel["q_drop"], gr["grip"], 0.3, 2), ("release", rel["q_drop"], o, 0.6, 2),
                 ("out", rel["q_over"], o, 0.2, 2), ("rest", REST_Q, 90.0, 0.3, 5)]
        self._execute(steps, f"meter {key}")
        return self.after()

    def take_out(self, name, img=None, near=None):
        key = resolve(name, self.cfg)
        objs = self.scene(img)
        if self.basket is None:
            raise TaskError("I do not see the basket")
        obj, others, neigh = self._pick(key, objs, inside=True, near=near)
        gr = self.planner.plan(key, obj, neigh, self.basket, inside_basket=True)
        self._report(key, obj, gr)
        spot = self.free_spot(others, obj_long=self.cfg["objects"][key]["poses"][gr["pose"]]["long"])
        rel = plan_release_on_table(self.planner, gr, spot, obj["close_dir"])
        t = self.arm.tcp(gr["q"])
        q_above = self.ik.solve(t[0], t[1], self.basket.H + 15 + gr["hang"], closing_dir=self.arm.left_dir(gr["q"]), clearance=5)
        o = self.cfg["gripper"]["servo_open"]
        print(f"  → table at X {spot[0]:.0f} Y {spot[1]:+.0f} mm")
        steps = [("over", q_above, o, 0.4, 5), ("down", gr["q"], o, 0.4, 2), ("close", gr["q"], gr["grip"], 0.8, 2),
                 ("lift out", q_above, gr["grip"], 0.3, 2), ("to the table", rel["q_over"], gr["grip"], 0.3, 5),
                 ("put down", rel["q_drop"], gr["grip"], 0.3, 2), ("release", rel["q_drop"], o, 0.5, 2),
                 ("up", rel["q_over"], o, 0.2, 5), ("rest", REST_Q, 90.0, 0.3, 5)]
        self._execute(steps, f"sacar {key}")
        return self.after()

    def after(self):
        if self.dry or self.camera is None:
            return None
        return self.scene()
