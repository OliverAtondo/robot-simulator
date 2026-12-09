#!/usr/bin/env python3
"""DART arm by click: the overhead camera on the monitor, YOLO boxes on top. Click an object to
select it, click it again (or ENTER) to confirm: on the table → into the basket; in the basket → out.

    python3 clic.py                          # real arm
    python3 clic.py --dry                    # plans and checks, nothing moves
    python3 clic.py --image foto.jpg         # offline test on a photo (always dry)
    options: --robot /dev/ttyUSB0  --camera /dev/video0  --speed 8  --basket X Y ANGLE  --window
             --sacar   also basket → table (off by default: that carry path is not collision-checked yet)

Keys:  click / ENTER confirm   ESC cancel   R re-scan now   D rest pose   Q quit
       While the arm moves: SPACE or ESC = STOP (stops sending; the arm stays where it is).
       That is a software stop: keep the servo power switch at hand.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dart.grasp import GraspError  # noqa: E402
from dart.ik import IKError  # noqa: E402
from dart.motion import MotionStopped  # noqa: E402
from dart.task import REST_Q, Task, TaskError  # noqa: E402
from dart.workspace import Workspace  # noqa: E402

WIN = "DART"
VIEW_W = 1280                                     # drawn at this width, the window scales it
REACH_MM = 360                                    # measured: no IK solution past ~360 mm from the base
BASKET_ZONE = (180, 240)                          # basket centre here (mm from the base, ±60°): every object fits in


class App:
    def __init__(self, args):
        self.args = args
        self.cam = None
        if not args.image:
            from dart.camera import Camera

            self.cam = Camera(args.camera)
        bridge = None
        if not args.dry:
            from dart.servo import ServoBridge

            bridge = ServoBridge(args.robot)
            if not bridge.report().get("pca_ok", False):
                sys.exit("the ESP32 does not see the PCA9685: not moving")
        self.task = Task(Workspace(), self.cam, bridge, args.speed, dry=args.dry)
        if args.basket:
            self.task.set_basket(*args.basket)
        self.still = cv2.imread(args.image) if args.image else None
        self.frame = None
        self.dets, self.t_scan = [], 0.0
        self.selected = None                       # the detection clicked once
        self.worker = None
        self.msg, self.msg_t, self.msg_ok = f"detector: {self.task.det.backend}", time.time(), True
        self.scale = 1.0

    # ------------------------------------------------------------------ vision
    def grab(self):
        if self.still is not None:
            return self.still.copy()
        ok, img = self.cam.cap.read()
        return img if ok else self.frame

    def scan(self):
        self.t_scan = time.time()
        try:
            objs = self.task.scene(self.frame, save=False)
            self.dets = objs + [d for d in self.task.last_dets if d["cls"] == "canasta"]
        except Exception as e:                      # serial hiccup / detector error: keep the old boxes, keep running
            self.say(f"scan: {type(e).__name__}: {e}", ok=False)

    def hit(self, u, v):
        """Detection under the pixel (u, v): objects first, the smallest box wins."""
        under = [d for d in self.dets if d["cls"] != "canasta"
                 and cv2.pointPolygonTest(d["poly_px"].astype(np.float32), (float(u), float(v)), True) > -15]
        return min(under, key=lambda d: cv2.contourArea(d["poly_px"].astype(np.float32))) if under else None

    # ------------------------------------------------------------------ actions
    def say(self, text, ok=True):
        print(text)
        self.msg, self.msg_t, self.msg_ok = text, time.time(), ok

    def run(self, label, fn):
        def job():
            try:
                fn()
                self.say(f"{label}: listo" + (" (DRY: no se movió)" if self.args.dry else ""))
            except MotionStopped as e:
                self.say(f"PARADO: {e}", ok=False)
            except (TaskError, IKError, GraspError) as e:
                self.say(f"NO: {e}", ok=False)
            except Exception as e:                  # serial / camera trouble: show it, do not crash the UI
                self.say(f"ERROR: {type(e).__name__}: {e}", ok=False)
        self.say(f"{label}...")
        self.task.motion.stop.clear()
        self.worker = threading.Thread(target=job, daemon=True)
        self.worker.start()

    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    def confirm(self):
        d, self.selected = self.selected, None
        if d is None:
            return
        if d["cls"] not in self.task.cfg["objects"]:
            self.say("sin modelo YOLO no sé qué objeto es: no lo toco", ok=False)
            return
        img = self.still                           # offline: plan on the same photo; live: the task takes a fresh one
        near = d["centre"].copy()
        b = self.task.basket
        if b is not None and not BASKET_ZONE[0] - 10 <= np.hypot(*b.c) <= BASKET_ZONE[1] + 10:
            self.say(f"aviso: la canasta está a {np.hypot(*b.c):.0f} mm; ponla en la zona morada ({BASKET_ZONE[0]}-{BASKET_ZONE[1]} mm)", ok=False)
        if d.get("in_basket"):
            if not self.args.sacar:
                self.say("sacar está desactivado (su camino a la mesa aún no se revisa contra choques): usa --sacar", ok=False)
                return
            self.run(f"sacar {d['cls']}", lambda: self.task.take_out(d["cls"], img, near=near))
        else:
            self.run(f"meter {d['cls']}", lambda: self.task.put_in_basket(d["cls"], img, near=near))

    def on_mouse(self, event, x, y, flags, _):
        if event != cv2.EVENT_LBUTTONDOWN or self.busy():
            return
        d = self.hit(x / self.scale, y / self.scale)
        if d is None:
            self.selected = None
            return
        if self.selected is not None and np.linalg.norm(d["centre"] - self.selected["centre"]) < 15:
            self.confirm()                          # second click on the same object
        elif np.hypot(*d["centre"]) > REACH_MM:
            self.selected = None
            self.say(f"{d['cls']} está a {np.hypot(*d['centre']):.0f} mm de la base: fuera de alcance (máx ~{REACH_MM} mm)", ok=False)
        else:
            self.selected = d
            where = "en la canasta → SACAR" if d.get("in_basket") else "en la mesa → METER a la canasta"
            self.say(f"{d['cls']} {where}.  Clic otra vez o ENTER para confirmar, ESC cancela")

    # ------------------------------------------------------------------ drawing
    def zone(self):
        """Pixel polygon of the basket zone on the table (cached)."""
        if not hasattr(self, "_zone"):
            th = np.radians(np.linspace(-60, 60, 40))
            r0, r1 = BASKET_ZONE
            ring = np.r_[np.c_[r1 * np.cos(th), r1 * np.sin(th)], np.c_[r0 * np.cos(th), r0 * np.sin(th)][::-1]]
            self._zone = self.task.ws.robot_to_pixel(np.c_[ring, np.zeros(len(ring))]).astype(np.int32)
        return self._zone

    def draw(self):
        img = self.frame.copy()
        cv2.polylines(img, [self.zone()], True, (255, 0, 255), 2, cv2.LINE_AA)       # where the basket should stand
        basket_seen = any(d["cls"] == "canasta" for d in self.dets)
        for d in self.dets:
            P = d["poly_px"].astype(np.int32)
            if d["cls"] == "canasta":
                col = (255, 120, 0)
            elif self.selected is not None and d is self.selected:
                col = (0, 0, 255)
            else:
                col = (0, 200, 255) if d.get("in_basket") else (0, 220, 0)
            cv2.polylines(img, [P], True, col, 6 if d is self.selected else 3)
            u, v = P.mean(0).astype(int)
            cv2.putText(img, f"{d['cls']} {d['conf']:.2f}", (u - 70, v - 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
            cv2.putText(img, f"{d['cls']} {d['conf']:.2f}", (u - 70, v - 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        self.scale = VIEW_W / img.shape[1]
        img = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        top = "MOVIENDO  -  ESPACIO / ESC = PARO" if self.busy() else (
            f"{'DRY  ' if self.args.dry else ''}{self.task.det.backend}  |  canasta: {'si' if basket_seen else ('MANUAL (--basket)' if self.task.basket is not None else 'NO')}"
            "  |  clic = elegir   R = re-escanear   D = descanso   Q = salir")
        cv2.rectangle(img, (0, 0), (w, 36), (0, 0, 160) if self.busy() else (40, 40, 40), -1)
        cv2.putText(img, top, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        if self.msg and time.time() - self.msg_t < 12:
            cv2.rectangle(img, (0, h - 40), (w, h), (30, 110, 30) if self.msg_ok else (20, 20, 170), -1)
            cv2.putText(img, self.msg[:120], (10, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow(WIN, img)

    # ------------------------------------------------------------------ loop
    def loop(self):
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        if not self.args.window:
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback(WIN, self.on_mouse)
        self.frame = self.grab()
        if self.frame is None:
            sys.exit("no image from the camera")
        self.scan()
        was_busy = False
        while True:
            busy = self.busy()
            if not busy:                            # while the arm moves the task owns the camera: freeze the view
                self.frame = self.grab()
                if was_busy or time.time() - self.t_scan > self.args.every:
                    self.selected = None if was_busy else self.selected
                    self.scan()
            was_busy = busy
            self.draw()
            k = cv2.waitKey(30) & 0xFF
            if busy:
                if k in (27, 32):
                    self.task.motion.stop.set()
                continue
            if k in (ord("q"), ord("Q")):
                break
            if k == 27:
                self.selected = None
            elif k in (13, 10):
                self.confirm()
            elif k in (ord("r"), ord("R")):
                self.scan()
            elif k in (ord("d"), ord("D")):
                _, g0 = self.task.current()             # holding something (after a STOP)? keep the grip, do not drop it
                g = g0 if g0 > self.task.cfg["gripper"]["servo_open"] + 5 else 90.0
                self.run("descanso", lambda: self.task._execute([("rest", REST_Q, g, 0.3, 5)], "descanso"))
        cv2.destroyAllWindows()

    def close(self):
        if self.cam is not None:
            self.cam.close()
        if self.task.bridge is not None:
            self.task.bridge.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="auto")
    ap.add_argument("--camera", default="/dev/video0")
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--image", help="plan on a saved photo (always dry)")
    ap.add_argument("--basket", type=float, nargs=3, metavar=("X", "Y", "ANGLE"))
    ap.add_argument("--every", type=float, default=2.0, help="seconds between detections in the live view")
    ap.add_argument("--window", action="store_true", help="a window instead of full screen")
    ap.add_argument("--sacar", action="store_true", help="also allow basket → table (its carry path is not yet collision-checked)")
    args = ap.parse_args()
    if args.image:
        args.dry = True
    app = App(args)
    try:
        app.loop()
    finally:
        app.close()


if __name__ == "__main__":
    main()
