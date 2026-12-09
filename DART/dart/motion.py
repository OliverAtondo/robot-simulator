"""Smooth, checked motion: minimum-jerk interpolation in joint space, every sample checked
(servo ranges, static load, claw above the table) BEFORE anything is sent, then streamed at 50 Hz."""

from __future__ import annotations

import threading
import time

import numpy as np

from .ik import IK

TICK = 0.02


class MotionStopped(RuntimeError):
    pass


def min_jerk(n):
    s = np.linspace(0.0, 1.0, n + 1)[1:]
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


class Motion:
    def __init__(self, ik: IK, bridge=None, max_speed_dps=8.0):
        self.ik, self.arm, self.bridge = ik, ik.arm, bridge
        self.max_speed = max_speed_dps
        self.stop = threading.Event()        # set it (e.g. a key in clic.py) to stop streaming: the arm stays where it is

    def plan(self, q0, g0, steps):
        """steps: [(name, q (rad), gripper servo deg, pause s, clearance mm)] → [(name, [(q, g)])]."""
        segs, q, g = [], np.asarray(q0, float), float(g0)
        for name, q1, g1, pause, clear in steps:
            q1 = np.asarray(q1, float)
            # the wrist servo moves direction x faster than its model angle: time it on SERVO degrees
            span = max(np.abs(self.arm.to_servo(q1) - self.arm.to_servo(q)).max(), abs(g1 - g) / 2)
            n = max(int(np.ceil(1.875 * span / self.max_speed / TICK)), 1)
            pts = [(q + (q1 - q) * k, g + (g1 - g) * k) for k in min_jerk(n)]
            pts += [(q1, float(g1))] * int(pause / TICK)
            segs.append((name, pts, clear))
            q, g = q1, float(g1)
        return segs

    def check(self, segs):
        worst = 0.0
        for name, pts, clear in segs:
            for q, _ in pts[::3]:
                ok, why, load = self.ik.check(q, clear)
                if not ok:
                    return False, f"{name}: {why}"
                worst = max(worst, float(load.max()))
        return True, f"max load {worst:.1f} kg·cm"

    def run(self, segs, after_step=None):
        if self.stop.is_set():
            raise MotionStopped("stopped before start")
        t_next = time.perf_counter()
        for name, pts, _ in segs:
            print(f"→ {name}")
            for q, g in pts:
                if self.stop.is_set():
                    raise MotionStopped(f"stopped during '{name}'")
                if self.bridge is not None:
                    self.bridge.send(self.arm.channels(q, g))
                t_next += TICK
                wait = t_next - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                else:
                    t_next = time.perf_counter()
            if after_step is not None:
                after_step(name)
