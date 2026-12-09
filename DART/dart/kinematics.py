"""Arm kinematics in pure numpy (no MuJoCo): forward kinematics, gravity load, servo mapping.

The model comes from config/robot_model.yaml (exported from the calibrated twin by
tools/export_dart_model.py on the laptop) and config/servo_calibration.yaml.

Units: joint angles q in radians (twin convention), robot frame in mm (origin on the base
rotation axis at table level, +X forward, +Y = robot left = camera right, +Z up).
Servo degrees: servo = center + direction * degrees(q)  ("direction" also carries the measured
multipliers: base x1.15, wrist x1.4), clipped to [min, max].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config"


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def axis_angle(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


class Arm:
    def __init__(self, model_file: Path | None = None, calib_file: Path | None = None):
        mdl = yaml.safe_load(Path(model_file or CONFIG / "robot_model.yaml").read_text())
        cal = yaml.safe_load(Path(calib_file or CONFIG / "servo_calibration.yaml").read_text())
        self.joint_names = mdl["joints"]
        self.bodies = []
        for b in mdl["bodies"]:
            self.bodies.append({"name": b["name"], "pos": np.array(b["pos"]), "R": quat_to_mat(b["quat"]),
                                "mass": b["mass"], "com": np.array(b["com"]),
                                "joint": None if "joint" not in b else
                                (self.joint_names.index(b["joint"]["name"]), np.array(b["joint"]["anchor"]),
                                 np.array(b["joint"]["axis"]))})
        self.tcp_local = np.array(mdl["tcp"])
        self.tool_axis_local = np.array(mdl["tool_axis_local"])
        self.closing_local = np.array(mdl["closing_axis_local"])
        self.left_sign = float(mdl["left_finger_sign"])
        rf = mdl["robot_frame"]
        self.axis_xy, self.X, self.Y = np.array(rf["axis_xy"]), np.array(rf["X"]), np.array(rf["Y"])
        self.surface = {k: np.array(v) for k, v in mdl["surface_points"].items()}
        self.g = float(mdl.get("gravity", 9.81))
        self.cal = cal
        self.jc = [cal["joints"][n] for n in self.joint_names]
        self.gripper = cal["gripper"]
        lo, hi = [], []
        for c in self.jc:
            a, b = (c["min"] - c["center"]) / c["direction"], (c["max"] - c["center"]) / c["direction"]
            lo.append(min(a, b))
            hi.append(max(a, b))
        self.q_min, self.q_max = np.radians(lo), np.radians(hi)

    # ------------------------------------------------------------------ frames
    def to_robot(self, p_world):
        """Twin world (m) → robot frame (mm)."""
        p = np.asarray(p_world, float)
        r = p[..., :2] - self.axis_xy
        return np.stack([r @ self.X, r @ self.Y, p[..., 2]], axis=-1) * 1000.0

    def rot_to_robot(self, R_world):
        M = np.array([[self.X[0], self.X[1], 0], [self.Y[0], self.Y[1], 0], [0, 0, 1.0]])
        return M @ R_world

    def forward(self, q):
        """[(R, p) world pose of every body] for joint angles q (rad). Same rules as MuJoCo:
        body = parent ∘ (pos, quat), then a hinge rotates the body about its anchor."""
        q = np.asarray(q, float)
        R, p = np.eye(3), np.zeros(3)
        out = []
        for b in self.bodies:
            p = p + R @ b["pos"]
            R = R @ b["R"]
            if b["joint"] is not None:
                i, anchor, axis = b["joint"]
                a_w = R @ axis
                c_w = p + R @ anchor
                Rj = axis_angle(a_w, q[i])
                R = Rj @ R
                p = c_w + Rj @ (p - c_w)
            out.append((R.copy(), p.copy()))
        return out

    def tcp(self, q):
        """TCP (centre between the fingertips) in the robot frame, mm."""
        R, p = self.forward(q)[-1]
        return self.to_robot(p + R @ self.tcp_local)

    def tool_dir(self, q):
        """Unit vector the claw points along (robot frame)."""
        R, _ = self.forward(q)[-1]
        return self.rot_to_robot(R) @ self.tool_axis_local

    def left_dir(self, q):
        """Horizontal unit vector (robot frame, 2-D) from the TCP toward the LEFT finger (pressure pad)."""
        R, _ = self.forward(q)[-1]
        a = self.rot_to_robot(R) @ self.closing_local * self.left_sign
        v = a[:2]
        return v / max(np.linalg.norm(v), 1e-9)

    def tilt_deg(self, q):
        """Claw tilt from pointing straight down, degrees (+ = tips forward / away from the base)."""
        d = self.tool_dir(q)
        tip = self.tcp(q)
        fwd = tip[:2] / max(np.linalg.norm(tip[:2]), 1e-9)
        return float(np.degrees(np.arctan2(d[:2] @ fwd, -d[2])))

    def surface_points(self, q):
        """Claw and wrist surface points in the robot frame (mm), for the table-clearance check."""
        poses = {b["name"]: f for b, f in zip(self.bodies, self.forward(q))}
        pts = [self.to_robot((poses[n][0] @ P.T).T + poses[n][1]) for n, P in self.surface.items()]
        return np.vstack(pts)

    # ------------------------------------------------------------------ load
    def potential(self, q):
        return sum(b["mass"] * self.g * (p + R @ b["com"])[2] for b, (R, p) in zip(self.bodies, self.forward(q)))

    def gravity_torque_kgcm(self, q, eps=1e-4):
        """Static load each joint holds against gravity, kg·cm (= dV/dq)."""
        q = np.asarray(q, float)
        t = np.zeros(len(q))
        for i in range(len(q)):
            d = np.zeros(len(q))
            d[i] = eps
            t[i] = (self.potential(q + d) - self.potential(q - d)) / (2 * eps)
        return np.abs(t) / 9.81 * 100.0

    # ------------------------------------------------------------------ servos
    def to_servo(self, q):
        return np.array([c["center"] + c["direction"] * np.degrees(qi) for c, qi in zip(self.jc, q)])

    def from_servo(self, degs):
        return np.radians([(d - c["center"]) / c["direction"] for c, d in zip(self.jc, degs)])

    def channels(self, q, gripper_deg):
        """Servo degrees per PCA channel, clipped to the calibrated limits (gripper 70-115)."""
        n = 1 + max([c["channel"] for c in self.jc] + [self.gripper["channel"]])
        out = [90.0] * n
        for c, d in zip(self.jc, self.to_servo(q)):
            out[c["channel"]] = float(np.clip(d, c["min"], c["max"]))
        g = self.gripper
        out[g["channel"]] = float(np.clip(gripper_deg, g["open"], g["closed"]))
        return out

    def within_limits(self, q, margin_deg=0.0):
        s = self.to_servo(q)
        return all(c["min"] + margin_deg <= d <= c["max"] - margin_deg for c, d in zip(self.jc, s))
