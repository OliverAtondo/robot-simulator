"""Learned reach correction: compensates sag, backlash bias and calibration errors.

A weak hobby-servo arm does not put the gripper where the IK says: gravity bends the links,
the servos stop a little short (deadband) and the gears have slack. Most of that error is
REPEATABLE for a given table position, so it can be learned:

    scripts/calibrate_reach.py   commands the arm to a grid of points, lets the camera
                                 measure where the ball really landed, and fits
                                 command = desired + g(desired)

g is a 2D quadratic polynomial per axis (ridge regression): smooth, needs only ~12-20
samples, and does not explode outside the grid.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _features(xy: np.ndarray) -> np.ndarray:
    xy = np.atleast_2d(xy)
    x, y = xy[:, 0], xy[:, 1]
    return np.c_[np.ones_like(x), x, y, x * x, x * y, y * y]


class ReachCorrection:
    def __init__(self, coef: np.ndarray | None = None, center=(0.2, 0.0), scale: float = 0.1,
                 max_offset: float = 0.04):
        self.coef = coef               # (6, 2) or None = identity
        self.center = np.asarray(center, float)
        self.scale = float(scale)
        self.max_offset = max_offset   # never correct more than this (m), as a safety net

    def offset(self, xy) -> np.ndarray:
        if self.coef is None:
            return np.zeros(2)
        f = _features((np.asarray(xy, float) - self.center) / self.scale)
        o = (f @ self.coef)[0]
        n = np.linalg.norm(o)
        return o if n <= self.max_offset else o * self.max_offset / n

    def command_for(self, xy) -> np.ndarray:
        """Table XY to send to the IK so the gripper ends up at `xy`."""
        return np.asarray(xy, float) + self.offset(xy)

    @classmethod
    def fit(cls, commanded: np.ndarray, measured: np.ndarray, ridge: float = 1e-3) -> "ReachCorrection":
        """commanded[i] was sent and the object ended at measured[i] (both N x 2, meters)."""
        commanded, measured = np.asarray(commanded, float), np.asarray(measured, float)
        c = cls(center=measured.mean(0), scale=max(float(np.ptp(measured, 0).max()) / 2, 0.02))
        F = _features((measured - c.center) / c.scale)
        Y = commanded - measured
        n = F.shape[1]
        if len(F) < n:  # few samples: constant offset only
            c.coef = np.zeros((n, 2))
            c.coef[0] = Y.mean(0)
            return c
        reg = ridge * len(F) * np.eye(n)
        reg[0, 0] = 0.0
        c.coef = np.linalg.solve(F.T @ F + reg, F.T @ Y)
        return c

    # ------------------------------------------------------------------ I/O
    def save(self, path: str | Path, info: dict | None = None) -> None:
        import yaml

        Path(path).write_text(yaml.safe_dump({
            "center": self.center.tolist(), "scale": self.scale, "max_offset": self.max_offset,
            "coef": None if self.coef is None else self.coef.tolist(), **(info or {}),
        }, sort_keys=False))

    @classmethod
    def load(cls, path: str | Path | None) -> "ReachCorrection":
        """Identity correction if the file does not exist yet."""
        import yaml

        if not path or not Path(path).exists():
            return cls()
        d = yaml.safe_load(Path(path).read_text())
        coef = None if d.get("coef") is None else np.array(d["coef"], float)
        return cls(coef, d["center"], d["scale"], d.get("max_offset", 0.04))
