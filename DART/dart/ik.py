"""Inverse kinematics in pure numpy: put the TCP at (x, y, z) mm with the claw pointing down-ish,
the fingers closing along a given direction, every servo inside its range, the static load under
the limit and the claw above the table.

Strategy (5 joints, 3 position targets + "claw about vertical" + "closing direction"):
  1. the base turns to the target's heading;
  2. shoulder / elbow / wrist pitch are SOLVED (Newton) for the target distance r, height z and
     a claw tilt φ, for every φ in [-max_tilt, +max_tilt]: a 1-D family of exact solutions;
  3. the wrist roll turns the fingers' closing line onto the requested direction;
  4. the TCP is off the roll axis, so 1-3 are repeated with corrected (r, heading, z) until the
     TCP lands on the target;
  5. among the valid solutions the best one is kept: low load, claw near vertical, and every
     servo far from its end stops (an end stop is where a servo is least accurate).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .kinematics import Arm

MAX_LOAD_KGCM = 9.0          # user limit per servo
LIMIT_ZONE_DEG = 12.0        # penalise servos closer than this to an end stop
TABLE_CLEARANCE_MM = 3.0     # lowest claw / wrist point above the table


class IKError(RuntimeError):
    pass


TABLE = Path(__file__).resolve().parent.parent / "config" / "ik_table.npz"


class IK:
    def __init__(self, arm: Arm, max_load=MAX_LOAD_KGCM, margin_deg=6.0, use_table=True):
        self.arm = arm
        self.max_load = max_load
        self.margin = margin_deg
        self.seeds = [np.radians(s) for s in ((20, 60, 90), (0, 80, 100), (40, 40, 80), (10, 30, 120), (30, 70, 60))]
        self.table = None
        if use_table and TABLE.exists():
            d = np.load(TABLE)
            self.table = (d["r"], d["z"], d["sols"])        # sols[ir, iz, k] = (q1, q2, q3, phi_deg) or nan

    def _table_family(self, r, z, max_tilt_deg):
        """Exact solutions at (r, z), refined from the precomputed neighbours (fast path)."""
        rg, zg, sols = self.table
        if not (rg[0] <= r <= rg[-1] and zg[0] <= z <= zg[-1]):
            return None
        ir = int(np.clip(np.searchsorted(rg, r) - 1, 0, len(rg) - 2))
        iz = int(np.clip(np.searchsorted(zg, z) - 1, 0, len(zg) - 2))
        seeds = {}
        for a in (ir, ir + 1):
            for b in (iz, iz + 1):
                for s in sols[a, b]:
                    if np.isfinite(s[0]) and abs(s[3]) <= max_tilt_deg:
                        seeds.setdefault(round(float(s[3]) / 3) * 3, s[:3])
        out = []
        for phi_deg, seed in sorted(seeds.items()):
            x = self._solve(r, z, np.radians(phi_deg), seed)
            if x is None:
                continue
            q = np.array([0.0, x[0], x[1], x[2], 0.0])
            if self.arm.within_limits(q, self.margin):
                out.append((x, float(phi_deg)))
        return out

    # ---------------------------------------------------------------- planar part (base = roll = 0)
    def _residual(self, x, r, z, phi):
        q = np.array([0.0, x[0], x[1], x[2], 0.0])
        p = self.arm.tcp(q)
        d = self.arm.tool_dir(q)
        rr = float(np.hypot(p[0], p[1]))
        fwd = p[:2] / max(rr, 1e-9)
        tilt = np.arctan2(d[:2] @ fwd, -d[2])
        return np.array([(rr - r) / 1000, (p[2] - z) / 1000, (tilt - phi) * 0.15])

    def _solve(self, r, z, phi, seed):
        x = np.array(seed, float)
        for _ in range(30):
            f = self._residual(x, r, z, phi)
            if np.abs(f).max() < 2e-4:
                return x
            J = np.empty((3, 3))
            for j in range(3):
                dx = np.zeros(3)
                dx[j] = 1e-5
                J[:, j] = (self._residual(x + dx, r, z, phi) - f) / 1e-5
            try:
                step = np.linalg.solve(J.T @ J + 1e-6 * np.eye(3), -J.T @ f)
            except np.linalg.LinAlgError:
                return None
            x = x + np.clip(step, -0.3, 0.3)
        return x if np.abs(self._residual(x, r, z, phi)).max() < 5e-4 else None

    def planar_family(self, r, z, max_tilt_deg=45.0, step_deg=2.0):
        """All (q_shoulder, q_elbow, q_wrist, tilt_deg) reaching distance r, height z (mm)."""
        if self.table is not None:
            if r > self.table[0][-1] + 5:              # the table goes past the arm's reach (~360 mm): nothing there
                return []
            fam = self._table_family(r, z, max_tilt_deg)
            if fam is not None:
                return fam
        out, prev = [], []
        for phi_deg in np.arange(-max_tilt_deg, max_tilt_deg + 1e-9, step_deg):
            for seed in prev + self.seeds:
                x = self._solve(r, z, np.radians(phi_deg), seed)
                if x is None:
                    continue
                q = np.array([0.0, x[0], x[1], x[2], 0.0])
                if not self.arm.within_limits(q, self.margin):
                    continue
                out.append((x, float(phi_deg)))
                prev = [x]
                break
        return out

    # ---------------------------------------------------------------- full pose
    def _limit_penalty(self, q):
        s = self.arm.to_servo(q)
        pen = 0.0
        for c, d in zip(self.arm.jc, s):
            dist = min(d - c["min"], c["max"] - d)
            pen += max(0.0, LIMIT_ZONE_DEG - dist)
        return pen

    def align_roll(self, q, closing_dir):
        """Wrist roll (inside its range) that puts the fingers' closing line on closing_dir (2-D)."""
        want = np.asarray(closing_dir, float)
        want = want / np.linalg.norm(want)
        lo, hi = self.arm.q_min[4], self.arm.q_max[4]
        best, best_err = q, 9.0
        for r in np.radians(np.arange(-90, 91, 1.0)):
            if not lo + np.radians(2) <= r <= hi - np.radians(2):
                continue
            qq = q.copy()
            qq[4] = r
            err = 1 - abs(self.arm.left_dir(qq) @ want)
            if err < best_err:
                best, best_err = qq, err
        return best

    def check(self, q, clearance=TABLE_CLEARANCE_MM):
        """(ok, reason, load kg·cm per joint) for a pose."""
        if not self.arm.within_limits(q, 0.0):
            return False, "a servo outside its range", None
        load = self.arm.gravity_torque_kgcm(q)
        if load.max() > self.max_load:
            return False, f"load {load.max():.1f} kg·cm > {self.max_load:g}", load
        low = self.arm.surface_points(q)[:, 2].min()
        if low < clearance:
            return False, f"claw {low:.0f} mm from the table", load
        return True, "", load

    def solve(self, x, y, z, closing_dir=None, max_tilt_deg=45.0, tol_mm=3.0, clearance=TABLE_CLEARANCE_MM):
        """Best pose with the TCP at (x, y, z) mm. Raises IKError if there is none."""
        R_t, th_t = float(np.hypot(x, y)), float(np.arctan2(y, x))
        best, best_score, why = None, np.inf, "out of reach"
        fam = self.planar_family(R_t, z, max_tilt_deg)
        for x0, phi in fam:
            Rc, thc, zc = R_t, th_t, z
            q = None
            for _ in range(10):
                if q is not None:
                    xx = self._solve(Rc, zc, np.radians(phi), x0)
                    if xx is None:
                        break
                    x0 = xx
                q = np.array([0.0, x0[0], x0[1], x0[2], 0.0])
                tip = self.arm.tcp(q)
                q[0] = thc - np.arctan2(tip[1], tip[0])
                if closing_dir is not None:
                    q = self.align_roll(q, closing_dir)
                t = self.arm.tcp(q)
                err = np.array([x, y, z]) - t
                if np.linalg.norm(err) < tol_mm * 0.3:
                    break
                Rc += R_t - np.hypot(t[0], t[1])
                thc += th_t - np.arctan2(t[1], t[0])
                zc += err[2]
            if q is None or np.linalg.norm(np.array([x, y, z]) - self.arm.tcp(q)) > tol_mm:
                continue
            ok, reason, load = self.check(q, clearance)
            if not ok:
                why = reason
                continue
            score = load.max() + 0.05 * abs(phi) + 0.15 * self._limit_penalty(q)
            if score < best_score:
                best, best_score = q, score
        if best is None:
            raise IKError(f"no pose for X {x:.0f} Y {y:.0f} Z {z:.0f} mm ({why})")
        return best
