"""Pose safety check: the arm must not hit itself or the floor, and no servo may need
more than a fraction of its maximum torque.

The regular simulation does NOT detect contacts between links (to keep the physics
stable), so this is used while PLANNING: only poses and paths that pass are accepted.

It uses the convex hulls of the meshes, which are bigger than the real parts, so the
check is conservative (it may reject a pose that would actually fit in reality).
"""

from __future__ import annotations

import itertools

import mujoco
import numpy as np

from arm_ai.sim import ArmSim


class SafetyChecker:
    def __init__(self, sim: ArmSim, clearance: float = 0.005, torque_frac: float = 0.6):
        """clearance: minimum distance (m) between parts; torque_frac: fraction of max torque."""
        self.sim, self.clearance, self.torque_frac = sim, clearance, torque_frac
        m = sim.model
        self.d = mujoco.MjData(m)
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")

        # Arm bodies: the base (parent of the first joint) and the moving links
        moving = [m.jnt_bodyid[j] for j in sim.arm_jnt]
        base = m.body_parentid[moving[0]]
        chain = [base] + moving
        geoms = {b: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g] != 0]
                 for b in chain}

        # Non-adjacent pairs. Pairs already "touching" in the zero pose (e.g. the base and
        # the shoulder link, whose hulls are always nearly in contact) are ignored.
        self.d.qpos[:] = 0
        mujoco.mj_kinematics(m, self.d)
        self.pairs = []
        for i, j in itertools.combinations(range(len(chain)), 2):
            if j - i < 2:
                continue
            for g1 in geoms[chain[i]]:
                for g2 in geoms[chain[j]]:
                    if mujoco.mj_geomDistance(m, self.d, g1, g2, 0.05, None) >= clearance:
                        self.pairs.append((g1, g2))
        # Against the floor: everything after the first moving link
        self.floor_geoms = [g for b in moving[1:] for g in geoms[b]] if self.floor >= 0 else []
        self.max_torque = torque_frac * np.abs(m.actuator_forcerange[sim.arm_act]).max(axis=1)
        self.last_torque = np.zeros(len(sim.arm_jnt))

    def _pose(self, q):
        d = self.d
        d.qpos[:] = self.sim.data.qpos
        d.qpos[self.sim.arm_qadr] = q
        d.qvel[:] = 0
        mujoco.mj_forward(self.sim.model, d)

    def min_clearance(self, q) -> float:
        self._pose(q)
        return self._clearance()

    def _clearance(self) -> float:
        """Minimum distance for the pose already set in self.d."""
        m, d, c = self.sim.model, self.d, 0.05
        for g1, g2 in self.pairs:
            c = min(c, mujoco.mj_geomDistance(m, d, g1, g2, 0.05, None))
        for g in self.floor_geoms:
            c = min(c, mujoco.mj_geomDistance(m, d, g, self.floor, 0.05, None))
        return float(c)

    def gravity_torque(self, q) -> np.ndarray:
        self._pose(q)
        return self.d.qfrc_bias[self.sim.arm_dadr].copy()

    def is_safe(self, q) -> bool:
        """One mj_forward per pose. The gravity torque of q is kept in self.last_torque."""
        self.last_torque = self.gravity_torque(q)
        if np.any(np.abs(self.last_torque) > self.max_torque):
            return False
        return self._clearance() >= self.clearance

    def path_is_safe(self, q0, q1, step_rad: float = 0.05) -> bool:
        """Check intermediate poses of a joint-space interpolation q0 → q1."""
        n = max(int(np.abs(np.asarray(q1) - q0).max() / step_rad), 1)
        return all(self.is_safe(q0 + (q1 - q0) * k / n) for k in range(1, n + 1))
