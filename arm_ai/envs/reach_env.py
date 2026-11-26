"""Gymnasium environment: move the arm's TCP to a random target point.

Action: increments of each servo's position target, in [-1, 1] → ±max_delta rad per
        control step. This is exactly how a real servo is commanded (position), so the
        policy can be transferred to the hardware.
Observation (24): q, qd, servo targets, TCP position, target position, (target - TCP).
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from arm_ai.sim import ArmSim


class ReachEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 25}

    def __init__(
        self,
        model_path: str | None = None,
        render_mode: str | None = None,
        frame_skip: int = 20,  # 0.002 s * 20 = 25 Hz control
        max_delta: float = 0.08,  # rad per control step
        success_dist: float = 0.015,  # m
        max_steps: int = 150,
    ):
        self.sim = ArmSim(model_path)
        self.render_mode = render_mode
        self.frame_skip = frame_skip
        self.max_delta = max_delta
        self.success_dist = success_dist
        self.max_steps = max_steps

        n = self.sim.n_arm
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(3 * n + 9,), dtype=np.float32)

        self._target = np.zeros(3)
        self._steps = 0
        self._viewer = None
        self._renderer = None

    # ------------------------------------------------------------------ helpers
    def _sample_target(self) -> np.ndarray:
        """Reachable target: FK of a random configuration (not touching the floor)."""
        s = self.sim
        for _ in range(100):
            q = self.np_random.uniform(s.ctrl_low * 0.8, s.ctrl_high * 0.8)
            p = s.fk(q)
            if p[2] > 0.04 and np.linalg.norm(p[:2]) > 0.08:
                return p
        return s.fk(np.zeros(s.n_arm))

    def _obs(self) -> np.ndarray:
        s = self.sim
        tcp = s.tcp_pos()
        return np.concatenate(
            [s.q(), 0.1 * s.qd(), s.arm_ctrl(), tcp, self._target, self._target - tcp]
        ).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        s = self.sim
        q0 = np.clip(self.np_random.uniform(-0.2, 0.2, size=s.n_arm), s.ctrl_low, s.ctrl_high)
        s.reset(q0)
        s.set_gripper(1.0)
        self._target = (
            np.asarray(options["target"], dtype=float)
            if options and "target" in options
            else self._sample_target()
        )
        s.set_target_marker(self._target)
        s.step(1)
        self._steps = 0
        return self._obs(), {"distance": float(np.linalg.norm(self._target - s.tcp_pos()))}

    def step(self, action):
        s = self.sim
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        s.set_arm_targets(s.arm_ctrl() + a * self.max_delta)
        s.step(self.frame_skip)
        self._steps += 1

        dist = float(np.linalg.norm(self._target - s.tcp_pos()))
        success = dist < self.success_dist
        floor_hits = s.arm_floor_contacts()
        reward = -dist - 0.01 * float(a @ a) - 0.1 * (floor_hits > 0) + (0.5 if success else 0.0)

        truncated = self._steps >= self.max_steps
        info = {"distance": dist, "is_success": success, "floor_contacts": floor_hits}
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, False, truncated, info

    def render(self):
        import mujoco

        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer

                self._viewer = mujoco.viewer.launch_passive(self.sim.model, self.sim.data)
            self._viewer.sync()
        elif self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.sim.model, 480, 640)
            self._renderer.update_scene(self.sim.data)
            return self._renderer.render()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
