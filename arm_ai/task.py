"""Ball → plate task, shared by the simulation and the real arm.

    Perception (camera or simulated camera)  →  ball / plate positions in the TABLE frame
    ReachCorrection                          →  where to aim so the gripper really gets there
    GraspPlanner (IK, tool pointing down)    →  joint poses: above / grasp / drop
    ArmExecutor                              →  smooth moves; mirrors them on the real arm

Table frame: origin at the base_yaw axis on the table, +X forward, +Y left (config/pick_place.yaml).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from arm_ai.correction import ReachCorrection
from arm_ai.ik import solve_ik
from arm_ai.safety import SafetyChecker
from arm_ai.sim import ArmSim

DOWN = np.array([0.0, 0.0, -1.0])


# ====================================================================== planning
class GraspPlanner:
    def __init__(self, sim: ArmSim, safety: SafetyChecker, max_tilt_deg: float = 35.0, seed: int = 0):
        self.sim, self.safety = sim, safety
        self.max_tilt = max_tilt_deg
        self.base_xy = sim.data.joint("base_yaw").xanchor[:2].copy()
        self.rng = np.random.default_rng(seed)
        self._seed_bank()

    def to_world(self, xy) -> np.ndarray:
        return np.asarray(xy, float) + self.base_xy

    def to_table(self, xy_world) -> np.ndarray:
        return np.asarray(xy_world, float)[:2] - self.base_xy

    def tilt_deg(self, q) -> float:
        return float(np.degrees(np.arccos(np.clip(self.sim.fk_tool_dir(q) @ DOWN, -1, 1))))

    def _seed_bank(self, n: int = 60_000):
        """Random poses with the tool low and roughly vertical: IK starting points."""
        s = self.sim
        Q = self.rng.uniform(s.ctrl_low, s.ctrl_high, (n, s.n_arm))
        xy, qs = [], []
        for q in Q:
            p = s.fk(q)
            if 0.0 < p[2] < 0.25 and self.tilt_deg(q) < self.max_tilt + 20:
                xy.append(p[:2])
                qs.append(q)
        self.bank_xy, self.bank_q = np.array(xy), np.array(qs)

    def solve(self, xy_table, z: float, hint=None, n_seeds: int = 30):
        """Joint pose with the tcp at (xy, z) and the tool within max_tilt of vertical, that
        passes the safety check. None if unreachable."""
        target = np.r_[self.to_world(xy_table), z]
        seeds = [] if hint is None else [np.asarray(hint, float)]
        if len(self.bank_xy):
            d = np.linalg.norm(self.bank_xy - target[:2], axis=1)
            seeds += list(self.bank_q[np.argsort(d)[:n_seeds]])
        best = None
        for q0 in seeds:
            q, err, ok = solve_ik(self.sim, target, q0=q0, tool_dir=DOWN, dir_tol=np.radians(self.max_tilt),
                                  tol=0.002, restarts=0, max_iters=200)
            if ok and self.safety.is_safe(q):
                t = self.tilt_deg(q)
                if best is None or t < best[1]:
                    best = (q, t)
                if t < 10:
                    break
        return None if best is None else best[0]

    def plan_vertical(self, xy_table, z_low: float, z_high: float):
        """(q_high, q_low) for a vertical approach, with a safe straight path between them.

        The claw is long (~17 cm from the wrist pitch axis to the tip), so with the tool
        vertical the wrist must be far above the tip: far from the base, the arm cannot
        lift the tool much. If z_high is unreachable it tries lower, down to z_low + 3 cm."""
        q_low = self.solve(xy_table, z_low)
        if q_low is None:
            return None
        for z in np.arange(z_high, z_low + 0.0299, -0.01):
            q_high = self.solve(xy_table, z, hint=q_low)
            if q_high is not None and self.safety.path_is_safe(q_high, q_low):
                return q_high, q_low
        return None


# ====================================================================== motion
class ArmExecutor:
    """Smooth joint-space moves at 50 Hz. Always drives the simulation (as a mirror and a
    safety model); if `robot` is given, every tick is also sent to the real arm."""

    TICK = 0.02

    def __init__(self, sim: ArmSim, safety: SafetyChecker, robot=None, viewer=None, speed: float = 1.0,
                 preload_deg=None, realtime: bool | None = None, ctrl_bias=None):
        self.sim, self.safety, self.robot, self.viewer = sim, safety, robot, viewer
        self.speed = speed
        self.preload = np.radians(np.asarray(preload_deg if preload_deg is not None else np.zeros(sim.n_arm), float))
        self.realtime = (robot is not None or viewer is not None) if realtime is None else realtime
        self.ctrl_bias = np.zeros(sim.n_arm) if ctrl_bias is None else np.asarray(ctrl_bias, float)
        self.q_cmd = sim.arm_ctrl()
        self.gripper = 1.0
        self.home = np.clip(np.zeros(sim.n_arm), sim.ctrl_low, sim.ctrl_high)
        self.status = ""

    def _tick(self):
        s = self.sim
        # ctrl_bias only exists to test the correction in simulation (fake miscalibration)
        s.set_arm_targets(self.q_cmd + self.ctrl_bias)
        s.set_gripper(self.gripper)
        s.step(int(self.TICK / s.dt))
        if self.robot is not None:
            self.robot.send(self.q_cmd, gripper=self.gripper)
        if self.viewer is not None:
            if not self.viewer.is_running():
                raise KeyboardInterrupt
            import mujoco

            self.viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                   self.status, ""))
            self.viewer.sync()
        if self.realtime:
            time.sleep(self.TICK)

    def _interp(self, q_goal, duration):
        q0 = self.q_cmd.copy()
        q_goal = np.clip(q_goal, self.sim.ctrl_low, self.sim.ctrl_high)
        n = max(int(duration / self.speed / self.TICK), 1)
        for i in range(1, n + 1):
            s = i / n
            self.q_cmd = q0 + (s * s * (3 - 2 * s)) * (q_goal - q0)
            self._tick()

    def move(self, q_goal, duration: float = 1.0, precise: bool = False):
        """Go to q_goal. If the straight path is unsafe, go through the home pose first.
        precise=True: arrive at every joint from the same side (backlash take-up)."""
        q_goal = np.asarray(q_goal, float)
        if not self.safety.path_is_safe(self.q_cmd, q_goal):
            self._interp(self.home, duration)
        if precise and np.any(self.preload):
            self._interp(q_goal - self.preload, duration)
            self._interp(q_goal, 0.4)
        else:
            self._interp(q_goal, duration)

    def go_home(self, duration: float = 1.5):
        self.move(self.home, duration)

    def set_gripper(self, opening: float, duration: float = 0.5):
        g0 = self.gripper
        n = max(int(duration / self.speed / self.TICK), 1)
        for i in range(1, n + 1):
            self.gripper = g0 + (opening - g0) * i / n
            self._tick()

    def wait(self, seconds: float):
        for _ in range(max(int(seconds / self.speed / self.TICK), 1)):
            self._tick()


# ====================================================================== task
@dataclass
class Observation:
    balls: list = field(default_factory=list)      # table XY (m) of each ball
    plates: dict = field(default_factory=dict)     # name → table XY
    image: object = None


class BallSorter:
    """Pick every ball in the pick area and drop it in a plate (the emptiest one)."""

    def __init__(self, cfg: dict, sim: ArmSim, executor: ArmExecutor, planner: GraspPlanner,
                 perception, correction: ReachCorrection | None = None, grasp_hook=None, log=print):
        self.cfg, self.sim, self.ex, self.planner, self.perception = cfg, sim, executor, planner, perception
        self.corr = correction or ReachCorrection()
        self.grasp_hook = grasp_hook   # sim only: (attach: bool) → weld the ball to the claw
        self.log = log
        g = cfg["grasp"]
        self.tcp_z, self.approach_z, self.drop_z = g["tcp_z"], g["approach_z"], g["drop_z"]
        self.g_open, self.g_closed = g.get("gripper_open", 1.0), g.get("gripper_closed", 0.0)
        self.settle = cfg["motion"].get("settle_s", 0.4)
        self.plates = {k: np.array(v, float) for k, v in cfg["plates"]["positions"].items()}
        self.plate_count = {k: 0 for k in self.plates}
        self.radius = cfg["ball"]["diameter"] / 2

    # -------------------------------------------------------------- perception
    def observe(self) -> Observation:
        obs = self.perception.observe()
        if self.cfg["plates"].get("use_detections") and obs.plates:
            for k, p in self.plates.items():  # snap each configured plate to the nearest detection
                det = min(obs.plates.values(), key=lambda d: np.linalg.norm(np.asarray(d) - p))
                if np.linalg.norm(np.asarray(det) - p) < 0.08:
                    self.plates[k] = np.asarray(det, float)
        return obs

    def in_pick_area(self, xy) -> bool:
        a = self.cfg["pick_area"]
        return a["x"][0] <= xy[0] <= a["x"][1] and a["y"][0] <= xy[1] <= a["y"][1]

    def on_a_plate(self, xy) -> bool:
        r = self.cfg["plates"]["diameter"] / 2
        return any(np.linalg.norm(np.asarray(xy) - p) < r for p in self.plates.values())

    # -------------------------------------------------------------- actions
    def pick(self, xy) -> bool:
        aim = self.corr.command_for(xy)
        plan = self.planner.plan_vertical(aim, self.tcp_z, self.approach_z)
        if plan is None:
            self.log(f"  ball at {np.round(xy, 3)}: out of reach")
            return False
        q_high, q_low = plan
        self.ex.status = f"Picking ball at {np.round(xy * 100, 1)} cm"
        self.ex.set_gripper(self.g_open, 0.3)
        self.ex.move(q_high, 1.5, precise=True)
        self.ex.move(q_low, 0.8)
        self.ex.wait(self.settle)
        self.ex.set_gripper(self.g_closed, 0.5)
        if self.grasp_hook:
            self.grasp_hook(True)
        self.ex.wait(0.2)
        self.ex.move(q_high, 0.8)
        return True

    def place(self, xy) -> bool:
        """Drop the ball over a plate. Only the drop pose is needed (no vertical approach):
        with the tool vertical the wrist hits its limit if the claw is raised there."""
        q_drop = self.planner.solve(self.corr.command_for(xy), self.drop_z)
        if q_drop is None:
            self.log(f"  drop point {np.round(xy, 3)}: out of reach")
            return False
        self.ex.move(q_drop, 1.8, precise=True)
        self.ex.wait(self.settle)
        self.ex.set_gripper(self.g_open, 0.4)
        if self.grasp_hook:
            self.grasp_hook(False)
        self.ex.wait(0.4)
        return True

    def place_low(self, xy) -> bool:
        """Put the ball down ON the table at xy (for reach calibration)."""
        aim = self.corr.command_for(xy)
        plan = self.planner.plan_vertical(aim, self.tcp_z + 0.003, self.approach_z)
        if plan is None:
            return False
        q_high, q_low = plan
        self.ex.move(q_high, 1.5, precise=True)
        self.ex.move(q_low, 0.8)
        self.ex.wait(self.settle)
        self.ex.set_gripper(self.g_open, 0.4)
        if self.grasp_hook:
            self.grasp_hook(False)
        self.ex.wait(0.3)
        self.ex.move(q_high, 0.6)
        return True

    # -------------------------------------------------------------- loop
    def next_ball(self, obs: Observation):
        cands = [b for b in obs.balls if self.in_pick_area(b) and not self.on_a_plate(b)]
        # closest to the robot first: the arm does not sweep over the others
        return min(cands, key=lambda b: np.linalg.norm(b)) if cands else None

    def choose_plate(self) -> str:
        return min(self.plates, key=lambda k: (self.plate_count[k], k))

    def run(self, max_balls: int = 20, retries: int = 2) -> int:
        done, fails = 0, 0
        while done < max_balls:
            self.ex.go_home()
            obs = self.observe()
            ball = self.next_ball(obs)
            if ball is None:
                self.log("No balls left in the pick area.")
                break
            self.log(f"Ball at x={ball[0] * 100:.1f} y={ball[1] * 100:.1f} cm")
            if not self.pick(ball):
                fails += 1
                if fails > retries:
                    break
                continue
            # verify: the ball must have left the table (camera only sees it if the arm is out of the way)
            self.ex.go_home()
            after = self.observe()
            if any(np.linalg.norm(np.asarray(b) - ball) < 0.03 for b in after.balls):
                self.log("  grasp failed (ball still there), retrying")
                self.ex.set_gripper(self.g_open, 0.3)
                if self.grasp_hook:
                    self.grasp_hook(False)
                fails += 1
                if fails > retries:
                    break
                continue
            plate = self.choose_plate()
            self.ex.status = f"Dropping in plate '{plate}'"
            if self.place(self.plates[plate]):
                self.plate_count[plate] += 1
                done += 1
                fails = 0
        self.ex.go_home()
        return done
