"""Builds everything the ball → plate scripts need, for the simulation or the real arm.

    rt = Runtime.create(cfg, robot_port=None)      # simulation (models/ball_plates.xml)
    rt = Runtime.create(cfg, robot_port="auto")    # real arm + iPhone camera
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arm_ai.correction import ReachCorrection
from arm_ai.paths import MODELS_DIR, ROOT
from arm_ai.safety import SafetyChecker
from arm_ai.sim import ArmSim
from arm_ai.task import ArmExecutor, BallSorter, GraspPlanner

SIM_SCENE = MODELS_DIR / "ball_plates.xml"


@dataclass
class Runtime:
    cfg: dict
    sim: ArmSim
    planner: GraspPlanner
    executor: ArmExecutor
    perception: object
    grasp_hook: object = None
    robot: object = None
    cap: object = None
    is_sim: bool = True
    rng: np.random.Generator | None = None

    # ------------------------------------------------------------------ factory
    @classmethod
    def create(cls, cfg: dict, robot_port: str | None = None, viewer=None, speed: float | None = None,
               headless: bool = False, seed: int = 0, ctrl_bias_deg=None) -> "Runtime":
        from arm_ai.vision.detectors import make_detector

        is_sim = robot_port is None
        sim = ArmSim(SIM_SCENE if is_sim else None)
        sim.set_target_marker(np.array([0, 0, -1.0]))  # hide the RL target sphere
        safety = SafetyChecker(sim)
        planner = GraspPlanner(sim, safety, max_tilt_deg=cfg["grasp"].get("max_tilt_deg", 35), seed=seed)
        m = cfg["motion"]
        robot = cap = None
        if not is_sim:
            from arm_ai.hardware import ServoBridge

            robot = ServoBridge(robot_port)
        bias = None if ctrl_bias_deg is None else np.radians(ctrl_bias_deg)
        ex = ArmExecutor(sim, safety, robot=robot, viewer=viewer, speed=speed or m.get("speed", 1.0),
                         preload_deg=m.get("preload_deg"), realtime=None if not headless else False,
                         ctrl_bias=bias)
        if robot is not None and robot.firmware_positions:
            # Start from where the ESP32 says the servos are (its rest pose is not q = 0), so
            # the first move is a smooth ramp instead of a jump.
            from arm_ai.hardware import servo_degrees_to_sim

            q0, g0 = servo_degrees_to_sim(robot.firmware_positions, robot.cal)
            q0 = np.clip(q0, sim.ctrl_low, sim.ctrl_high)
            sim.reset(q0)
            ex.q_cmd, ex.gripper = q0.copy(), g0
        detector = make_detector(cfg)
        rt = cls(cfg, sim, planner, ex, None, robot=robot, is_sim=is_sim, rng=np.random.default_rng(seed))
        if is_sim:
            from arm_ai.vision.perception import SimPerception

            rt.perception = SimPerception(cfg, sim, detector, planner.base_xy)
            rt.grasp_hook = rt._sim_grasp
            rt.place_plates()
        else:
            from arm_ai.vision import open_camera
            from arm_ai.vision.geometry import CameraModel
            from arm_ai.vision.perception import CameraPerception

            c = cfg["camera"]
            cap = open_camera(c["index"], c["width"], c["height"])
            intr = ROOT / c["intrinsics"]
            if intr.exists():
                cam = CameraModel.from_file(intr)
            else:
                print(f"WARNING: {intr.name} not found, using approximate intrinsics "
                      "(run `python scripts/vision_tool.py intrinsics`)")
                cam = CameraModel.approximate(c["width"], c["height"])
            rt.cap = cap
            rt.perception = CameraPerception(cfg, cap, detector, cam)
        return rt

    def sorter(self, use_correction: bool = True, log=print) -> BallSorter:
        corr = ReachCorrection.load(ROOT / self.cfg["correction"]) if use_correction else ReachCorrection()
        return BallSorter(self.cfg, self.sim, self.executor, self.planner, self.perception, corr,
                          grasp_hook=self.grasp_hook, log=log)

    def close(self):
        if self.robot is not None:
            self.robot.close()
        if self.cap is not None:
            self.cap.release()

    # ------------------------------------------------------------------ simulation only
    def balls(self) -> list[str]:
        m = self.sim.model
        return [m.body(i).name for i in range(m.nbody) if m.body(i).name.startswith("ball_")]

    def place_plates(self):
        m, d = self.sim.model, self.sim.data
        for name, xy in self.cfg["plates"]["positions"].items():
            bid = m.body(f"plate_{name}").id if f"plate_{name}" in [m.body(i).name for i in range(m.nbody)] else -1
            if bid >= 0:
                d.mocap_pos[m.body_mocapid[bid]] = np.r_[self.planner.to_world(xy), 0.0]

    def scatter_balls(self, positions=None, n: int | None = None, min_sep: float = 0.075):
        """Put n simulated balls (default: all) at random spots of the pick area (or at
        `positions`); the rest are parked out of the way."""
        import mujoco

        sim, m, d = self.sim, self.sim.model, self.sim.data
        for b in self.balls():
            sim.detach(f"grab_{b}")
        a = self.cfg["pick_area"]
        r = self.cfg["ball"]["diameter"] / 2
        chosen = list(positions) if positions is not None else []
        tries = 0
        n = len(self.balls()) if n is None else n
        while len(chosen) < n and tries < 5000:
            tries += 1
            p = np.array([self.rng.uniform(a["x"][0] + 0.01, a["x"][1] - 0.01),
                          self.rng.uniform(a["y"][0] + 0.01, a["y"][1] - 0.01)])
            if all(np.linalg.norm(p - c) > min_sep for c in chosen):
                chosen.append(p)
        for i, b in enumerate(self.balls()):
            adr = m.jnt_qposadr[m.body(b).jntadr[0]]
            dadr = m.jnt_dofadr[m.body(b).jntadr[0]]
            xy = self.planner.to_world(chosen[i]) if i < min(n, len(chosen)) else np.array([0.6, 0.3 + 0.07 * i])
            d.qpos[adr:adr + 7] = np.r_[xy, r, 1, 0, 0, 0]
            d.qvel[dadr:dadr + 6] = 0
        mujoco.mj_forward(m, d)
        self.executor.wait(0.3)

    def ball_table_xy(self, name: str) -> np.ndarray:
        return self.planner.to_table(self.sim.data.body(name).xpos)

    def _sim_grasp(self, attach: bool):
        """Weld the nearest ball to the claw if the claw is around it (the model's claw is rigid)."""
        sim = self.sim
        if not attach:
            for b in self.balls():
                sim.detach(f"grab_{b}")
            return
        tcp = sim.tcp_pos()
        best = min(self.balls(), key=lambda b: np.linalg.norm(sim.data.body(b).xpos[:2] - tcp[:2]))
        p = sim.data.body(best).xpos
        if np.linalg.norm(p[:2] - tcp[:2]) < 0.02 and abs(p[2] - tcp[2]) < 0.035:
            # closing fingers center the ball under the claw: snap it there, then weld
            import mujoco

            m, d = sim.model, sim.data
            jnt = m.body(best).jntadr[0]
            adr = m.jnt_qposadr[jnt]
            d.qpos[adr:adr + 3] = tcp + [0, 0, self.cfg["ball"]["diameter"] / 2 - self.cfg["grasp"]["tcp_z"]]
            d.qvel[m.jnt_dofadr[jnt]:m.jnt_dofadr[jnt] + 6] = 0
            mujoco.mj_forward(m, d)
            sim.attach(f"grab_{best}")
