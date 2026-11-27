"""Cube sorting: the arm picks each cube and drops it into the tray of its color.

Classic IK control (no AI): the tool comes down nearly vertical over the cube, "grabs" it
with a simulated magnet (the claw is rigid), carries it over the tray and releases it.
When done, it shuffles the cubes randomly and starts again.

The workspace is computed from the limits in config/servo_calibration.yaml, so when you
calibrate the servos the cubes and trays automatically rearrange within reach.

    python scripts/pick_and_place.py
    python scripts/pick_and_place.py --speed 2          # twice as fast
    python scripts/pick_and_place.py --robot COM3       # mirror on the real arm
    python scripts/pick_and_place.py --headless --rounds 5   # no window, statistics only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mujoco  # noqa: E402

from arm_ai import ArmSim  # noqa: E402
from arm_ai.ik import solve_ik  # noqa: E402
from arm_ai.safety import SafetyChecker  # noqa: E402
from arm_ai.paths import MODELS_DIR  # noqa: E402

DOWN = np.array([0.0, 0.0, -1.0])
CUBE_HALF = 0.011
TRAY_HALF = 0.042          # tray interior
PICK_Z = 2 * CUBE_HALF + 0.003   # tool right on the cube's top face
ABOVE = 0.07               # approach height above the cube
DROP_Z = 0.075             # tool height when releasing over the tray
MAX_TILT = 35.0            # max tool tilt when picking (deg); more = reaches farther
SLOTS = 0.019 * np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]])  # drop spots inside the tray


class PickAndPlace:
    def __init__(self, sim: ArmSim, seed: int = 0, speed: float = 1.0, robot=None,
                 vision: str | None = None, weights: str | None = None, conf: float = 0.5):
        """vision: None = cube positions/colors from the simulator (ground truth),
        "yolo" = from a YOLO model on the overhead camera, "oracle" = from the camera's
        segmentation render (perfect detector, to test the pipeline)."""
        self.sim, self.speed, self.robot = sim, speed, robot
        self.rng = np.random.default_rng(seed)
        m = sim.model
        self.cubes = [m.body(i).name for i in range(m.nbody) if m.body(i).name.startswith("cube_")]
        self.base_xy = sim.data.joint("base_yaw").xanchor[:2].copy()
        self.viewer = None
        self.status = ""
        sim.set_target_marker(np.array([0, 0, -1.0]))  # hide the target sphere
        self.safety = SafetyChecker(sim)
        self.home = np.clip(np.zeros(sim.n_arm), sim.ctrl_low, sim.ctrl_high)  # straight-up arm
        self.base_box = self._base_footprint()
        self.detours = 0  # moves that had to go through the straight pose
        self._workspace = self._compute_workspace()

        self.camera = self.detector = self.on_detections = None
        if vision:
            from arm_ai.vision import OracleDetector, OverheadCamera, YoloDetector

            self.camera = OverheadCamera(sim.model, sim.data)
            if vision == "yolo":
                if not weights:
                    sys.exit("--vision yolo needs --weights (train one with scripts/train_yolo.py)")
                self.detector = YoloDetector(self.camera, weights, conf=conf)
            elif vision == "oracle":
                self.detector = OracleDetector(self.camera)
            else:
                raise ValueError(f"unknown vision mode: {vision}")

    def _base_footprint(self, margin=0.015):
        """Rectangle (xmin, xmax, ymin, ymax) covered by the base on the floor, with margin."""
        m, d = self.sim.model, self.sim.data
        base = m.body_parentid[m.jnt_bodyid[self.sim.arm_jnt[0]]]
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == base and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                pts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        if not pts:
            return None
        pts = np.concatenate(pts)
        return (pts[:, 0].min() - margin, pts[:, 0].max() + margin,
                pts[:, 1].min() - margin, pts[:, 1].max() + margin)

    def _over_base(self, xy):
        b = self.base_box
        return b is not None and b[0] < xy[0] < b[1] and b[2] < xy[1] < b[3]

    # ------------------------------------------------------------------ workspace
    def _ik_local(self, p, q0):
        """Fine position adjustment starting from a known nearby pose (always converges)."""
        q, err, ok = solve_ik(self.sim, p, q0=q0, tol=0.002, restarts=0, max_iters=100)
        return q if ok else None

    def _tilt_deg(self, q):
        return float(np.degrees(np.arccos(np.clip(self.sim.fk_tool_dir(q) @ DOWN, -1, 1))))

    def _polar(self, xy):
        v = xy - self.base_xy
        return float(np.linalg.norm(v)), float(np.degrees(np.arctan2(v[1], v[0])))

    def _compute_workspace(self, n_samples=150_000, max_tilt=MAX_TILT):
        """Sample arm poses and keep those that put the tool nearly vertical close to the
        floor, in front (+X), and that pass the safety check (no part collisions, no
        overloaded servos). Each point stores its pick pose and its approach pose."""
        t0 = time.time()
        sim = self.sim
        Q = self.rng.uniform(sim.ctrl_low, sim.ctrl_high, (n_samples, sim.n_arm))
        pts = []
        for q in Q:
            p = sim.fk(q)
            if not (0.015 < p[2] < 0.06):
                continue
            r, yaw = self._polar(p[:2])
            if abs(yaw) > 80 or self._tilt_deg(q) > max_tilt or self._over_base(p[:2]):
                continue
            q_pick = self._ik_local(np.r_[p[:2], PICK_Z], q)
            if q_pick is None or self._tilt_deg(q_pick) > max_tilt + 5:
                continue
            q_above = self._ik_local(np.r_[p[:2], PICK_Z + ABOVE], q_pick)
            if q_above is None:
                continue
            if not (self.safety.is_safe(q_pick) and self.safety.path_is_safe(q_above, q_pick)):
                continue
            pts.append((p[:2].copy(), r, yaw, q_pick, q_above))
        if len(pts) < 10:
            sys.exit("The reachable area is too small with the current calibration.")
        rs = np.array([p[1] for p in pts])
        yaws = np.array([p[2] for p in pts])
        print(f"Workspace: {len(pts)} poses, radius {rs.min():.2f}-{rs.max():.2f} m, "
              f"yaw {yaws.min():.0f}..{yaws.max():.0f} deg ({time.time() - t0:.1f} s)")
        self._drop_candidates = self._compute_drop_candidates(Q)
        return pts

    def _compute_drop_candidates(self, Q):
        """Poses with the tool at drop height, to the sides (|yaw| between 45 and 85 deg)."""
        sim, out = self.sim, {"red": [], "green": []}
        for q in Q:
            p = sim.fk(q)
            if not (DROP_Z - 0.02 < p[2] < DROP_Z + 0.03) or self._tilt_deg(q) > 45:
                continue
            r, yaw = self._polar(p[:2])
            if 45 <= abs(yaw) <= 85 and 0.15 <= r <= 0.26:
                out["red" if yaw > 0 else "green"].append((p[:2].copy(), r, yaw, q))
        return out

    def _place_trays(self):
        """Red tray on the left and green tray on the right, as far to the side as possible."""
        self.trays = {}
        for color in ("red", "green"):
            # prefer yaw ~70 deg and radius ~0.20 m
            cands = sorted(self._drop_candidates[color],
                           key=lambda c: abs(abs(c[2]) - 70) / 10 + abs(c[1] - 0.20) / 0.02)
            for xy, r, yaw, q in cands:
                q_drop = self._ik_local(np.r_[xy, DROP_Z], q)
                if q_drop is not None and self.safety.is_safe(q_drop):
                    self.trays[color] = (xy, q_drop)
                    break
            if color not in self.trays:
                sys.exit(f"Could not find a place for the {color} tray with the current calibration.")
            mocap = self.sim.model.body(f"tray_{color}").mocapid[0]
            self.sim.data.mocap_pos[mocap] = np.r_[self.trays[color][0], 0]

    def randomize(self):
        sim = self.sim
        sim.reset()
        sim.set_target_marker(np.array([0, 0, -1.0]))  # hide the RL target sphere
        for c in self.cubes:
            sim.detach(f"grab_{c}")
        self._place_trays()
        tray_xy = [t[0] for t in self.trays.values()]
        candidates = [p for p in self._workspace
                      if all(np.linalg.norm(p[0] - t) > 0.085 for t in tray_xy)]
        self.rng.shuffle(candidates)
        chosen = []
        for p in candidates:
            if all(np.linalg.norm(p[0] - c[0]) > 0.05 for c in chosen):
                chosen.append(p)
            if len(chosen) == len(self.cubes):
                break
        self.plan = {}
        m, d = sim.model, sim.data
        for cube, p in zip(self.cubes, chosen):
            adr = m.jnt_qposadr[m.body(cube).jntadr[0]]
            a = self.rng.uniform(0, np.pi / 2)
            d.qpos[adr:adr + 3] = np.r_[p[0], CUBE_HALF]
            d.qpos[adr + 3:adr + 7] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
            self.plan[cube] = p
        mujoco.mj_forward(m, d)
        sim.step(100)  # let the cubes settle

    # ------------------------------------------------------------------ motion
    def _tick(self, n_steps):
        self.sim.step(n_steps)
        if self.robot:
            self.robot.send(self.sim.arm_ctrl(), gripper=1.0)
        if self.viewer is not None:
            if not self.viewer.is_running():
                raise KeyboardInterrupt
            self.viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                                   mujoco.mjtGridPos.mjGRID_TOPLEFT, self.status, ""))
            self.viewer.sync()
            time.sleep(n_steps * self.sim.dt / self.speed)

    def move(self, q_goal, duration=1.0):
        """Go to q_goal; if the direct path passes through an unsafe pose, go to the
        straight-up pose (home) first and from there to the goal."""
        q0 = self.sim.arm_ctrl()
        if not self.safety.path_is_safe(q0, q_goal):
            self.detours += 1
            self._interp(self.home, duration)
        self._interp(q_goal, duration)

    def _interp(self, q_goal, duration):
        """Smooth (S-curve) joint-space interpolation, like a servo with a velocity profile."""
        q0 = self.sim.arm_ctrl()
        n = max(int(duration / 0.02), 1)
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self.sim.set_arm_targets(q0 + s * (q_goal - q0))
            self._tick(int(0.02 / self.sim.dt))

    def wait(self, seconds):
        for _ in range(int(seconds / 0.02)):
            self._tick(int(0.02 / self.sim.dt))

    # ------------------------------------------------------------------ task
    def _seeds_near(self, xy, max_dist=0.03):
        """Pick/approach poses of the closest workspace sample (IK seeds), or None."""
        dists = [np.linalg.norm(p[0] - xy) for p in self._workspace]
        i = int(np.argmin(dists))
        return None if dists[i] > max_dist else self._workspace[i][3:5]

    def _grab(self):
        """Magnet: attach whichever cube is right under the tool (None if there is none)."""
        tcp, d = self.sim.tcp_pos(), self.sim.data
        dist = {c: np.linalg.norm(tcp - (d.body(c).xpos + [0, 0, CUBE_HALF])) for c in self.cubes}
        cube = min(dist, key=dist.get)
        if dist[cube] > 0.02:
            return None
        self.sim.attach(f"grab_{cube}")
        return cube

    def pick_and_place_at(self, xy, color, label="cube", z_top=2 * CUBE_HALF, seeds=None,
                          tray_xy=None) -> str | None:
        """Pick whatever is at (x, y) (top face at height z_top) and drop it into the tray
        of `color`. Returns the name of the cube that was carried, or None."""
        sim = self.sim
        seeds = seeds if seeds is not None else self._seeds_near(xy)
        if seeds is None:
            print(f"  {label}: out of reach, skipping it")
            return None
        q_pick_seed, q_above_seed = seeds
        q_above = self._ik_local(np.r_[xy, PICK_Z + ABOVE], q_above_seed)
        q_pick = self._ik_local(np.r_[xy, z_top + 0.003], q_pick_seed)
        if q_above is None or q_pick is None:
            print(f"  {label}: out of reach, skipping it")
            return None

        self.status = f"Picking {label}"
        self.move(q_above, 1.2)
        self.move(q_pick, 0.6)
        self.wait(0.15)
        cube = self._grab()
        if cube is None:
            print(f"  {label}: nothing to grab there")
            self.move(q_above, 0.5)
            return None
        self.move(q_above, 0.6)

        # each cube goes to a different spot in the tray (2x2 grid) so they do not stack
        tray_xy_known, q_tray_seed = self.trays[color]
        tray_xy = tray_xy_known if tray_xy is None else tray_xy
        slot = self.slots_used[color] % len(SLOTS)
        self.slots_used[color] += 1
        drop_xy = tray_xy + SLOTS[slot]
        q_drop = self._ik_local(np.r_[drop_xy, DROP_Z], q_tray_seed)
        if q_drop is None:
            q_drop = q_tray_seed
        q_high = self._ik_local(np.r_[drop_xy, DROP_Z + 0.04], q_drop)
        self.status = f"Carrying {label} to the {color} tray"
        self.move(q_high if q_high is not None else q_drop, 1.4)
        self.move(q_drop, 0.4)
        sim.detach(f"grab_{cube}")
        self.wait(0.4)
        self.move(q_high if q_high is not None else q_drop, 0.4)
        return cube

    def pick_and_place(self, cube: str) -> bool:
        """Ground-truth mode: the cube's position and color come from the simulator."""
        pos = self.sim.data.body(cube).xpos.copy()
        color = cube.split("_")[1]
        return self.pick_and_place_at(pos[:2], color, label=cube, z_top=pos[2] + CUBE_HALF,
                                      seeds=self.plan[cube][3:5]) is not None

    # ------------------------------------------------------------------ vision
    def look(self):
        """Take a picture with the overhead camera and run the detector."""
        image = self.camera.render()
        detections = self.detector.detect(image)
        if self.on_detections is not None:
            self.on_detections(image, detections)
        return detections

    def _tray_positions(self, detections):
        """Tray centers seen by the camera (falls back to the known spot if not seen)."""
        seen = {}
        for det in detections:
            if not det.is_cube and (det.color not in seen or det.conf > seen[det.color].conf):
                seen[det.color] = det
        return {c: (seen[c].xy if c in seen else self.trays[c][0]) for c in ("red", "green")}

    def run_vision(self):
        """Sort the cubes using only what the camera sees: the detector decides where the
        cubes are, which color they are (= which tray) and where the trays are."""
        failed = []          # spots where a pick failed, so they are not retried forever
        looked_from_home = False
        for _ in range(3 * len(self.cubes)):
            self.status = "Looking..."
            dets = self.look()
            trays = self._tray_positions(dets)
            todo = [d for d in dets if d.is_cube
                    and all(np.any(np.abs(d.xy - t) > TRAY_HALF + 0.005) for t in trays.values())
                    and all(np.linalg.norm(d.xy - f) > 0.02 for f in failed)]
            if not todo:
                if looked_from_home:
                    break
                # the arm may be hiding something: look again from the straight-up pose
                self.move(self.home, 1.0)
                looked_from_home = True
                continue
            looked_from_home = False
            # front-most cube first so the arm does not sweep over the others
            target = min(todo, key=lambda d: abs(self._polar(d.xy)[1]))
            label = f"{target.label} ({target.conf:.2f})"
            if self.pick_and_place_at(target.xy, target.color, label=label,
                                      tray_xy=trays[target.color]) is None:
                failed.append(target.xy)

    def run_round(self) -> int:
        self.randomize()
        self.slots_used = {"red": 0, "green": 0}
        self.status = "Ready"
        self.wait(0.8)
        if self.detector is not None:
            self.run_vision()
        else:
            # front-most cubes first so the arm does not sweep over the others
            order = sorted(self.cubes, key=lambda c: abs(self.plan[c][2]))
            for c in order:
                self.pick_and_place(c)
        self.move(self.home, 1.5)
        ok = sum(self.in_correct_tray(c) for c in self.cubes)
        self.status = f"Sorted: {ok}/{len(self.cubes)}"
        print(self.status)
        self.wait(1.5)
        return ok

    def in_correct_tray(self, cube):
        color = cube.split("_")[1]
        p = self.sim.data.body(cube).xpos
        return bool(np.all(np.abs(p[:2] - self.trays[color][0]) < TRAY_HALF) and p[2] < 0.08)


def show_detections(image, detections):
    """Second window with what the overhead camera sees and what the detector found."""
    import cv2

    from arm_ai.vision import draw_detections

    cv2.imshow("overhead camera (detections)", draw_detections(image, detections))
    cv2.waitKey(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(MODELS_DIR / "pick_place.xml"))
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    ap.add_argument("--rounds", type=int, default=0, help="0 = forever (until the window is closed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--robot", default=None, help="serial port of the real arm, e.g. COM3")
    ap.add_argument("--headless", action="store_true", help="no window (for testing)")
    ap.add_argument("--vision", choices=["yolo", "oracle"], default=None,
                    help="find the cubes with the overhead camera instead of reading the simulator")
    ap.add_argument("--weights", default=None, help="YOLO weights (.pt) for --vision yolo")
    ap.add_argument("--conf", type=float, default=0.5, help="YOLO confidence threshold")
    args = ap.parse_args()

    sim = ArmSim(args.model)
    robot = None
    if args.robot:
        from arm_ai.hardware import ServoBridge

        robot = ServoBridge(args.robot)
    task = PickAndPlace(sim, seed=args.seed, speed=args.speed, robot=robot,
                        vision=args.vision, weights=args.weights, conf=args.conf)
    if args.vision and not args.headless:
        task.on_detections = show_detections

    rounds = 0
    try:
        if args.headless:
            totals = []
            for _ in range(max(args.rounds, 1)):
                totals.append(task.run_round())
            n = len(task.cubes)
            print(f"\nAverage: {np.mean(totals):.2f}/{n} cubes sorted correctly")
            return
        import mujoco.viewer

        with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
            task.viewer = viewer
            while viewer.is_running() and (args.rounds == 0 or rounds < args.rounds):
                task.run_round()
                rounds += 1
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
