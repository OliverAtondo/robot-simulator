"""Pick an object off the table with the camera: find it, hover, correct with the camera, grasp.

    .venv/bin/python   scripts/pick_object.py                         # dry run: find + plan only
    .venv/bin/mjpython scripts/pick_object.py --robot auto            # real arm
    .venv/bin/mjpython scripts/pick_object.py --robot auto --color green --object-height 25

1. With the arm at rest (claw out of view) the camera finds the object: a dark compact blob
   (default) or a --color, and its position in mm (robot frame) at its top face height.
2. Height / reach correction measured by touching the table (config/homing.yaml): the real
   arm reaches farther, is rotated, and sits higher than the model there; targets are shifted.
3. Hover --hover mm above the object. The camera measures the claw (blue fingertips): the
   sideways error is corrected with the BASE, the reach error with shoulder / wrist; repeat.
4. Go down to --grasp-z, close to --grip, lift, hold, put it back, open, rest.
Gentle poses only: every servo >= 15° from its stops (the elbow never near its limit), lowest
maximum load (min_torque_ik); each move checked in MuJoCo first. Ctrl+C: the arm holds.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_sequence import REST, board_health, channels_line, check, plan, run_segments  # noqa: E402

from arm_ai import ArmSim  # noqa: E402
from arm_ai.calibration import load_calibration  # noqa: E402
from arm_ai.hardware import servo_degrees_to_sim  # noqa: E402
from arm_ai.ik import min_torque_ik  # noqa: E402
from arm_ai.paths import ROOT  # noqa: E402
from arm_ai.safety import SafetyChecker  # noqa: E402
from arm_ai.sim import SimToRobot  # noqa: E402
from arm_ai.vision import load_vision_config  # noqa: E402


def dark_mask(img):
    """Dark objects relative to THIS image's table brightness (the room light changes; the
    exposure is locked): darker than 45 % of the median brightness."""
    import cv2

    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
    return (v < 0.45 * float(np.median(v))).astype(np.uint8) * 255


def claw_depth_mm(sim) -> float:
    """How deep the claw can enclose an object: distance from the fingertips back to where the
    two fingers join (the "palm"), measured on the claw mesh (no material in the centre gap)."""
    m = sim.model
    d = sim._kin(np.radians([0, 20, 75, 100, 0]))
    g = m.geom("claw_geom").id
    mid = m.geom_dataid[g]
    V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    P = d.geom_xpos[g] + V @ d.geom_xmat[g].reshape(3, 3).T
    tool = d.xmat[sim.tool_body].reshape(3, 3) @ sim.tool_axis_local
    cad_tip = d.xpos[sim.tool_body] + d.xmat[sim.tool_body].reshape(3, 3) @ getattr(sim, "tcp_local_cad", m.site_pos[sim.tcp_id])
    r = P - cad_tip                                   # measured from the CAD tip (the mesh's own centre)
    back = -(r @ tool) * 1000
    across = (r @ d.xaxis[m.joint("wrist_pitch").id]) * 1000
    in_gap = np.abs(across) < 6
    return float(back[in_gap & (back > 0)].min()) if (in_gap & (back > 0)).any() else 50.0


def any_object_mask(img):
    """Anything that is not table, relative to THIS photo (the room light keeps changing):
    clearly more saturated than the table, or clearly darker."""
    import cv2

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s_med, v_med = float(np.median(hsv[..., 1])), float(np.median(hsv[..., 2]))
    m = (hsv[..., 1] > s_med + 45) | (hsv[..., 2] < 0.6 * v_med)
    return m.astype(np.uint8) * 255


def object_mask(img, color):
    from arm_ai.vision.gripper import color_mask

    if color == "any":
        return any_object_mask(img)
    return color_mask(img, color) if color else dark_mask(img)


def find_object(img, ws, color=None, height=30.0, near_px=None):
    """(x, y) mm of the most compact dark (or colored) blob within the arm's reach."""
    import cv2

    from arm_ai.vision.gripper import color_mask

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = object_mask(img, color)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if color:                                   # printed boxes: close the gaps left by text / logos
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    min_aspect = 0.08 if color else 0.5         # a colored target may be long (a box); a dark blob may be a shadow
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = mask.shape
    best = None
    for c in cs:
        a = cv2.contourArea(c)
        x, y, bw, bh = cv2.boundingRect(c)
        if not ((300 if near_px is not None else 1200) < a < 25000) or x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
            continue
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
        if min(rw, rh) / max(rw, rh) < min_aspect or a / cv2.contourArea(cv2.convexHull(c)) < (0.6 if color else 0.85):
            continue
        p = ws.pixel_to_robot(cx, cy, height)
        r = float(np.hypot(p[0], p[1]))
        if not 110 < r < 280:
            continue
        size = (rw * ws.mm_per_px(p[:2]), rh * ws.mm_per_px(p[:2]))
        if near_px is not None and np.hypot(cx - near_px[0], cy - near_px[1]) > 60:
            continue                            # only what is AT the given pixel, never another object
        score = -np.hypot(cx - near_px[0], cy - near_px[1]) if near_px is not None else a
        if best is None or score > best[6]:
            best = (p[:2], np.array([cx, cy]), a, size, ang, c, score)
    return None if best is None else best[:6]


def homing_correction():
    """(dθ deg, dR mm, dz mm): real − model at the touch point (config/homing.yaml)."""
    import yaml

    f = ROOT / "config" / "homing.yaml"
    if not f.exists():
        return 0.0, 0.0, 0.0
    c = yaml.safe_load(f.read_text())["contact"]
    m, r = np.array(c["model_tip_mm"]), np.array(c["camera_tip_xy_mm"])
    return (float(np.degrees(np.arctan2(r[1], r[0]) - np.arctan2(m[1], m[0]))),
            float(np.hypot(*r) - np.hypot(*m[:2])), float(0.0 - m[2]))


class Planner:
    def __init__(self, sim, safety, conv, cal):
        self.sim, self.safety, self.conv, self.cal = sim, safety, conv, cal

    def closing_dir(self, q):
        """Horizontal direction (robot frame, unit 2-D) the fingers close along, for pose q."""
        m = self.sim.model
        if not hasattr(self, "_a_local"):
            d0 = self.sim._kin(np.zeros(self.sim.n_arm))
            R0 = d0.xmat[self.sim.tool_body].reshape(3, 3)
            self._a_local = R0.T @ d0.xaxis[m.joint("wrist_pitch").id]
        d = self.sim._kin(q)
        a = d.xmat[self.sim.tool_body].reshape(3, 3) @ self._a_local
        v = np.array([a @ np.r_[self.conv.X, 0], a @ np.r_[self.conv.Y, 0]])
        return v / max(np.linalg.norm(v), 1e-9)

    def align_roll(self, q, want_dir):
        """Wrist roll so the fingers close along want_dir (robot frame, either sign)."""
        best, best_err = q, 1e9
        for r in np.radians(np.arange(-85, 86, 1.0)):
            qq = q.copy()
            qq[4] = r
            err = 1 - abs(self.closing_dir(qq) @ want_dir)
            if err < best_err:
                best, best_err = qq, err
        return best

    def pose(self, R, theta_deg, z, closing=None, extra_roll_deg=0.0):
        """Iterates _pose_once: with the real TCP 2 cm off the roll axis, rolling the wrist
        swings the TCP, so reach and heading are re-solved until it lands on (R, θ)."""
        R_cmd, th_cmd = R, theta_deg
        q = None
        for _ in range(4):
            q = self._pose_once(R_cmd, th_cmd, z, closing, extra_roll_deg)
            tip = self.conv.point(self.sim.fk(q))
            e_R = R - float(np.hypot(tip[0], tip[1]))
            e_th = theta_deg - float(np.degrees(np.arctan2(tip[1], tip[0])))
            if abs(e_R) < 1.0 and abs(e_th) < 0.3:
                break
            R_cmd += e_R
            th_cmd += e_th
        return q

    def _pose_once(self, R, theta_deg, z, closing=None, extra_roll_deg=0.0):
        """Gentle pose putting the MODEL claw tip at polar (R, θ) mm, height z mm; closing: the
        direction the fingers should close along (the wrist roll turns the claw to it)."""
        for margin in (15, 12):
            q, info = min_torque_ik(self.sim, self.safety, z / 1000, r=R / 1000, r_tol=0.003,
                                    max_tilt_deg=30, margin_deg=margin, cal=self.cal)
            if q is not None:
                break
        else:
            raise RuntimeError(f"no gentle pose for R {R:.0f} mm, z {z:.0f} mm")
        tip = self.conv.point(self.sim.fk(q))
        q[0] = np.radians(theta_deg) - np.arctan2(tip[1], tip[0])   # the BASE does the turning
        if closing is not None:
            q = self.align_roll(q, closing)
            q[4] = np.clip(q[4] + np.radians(extra_roll_deg), np.radians(-85), np.radians(85))
            tip2 = self.conv.point(self.sim.fk(q))          # rolling can move the tip a little
            q[0] += np.radians(theta_deg) - np.arctan2(tip2[1], tip2[0])
        return q


def add_box(conv, center_mm, size_mm, height_mm, yaw_deg):
    """MjSpec edit: a black box (mocap, no collisions) where the camera saw the object."""
    import mujoco

    from arm_ai.sim import robot_to_sim

    def edit(spec):
        c = robot_to_sim(conv, [center_mm[0], center_mm[1], height_mm / 2])
        b = spec.worldbody.add_body(name="object", pos=c.tolist(), mocap=True,
                                    quat=[np.cos(np.radians(yaw_deg) / 2), 0, 0, np.sin(np.radians(yaw_deg) / 2)])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[size_mm[0] / 2000, size_mm[1] / 2000, height_mm / 2000],
                   rgba=[0.05, 0.05, 0.05, 1], contype=0, conaffinity=0)
    return edit


def object_axes(img, ws, color, height, obj):
    """(short-side direction unit vector, short size mm, long size mm) of the object, robot frame."""
    import cv2

    from arm_ai.vision.gripper import color_mask

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = object_mask(img, color)
    if color:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    px = ws.robot_to_pixel([[obj[0], obj[1], height]])[0]
    c = min(cs, key=lambda c: abs(cv2.pointPolygonTest(c, (float(px[0]), float(px[1])), True)))
    P = ws.pixel_to_robot(c.reshape(-1, 2).astype(float), h_obj=height)[:, :2]
    (_cx, _cy), (w, l), ang = cv2.minAreaRect(P.astype(np.float32))
    a = np.radians(ang)
    d_w = np.array([np.cos(a), np.sin(a)])           # direction of the side of length w
    if w <= l:
        return d_w, float(w), float(l)
    return np.array([-d_w[1], d_w[0]]), float(l), float(w)


def object_extent_across_claw(img, ws, color, height, obj):
    """Object size (mm) along the claw's closing direction (⟂ to the arm's direction)."""
    import cv2

    from arm_ai.vision.gripper import color_mask

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = color_mask(img, color) if color else dark_mask(img)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    px = ws.robot_to_pixel([[obj[0], obj[1], height]])[0]
    c = min(cs, key=lambda c: abs(cv2.pointPolygonTest(c, (float(px[0]), float(px[1])), True)))
    P = ws.pixel_to_robot(c.reshape(-1, 2).astype(float), h_obj=height)[:, :2]
    across = np.array([-obj[1], obj[0]]) / np.hypot(*obj)
    return float(np.ptp(P @ across))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=None)
    ap.add_argument("--source", help="armcam | http://IP:8080 | index (default config/vision.yaml)")
    ap.add_argument("--color", help="object color (blue/green/red/yellow, or any = anything not table); default: dark object")
    ap.add_argument("--hsv", type=int, nargs=6, metavar=("H1", "S1", "V1", "H2", "S2", "V2"),
                    help="object color as an OpenCV HSV range (overrides --color), e.g. 95 150 60 110 255 255")
    ap.add_argument("--lift", type=float, help="real claw tip height to lift the object to (default: hover)")
    ap.add_argument("--place-dx", type=float, default=0.0, help="put it down this many mm forward (+X) of where it was")
    ap.add_argument("--place-dy", type=float, default=0.0, help="put it down this many mm to the robot's LEFT (+Y)")
    ap.add_argument("--aim-offset", type=float, nargs=2, metavar=("DX", "DY"),
                    help="measured: aim the MODEL's TCP this many mm (+X forward, +Y left) away from the object, "
                         "because the real claw lands that much the other way (replaces reach_correction_mm)")
    ap.add_argument("--near-px", type=float, nargs=2, metavar=("U", "V"),
                    help="pick the matching object closest to this pixel (when several match)")
    ap.add_argument("--object-height", type=float, help="mm (default: estimated from its size, as a cube)")
    ap.add_argument("--hover", type=float, help="real claw tip height for the first correction (default object + 40)")
    ap.add_argument("--grasp-z", type=float, help="real claw tip height when closing (default: half the object, ≥ 12 mm)")
    ap.add_argument("--open", type=float, default=None, help="gripper servo deg when open (default: calibration, 70)")
    ap.add_argument("--grip", type=float, default=None,
                    help="gripper servo deg when holding (default: grip_fraction, e.g. 90 %, of the measured "
                         "closed position; scripts/gripper_calibrate.py). Never above the measured closed (100 %) "
                         "nor 115: closing to an unmeasured 140 broke it (2026-12-04)")
    ap.add_argument("--max-speed", type=float, default=15.0)
    ap.add_argument("--no-correct", action="store_true", help="(no effect: the camera never corrects the claw)")
    ap.add_argument("--close-yaw", type=float, metavar="DEG",
                    help="robot-frame direction the fingers close along (0 = forward, 90 = left). For round "
                         "objects: keeps the same wrist roll on every try, so a measured --aim-offset stays valid")
    ap.add_argument("--surround", action="store_true",
                    help="go down with the gripper OPEN so the object is between the fingers, and HOLD there "
                         "(no closing, no lifting)")
    ap.add_argument("--hold-above", action="store_true",
                    help="stop with the claw just above the object (check height) and HOLD there, so a person "
                         "can say how far off it is; nothing is grasped")
    ap.add_argument("--no-viewer", action="store_true", help="no MuJoCo window")
    ap.add_argument("--homing", action="store_true",
                    help="apply the old reach/turn/height correction of config/homing.yaml (measured on the "
                         "previous table / camera). Off by default: the simulation matches the real arm now")
    ap.add_argument("--target", type=float, nargs=2, metavar=("X", "Y"),
                    help="object position in mm in the ARM's frame (X forward from the base center): "
                         "no camera at all; only the reach / height homing correction is used")
    args = ap.parse_args()
    if args.hsv:
        args.color = [(tuple(args.hsv[:3]), tuple(args.hsv[3:]))]
    gcal = load_calibration()["gripper"]
    GRIP_MAX = min(115.0, float(gcal["closed"]))          # firmware clamps the gripper to 70-115
    if args.open is None:
        args.open = float(gcal["open"])
    args.open = max(args.open, 70.0)
    if args.grip is None:
        frac = float(gcal.get("grip_fraction", 0.9))
        args.grip = round(float(gcal["open"]) + frac * (float(gcal["closed"]) - float(gcal["open"])), 1)
        print(f"gripper: closes to {args.grip:g}° ({frac * 100:g} % between open {gcal['open']} and closed {gcal['closed']})")
    if args.grip > GRIP_MAX:
        sys.exit(f"--grip {args.grip:g} refused: never more than {GRIP_MAX:g} (the pressure sensor is not a "
                 "substitute for a measured closed limit)")

    import cv2

    from arm_ai.vision.gripper import detect_claw
    from arm_ai.vision.sources import open_source
    from arm_ai.vision.workspace import Workspace

    cal = load_calibration()
    conv = SimToRobot(ArmSim())
    dth, dR, dz = homing_correction() if args.homing else (0.0, 0.0, 0.0)
    size, yaw, h = (40.0, 40.0), 0.0, args.object_height or 30.0
    close_dir = None
    obj_contour = None
    if args.target:
        src = ws = None
        obj, obj_px = np.array(args.target, float), None
        dth = 0.0       # the turn part was relative to a camera frame; here X is the arm's own forward
        print(f"object at X {obj[0]:.1f} Y {obj[1]:.1f} mm (given, arm frame, no camera)")
        if args.close_yaw is not None:
            close_dir = np.array([np.cos(np.radians(args.close_yaw)), np.sin(np.radians(args.close_yaw))])
    else:
        vcfg = load_vision_config()
        ws = Workspace.load(vcfg["workspace_file"], vcfg["camera_file"])
        src = open_source(args.source or vcfg["source"])
        img, _ = src.snapshot()
        cv2.imwrite(str(ROOT / "snapshots" / "pick_before.jpg"), img)
        found = find_object(img, ws, args.color, h, args.near_px)
        if found is None:
            src.close()
            sys.exit("no object found within reach (dark compact thing, 11-28 cm from the base)")
        obj, obj_px, area, size, ang, obj_contour = found
        if args.object_height is None:          # a cube: side seen at its top face
            s_px = np.sqrt(area)
            H = ws.camera_position()[2]
            h = float(np.clip(s_px * H / (ws.K[0, 0] + s_px), 10, 80))
            obj = ws.pixel_to_robot(obj_px[0], obj_px[1], h)[:2]
        close_dir, short, long_ = object_axes(img, ws, args.color, h, obj)
        if args.close_yaw is not None:
            close_dir = np.array([np.cos(np.radians(args.close_yaw)), np.sin(np.radians(args.close_yaw))])
        yaw = float(np.degrees(np.arctan2(close_dir[1], close_dir[0])))
        size = (short, long_)
        print(f"object at X {obj[0]:.1f} Y {obj[1]:.1f} mm, {short:.0f} x {long_:.0f} mm, {h:.0f} mm tall; "
              f"the claw will close across its {short:.0f} mm side (pixel {obj_px.round(0)})")
    claw_color = [tuple(map(tuple, (load_vision_config().get("claw_hsv") or [])))] or "blue"
    claw_color = claw_color if claw_color[0] else "blue"
    hover_r = args.hover or h + 40.0
    pre_r = h + 12.0                               # second camera check, just above the object
    # TCP at the object's centre height, but never so low that the claw's palm reaches the top
    # of the object (the fingers only enclose `depth` mm), and never below 12 mm.
    depth = claw_depth_mm(ArmSim())
    grasp_r = args.grasp_z or max(0.5 * h, h - (depth - 8.0), 12.0)
    print(f"claw encloses {depth:.0f} mm from the tip → the palm stays ≥ 8 mm above the object's top")
    print(f"homing correction (real − model): turn {dth:+.1f}°, reach {dR:+.1f} mm, height {dz:+.1f} mm")
    print(f"real claw tip heights: hover {hover_r:.0f}, check {pre_r:.0f}, close at {grasp_r:.0f} mm "
          f"(table = 0; never lower)")
    R_obj, th_obj = float(np.hypot(*obj)), float(np.degrees(np.arctan2(obj[1], obj[0])))
    import yaml as _yaml

    geo = _yaml.safe_load((ROOT / "config" / "arm_geometry.yaml").read_text()) or {}
    reach_fix = 0.0 if args.aim_offset else float(geo.get("reach_correction_mm", 0.0))
    aim = obj.copy()
    if args.aim_offset:                         # measured on a previous try (e.g. a dot where it landed)
        aim = obj + np.array(args.aim_offset)
        print(f"aim offset: model TCP aimed {args.aim_offset[0]:+g}, {args.aim_offset[1]:+g} mm from the object")
    elif reach_fix:
        print(f"reach correction: +{reach_fix:g} mm (config/arm_geometry.yaml)")
        aim = obj * (1 + reach_fix / max(R_obj, 1e-6))
    R_aim, th_aim = float(np.hypot(*aim)), float(np.degrees(np.arctan2(aim[1], aim[0])))
    target = {"R": R_aim - dR, "th": th_aim - dth, "roll": 0.0}  # what to ask the MODEL for

    sim = ArmSim(spec_edit=add_box(conv, obj, size, h, yaw))     # box x = the side the claw closes on     # the object in the simulation
    safety = SafetyChecker(sim)
    claw_body = sim.model.body("claw").id
    safety.floor_geoms = [g for g in safety.floor_geoms if sim.model.geom_bodyid[g] != claw_body]
    conv = SimToRobot(sim)
    P = Planner(sim, safety, conv, cal)
    mocap = sim.model.body_mocapid[sim.model.body("object").id]
    viewer = None
    if not args.no_viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 150, -25, 0.75
        viewer.cam.lookat[:] = sim.data.mocap_pos[mocap]

    robot, fw = None, None
    q_now, g_now = np.radians(REST), 90.0
    if args.robot:
        from arm_ai.hardware import ServoBridge

        robot = ServoBridge(args.robot)
        start = robot.firmware_positions
        rep = robot.command("?")
        errs0, pca_ok = board_health(rep)
        if not start or not pca_ok:
            robot.close()
            if src is not None:
                src.close()
            sys.exit("board position unknown or PCA not answering: not moving")
        q_now, _ = servo_degrees_to_sim(start, cal)
        g_now = start[cal["gripper"]["channel"]]
        fw = float(rep.split(" SPD ")[1].split()[0]) if " SPD " in rep else None
        if fw:
            robot.command(f"S {min(600.0, 2 * args.max_speed):.0f}")

    hold = {"on": False, "offset": None}

    def on_tick(name, q, g):                      # the simulated object rides in the claw
        if hold["on"]:
            sim.data.mocap_pos[mocap] = sim.data.site_xpos[sim.tcp_id] + hold["offset"]

    def after_step(name, q, g):
        if name == "close" and robot is not None:      # fingertip pressure sensor (firmware PRES / GRIP)
            rep = robot.command("?")
            if " PRES " in rep:
                pr = float(rep.split(" PRES ")[1].split()[0])
                stopped = rep.split(" GRIP ")[1].split()[0] == "1" if " GRIP " in rep else False
                print(f"  pressure {pr:.0f}/255" + ("  → the gripper stopped on the object: HELD" if stopped
                                                    else "  → no stop: nothing between the fingers?"))
        if name == "close":
            hold["on"], hold["offset"] = True, sim.data.mocap_pos[mocap] - sim.data.site_xpos[sim.tcp_id]
        elif name == "open":
            hold["on"] = False

    def go(steps, label):
        nonlocal q_now, g_now
        segs = plan(q_now, g_now, steps, args.max_speed, cal)
        ok, worst = check(segs, safety, 10.0, cal)            # shoulder: 20 kg servo
        if not ok or worst[2] > 6.5 or worst[3] > 6.5:
            raise RuntimeError(f"{label}: rejected by the MuJoCo check (elbow {worst[2]:.1f}, wrist {worst[3]:.1f} kg·cm)")
        for name, qd, gg, _ in steps:
            sv = channels_line(np.radians(qd), gg, cal)
            print(f"  {name:16s} servo {[round(v, 1) for v in sv]}")
        if robot is not None or viewer is not None:
            run_segments(segs, robot, sim, cal, viewer, after_step=after_step, on_tick=on_tick)
        q_now, g_now = np.radians(steps[-1][1]), steps[-1][2]

    def deg(q):
        return tuple(float(v) for v in np.round(np.degrees(q), 2))

    corrected = {"on": False}          # after a camera correction the MODEL aims off on purpose

    roll_sign = {"s": None}

    def camera_fix(z_real, label, gain=0.6):
        """Claw vs object seen by the camera at the claw's height. Sideways → base, reach →
        shoulder / wrist, the fingertip line's angle → wrist roll. 60 % of the error per step
        (the gear play makes full steps overshoot)."""
        last_roll_err = None
        for it in range(4):
            time.sleep(0.8)
            shot, _ = src.snapshot()
            cv2.imwrite(str(ROOT / "snapshots" / f"pick_{label.replace(' ', '_')}_{it}.jpg"), shot)
            if obj_contour is not None:            # a blue object must not be taken for the fingertips
                cv2.drawContours(shot, [obj_contour], -1, (128, 128, 128), thickness=-1)
                cv2.drawContours(shot, [obj_contour], -1, (128, 128, 128), thickness=12)
            claw = detect_claw(shot, claw_color, near=obj_px, near_px=300, min_area=30)
            if claw is not None and len(claw.tips) == 2:
                a2, b2 = (ws.pixel_to_robot(t[0], t[1], z_real + 5)[:2] for t in claw.tips)
                if not 35 <= np.linalg.norm(a2 - b2) <= 65:
                    claw = None                   # two blobs, but not the fingertips' spacing
            elif claw is not None:
                claw = None                       # a single blue blob is not proof of the claw
            if claw is None:
                print(f"  camera ({label}): both fingertips not seen, keeping the plan")
                return
            p, _ = claw.to_robot(ws, z_real + 5)
            e_lat = np.degrees(np.arctan2(obj[1], obj[0]) - np.arctan2(p[1], p[0]))
            e_R = R_obj - float(np.hypot(p[0], p[1]))
            e_roll, extra = 0.0, ""
            if len(claw.tips) == 2 and close_dir is not None:
                a, b = (ws.pixel_to_robot(t[0], t[1], z_real + 5)[:2] for t in claw.tips)
                line = np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))
                want = np.degrees(np.arctan2(close_dir[1], close_dir[0]))
                e_roll = (want - line + 90) % 180 - 90
                extra = f", fingertips {np.linalg.norm(a - b):.0f} mm apart, turned {-e_roll:+.1f}° from the object's side"
            print(f"  camera ({label}): claw at X {p[0]:.1f} Y {p[1]:.1f} → off by {e_R:+.1f} mm in reach, "
                  f"{e_lat:+.1f}° sideways{extra}")
            if abs(e_R) < 3 and abs(e_lat) < 1.0 and abs(e_roll) < 4:
                return
            if abs(e_roll) >= 4:
                if roll_sign["s"] is None:            # model: how the line turns per degree of roll
                    q0 = P.pose(target["R"], target["th"], z_real - dz, close_dir, target["roll"])
                    q1 = q0.copy()
                    q1[4] += np.radians(1.0)
                    c0, c1 = P.closing_dir(q0), P.closing_dir(q1)
                    roll_sign["s"] = 1.0 if c0[0] * c1[1] - c0[1] * c1[0] > 0 else -1.0   # 2-D cross
                elif last_roll_err is not None and abs(e_roll) > abs(last_roll_err) + 2:
                    roll_sign["s"] *= -1                  # the real wrist turns the other way
                    print("  camera: the wrist turns opposite to the model, flipping the roll correction")
                target["roll"] += roll_sign["s"] * gain * e_roll
                last_roll_err = e_roll
            target["th"] += float(np.clip(gain * e_lat, -6, 6))
            target["R"] += float(np.clip(gain * e_R, -20, 20))
            corrected["on"] = True
            q = P.pose(target["R"], target["th"], z_real - dz, close_dir, target["roll"])
            go([(f"{label} fix {it + 1}", deg(q), args.open, 0.3)], "correction")

    try:
        q_h = P.pose(target["R"], target["th"], hover_r - dz, close_dir, target["roll"])
        go([("rest + open", REST, args.open, 0.3), ("hover", deg(q_h), args.open, 0.8)], "approach")
        # Rule: the action is vision-agnostic. The camera detects OBJECTS (before / after) and never
        # locates or corrects the claw: the arm goes where its model + calibration put it.
        use_cam = False
        if use_cam:
            camera_fix(hover_r, "hover")
        q_p = P.pose(target["R"], target["th"], pre_r - dz, close_dir, target["roll"])
        go([("check height", deg(q_p), args.open, 0.6)], "check height")
        if use_cam:
            camera_fix(pre_r, "just above")
        if args.hold_above:
            tip = conv.point(sim.fk(np.radians(deg(q_p))))
            print(f"HOLDING just above the object: the model's TCP is at X {tip[0]:.1f} Y {tip[1]:.1f}, "
                  f"{tip[2]:.0f} mm up (object centre X {obj[0]:.1f} Y {obj[1]:.1f}). Tell how far off the claw is.")
            return
        q_g = P.pose(target["R"], target["th"], grasp_r - dz, close_dir, target["roll"])
        q_l = P.pose(target["R"], target["th"], (args.lift or hover_r) - dz, close_dir, target["roll"])
        tip = conv.point(sim.fk(q_g))                 # where the MODEL's TCP closes
        if close_dir is not None:
            cd = P.closing_dir(q_g)
            print(f"  claw closing direction vs the object's short side: "
                  f"{np.degrees(np.arccos(min(1.0, abs(cd @ close_dir)))):.1f}° apart (wrist roll {np.degrees(q_g[4]):+.0f}°)")
        print(f"  TCP at closing: X {tip[0]:.1f} Y {tip[1]:.1f} Z {tip[2]:.1f} mm; object centre X {obj[0]:.1f} "
              f"Y {obj[1]:.1f} Z {h / 2:.1f} → off by {tip[0] - obj[0]:+.1f}, {tip[1] - obj[1]:+.1f} mm"
              + ("  (the --homing correction shifts it on purpose)" if args.homing else ""))
        if corrected["on"]:
            print("  (the camera saw the REAL claw and moved the aim to put it on the centre)")
        elif not args.homing and np.hypot(tip[0] - aim[0], tip[1] - aim[1]) > 5:
            raise RuntimeError("the TCP would not close at the object's centre")
        if args.surround:                          # fingers open around the object, nothing squeezed
            go([("down", deg(q_g), args.open, 0.6)], "surround")
            print(f"HOLDING with the object between the OPEN fingers: model TCP X {tip[0]:.1f} Y {tip[1]:.1f} "
                  f"Z {tip[2]:.1f} mm (object centre X {obj[0]:.1f} Y {obj[1]:.1f}). The gripper did not close.")
            return
        # where to put it down: the same corrections (camera / homing) shifted by --place-dx/dy
        place = obj + np.array([args.place_dx, args.place_dy])
        tp = {"R": float(np.hypot(*place)) + (target["R"] - R_obj),
              "th": float(np.degrees(np.arctan2(place[1], place[0]))) + (target["th"] - th_obj)}
        moved = bool(args.place_dx or args.place_dy)
        q_pu = P.pose(tp["R"], tp["th"], (args.lift or hover_r) - dz, close_dir, target["roll"]) if moved else q_l
        q_pd = P.pose(tp["R"], tp["th"], grasp_r + 2 - dz, close_dir, target["roll"]) if moved else q_g
        if moved:
            print(f"  put down at X {place[0]:.1f} Y {place[1]:.1f} mm ({args.place_dx:+g}, {args.place_dy:+g} mm)")
        steps = [("down", deg(q_g), args.open, 0.4), ("close", deg(q_g), args.grip, 0.8),
                 ("lift", deg(q_l), args.grip, 1.0 if moved else 3.0)]
        if moved:
            steps.append(("carry", deg(q_pu), args.grip, 0.5))
        steps += [("put down", deg(q_pd), args.grip, 0.4), ("open", deg(q_pd), args.open, 0.5),
                  ("up", deg(q_pu), args.open, 0.2), ("rest", REST, 90.0, 0.3)]
        go(steps, "grasp")
        print("Done." if robot is not None else "Simulation done (camera corrections run only on the real arm).")
    except KeyboardInterrupt:
        print("Stopped: the arm holds the last pose sent.")
    except (RuntimeError, ValueError) as e:
        print("NOT moved further:", e)
    finally:
        if src is not None:
            src.close()
        if robot is not None:
            time.sleep(0.3)
            if fw:
                robot.command(f"S {fw:.0f}")
            final = robot.command("?")
            errs1, ok1 = board_health(final)
            if " FIX " in final:                       # PCA watchdog + sensor diagnostics of this run
                print(f"board: PCA fixes {final.split(' FIX ')[1].split()[0]}, max pressure "
                      f"{final.split(' PMAX ')[1].split()[0] if ' PMAX ' in final else '?'}, "
                      f"gripper latched {'yes' if ' GRIP 1' in final else 'no'}, I2C errors {errs1}")
            if errs1 is not None and (not ok1 or errs1 > errs0):
                print("WARNING: I2C errors during the run: the arm may not have followed.")
            robot.close()
        if viewer is not None:
            time.sleep(1.0)
            viewer.close()


if __name__ == "__main__":
    main()
