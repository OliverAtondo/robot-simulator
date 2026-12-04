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


def find_object(img, ws, color=None, height=30.0):
    """(x, y) mm of the most compact dark (or colored) blob within the arm's reach."""
    import cv2

    from arm_ai.vision.gripper import color_mask

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = color_mask(img, color) if color else (hsv[..., 2] < 70).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = mask.shape
    best = None
    for c in cs:
        a = cv2.contourArea(c)
        x, y, bw, bh = cv2.boundingRect(c)
        if not (1200 < a < 25000) or x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
            continue
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
        if min(rw, rh) / max(rw, rh) < 0.5 or a / cv2.contourArea(cv2.convexHull(c)) < 0.85:
            continue
        p = ws.pixel_to_robot(cx, cy, height)
        r = float(np.hypot(p[0], p[1]))
        if not 110 < r < 280:
            continue
        size = (rw * ws.mm_per_px(p[:2]), rh * ws.mm_per_px(p[:2]))
        if best is None or a > best[2]:
            best = (p[:2], np.array([cx, cy]), a, size, ang)
    return best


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

    def pose(self, R, theta_deg, z):
        """Gentle pose putting the MODEL claw tip at polar (R, θ) mm, height z mm."""
        for margin in (15, 12):
            q, info = min_torque_ik(self.sim, self.safety, z / 1000, r=R / 1000, r_tol=0.003,
                                    max_tilt_deg=30, margin_deg=margin, cal=self.cal)
            if q is not None:
                break
        else:
            raise RuntimeError(f"no gentle pose for R {R:.0f} mm, z {z:.0f} mm")
        tip = self.conv.point(self.sim.fk(q))
        q[0] = np.radians(theta_deg) - np.arctan2(tip[1], tip[0])   # the BASE does the turning
        return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=None)
    ap.add_argument("--source", help="armcam | http://IP:8080 | index (default config/vision.yaml)")
    ap.add_argument("--color", help="object color (blue/green/red/yellow); default: dark object")
    ap.add_argument("--object-height", type=float, default=30.0, help="mm")
    ap.add_argument("--hover", type=float, default=60.0, help="real claw tip height above the table to correct at")
    ap.add_argument("--grasp-z", type=float, default=12.0, help="real claw tip height when closing (mm)")
    ap.add_argument("--open", type=float, default=80.0, help="gripper servo deg (+ closes)")
    ap.add_argument("--grip", type=float, default=110.0, help="gripper servo deg when holding")
    ap.add_argument("--max-speed", type=float, default=15.0)
    ap.add_argument("--no-correct", action="store_true", help="skip the camera correction at hover")
    ap.add_argument("--target", type=float, nargs=2, metavar=("X", "Y"),
                    help="object position in mm in the ARM's frame (X forward from the base center): "
                         "no camera at all; only the reach / height homing correction is used")
    args = ap.parse_args()

    import cv2

    from arm_ai.vision.gripper import detect_claw
    from arm_ai.vision.sources import open_source
    from arm_ai.vision.workspace import Workspace

    cal = load_calibration()
    sim = ArmSim()
    safety = SafetyChecker(sim)
    claw_body = sim.model.body("claw").id
    safety.floor_geoms = [g for g in safety.floor_geoms if sim.model.geom_bodyid[g] != claw_body]
    conv = SimToRobot(sim)
    P = Planner(sim, safety, conv, cal)
    dth, dR, dz = homing_correction()
    if args.target:
        src = ws = None
        obj, obj_px = np.array(args.target, float), None
        dth = 0.0       # the turn part was relative to a camera frame; here X is the arm's own forward
        print(f"object at X {obj[0]:.1f} Y {obj[1]:.1f} mm (given, arm frame, no camera)")
    else:
        vcfg = load_vision_config()
        ws = Workspace.load(vcfg["workspace_file"], vcfg["camera_file"])
        src = open_source(args.source or vcfg["source"])
        img, _ = src.snapshot()
        found = find_object(img, ws, args.color, args.object_height)
        if found is None:
            src.close()
            sys.exit("no object found within reach (dark compact thing, 11-28 cm from the base)")
        obj, obj_px, _a, size, _ang = found
        print(f"object at X {obj[0]:.1f} Y {obj[1]:.1f} mm, about {size[0]:.0f} x {size[1]:.0f} mm (pixel {obj_px.round(0)})")
    print(f"homing correction (real − model): turn {dth:+.1f}°, reach {dR:+.1f} mm, height {dz:+.1f} mm")
    R_obj, th_obj = float(np.hypot(*obj)), float(np.degrees(np.arctan2(obj[1], obj[0])))
    target = {"R": R_obj - dR, "th": th_obj - dth}               # what to ask the MODEL for

    robot = None
    q_now, g_now = np.radians(REST), 90.0
    if args.robot:
        from arm_ai.hardware import ServoBridge

        robot = ServoBridge(args.robot)
        start = robot.firmware_positions
        rep = robot.command("?")
        errs0, pca_ok = board_health(rep)
        if not start or not pca_ok:
            robot.close()
            src.close()
            sys.exit("board position unknown or PCA not answering: not moving")
        q_now, _ = servo_degrees_to_sim(start, cal)
        g_now = start[cal["gripper"]["channel"]]
        fw = float(rep.split(" SPD ")[1].split()[0]) if " SPD " in rep else None
        if fw:
            robot.command(f"S {min(600.0, 2 * args.max_speed):.0f}")

    def go(steps, label):
        nonlocal q_now, g_now
        segs = plan(q_now, g_now, steps, args.max_speed, cal)
        ok, worst = check(segs, safety, 10.0, cal)            # shoulder: 20 kg servo
        if not ok or worst[2] > 6.5 or worst[3] > 6.5:
            raise RuntimeError(f"{label}: rejected by the MuJoCo check (elbow {worst[2]:.1f}, wrist {worst[3]:.1f} kg·cm)")
        for name, qd, gg, _ in steps:
            sv = channels_line(np.radians(qd), gg, cal)
            print(f"  {name:16s} servo {[round(v, 1) for v in sv]}")
        if robot is not None:
            run_segments(segs, robot, sim, cal)
        q_now, g_now = np.radians(steps[-1][1]), steps[-1][2]

    def deg(q):
        return tuple(float(v) for v in np.round(np.degrees(q), 2))

    try:
        hover_m = args.hover - dz
        grasp_m = args.grasp_z - dz
        q_h = P.pose(target["R"], target["th"], hover_m)
        go([("rest + open", REST, args.open, 0.3), ("hover", deg(q_h), args.open, 0.8)], "approach")
        if robot is not None and not args.no_correct and src is not None:
            for it in range(3):                                # camera correction at hover
                time.sleep(0.8)
                shot, _ = src.snapshot()
                claw = detect_claw(shot, "blue", near=obj_px, near_px=260)
                if claw is None:
                    print("  camera: claw not seen, keeping the plan")
                    break
                p, _ = claw.to_robot(ws, args.hover + 5)
                e_lat = np.degrees(np.arctan2(obj[1], obj[0]) - np.arctan2(p[1], p[0]))
                e_R = R_obj - float(np.hypot(p[0], p[1]))
                print(f"  camera: claw at X {p[0]:.1f} Y {p[1]:.1f} → off by {e_R:+.1f} mm in reach, {e_lat:+.1f}° sideways")
                if abs(e_R) < 3 and abs(e_lat) < 1.0:
                    break
                target["th"] += float(np.clip(e_lat, -8, 8))       # the base fixes sideways
                target["R"] += float(np.clip(e_R, -25, 25))
                q_h = P.pose(target["R"], target["th"], hover_m)
                go([(f"hover fix {it + 1}", deg(q_h), args.open, 0.3)], "correction")
        q_g = P.pose(target["R"], target["th"], grasp_m)
        q_l = P.pose(target["R"], target["th"], hover_m)          # lift back to the hover height
        go([("down", deg(q_g), args.open, 0.4), ("close", deg(q_g), args.grip, 0.8),
            ("lift", deg(q_l), args.grip, 3.0), ("put down", deg(q_g), args.grip, 0.4),
            ("open", deg(q_g), args.open, 0.5), ("up", deg(q_l), args.open, 0.2),
            ("rest", REST, 90.0, 0.3)], "grasp")
        print("Done." if robot is not None else "Dry run OK (the camera correction runs only on the real arm).")
    except KeyboardInterrupt:
        print("Stopped: the arm holds the last pose sent.")
    except RuntimeError as e:
        print("NOT moved further:", e)
    finally:
        if src is not None:
            src.close()
        if robot is not None:
            time.sleep(0.3)
            if fw:
                robot.command(f"S {fw:.0f}")
            errs1, ok1 = board_health(robot.command("?"))
            if errs1 is not None and (not ok1 or errs1 > errs0):
                print("WARNING: I2C errors during the run: the arm may not have followed.")
            robot.close()


if __name__ == "__main__":
    main()
