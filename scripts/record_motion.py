"""Move the arm through poses and, at each one, record what the camera sees: a dataset.

    .venv/bin/python scripts/record_motion.py --preset look                     # dry run (no arm)
    .venv/bin/mjpython scripts/record_motion.py --preset look --robot auto      # real arm + camera
    .venv/bin/mjpython scripts/record_motion.py --poses my_poses.yaml --robot auto --settle 2

For every pose: the arm moves there (smooth, checked in MuJoCo first like arm_sequence.py),
waits --settle seconds (backlash and rubber bands settle), takes a full-resolution snapshot,
finds the claw's colored fingertips, and writes a CSV row:

    commanded servo degrees + simulation angles, model claw tip (x, y, z mm, robot frame),
    detected tip pixel(s), detected (x, y) at the model's height, difference model − camera,
    capture timestamps, image file.

Poses file (YAML): a list of {name: ..., q_deg: [base, shoulder, elbow, wrist_pitch, wrist_roll],
gripper: <servo deg>} in SIMULATION degrees (same as arm_sequence.py). Keep same-colored objects
off the table (the claw is found by color).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_sequence import REST, board_health, channels_line, check, plan, run_segments  # noqa: E402

from arm_ai import ARM_JOINTS, ArmSim  # noqa: E402
from arm_ai.calibration import load_calibration  # noqa: E402
from arm_ai.hardware import servo_degrees_to_sim  # noqa: E402
from arm_ai.paths import ROOT  # noqa: E402
from arm_ai.safety import SafetyChecker  # noqa: E402
from arm_ai.sim import SimToRobot  # noqa: E402
from arm_ai.vision import load_vision_config  # noqa: E402

# Claw in view of the overhead camera, tilted so the fingertips face it. Low load (≤ 4 kg·cm).
PRESETS = {
    "look": [
        {"name": "look center", "q_deg": [0, -10, 45, 85, 0], "gripper": 90},
    ],
    "look3": [
        {"name": "look center", "q_deg": [0, -10, 45, 85, 0], "gripper": 90},
        {"name": "look left", "q_deg": [20, -10, 45, 85, 0], "gripper": 90},
        {"name": "look right", "q_deg": [-20, -10, 45, 85, 0], "gripper": 90},
    ],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="look")
    ap.add_argument("--poses", help="YAML list of poses (overrides --preset)")
    ap.add_argument("--robot", default=None, help="serial port or 'auto' (omit = dry run)")
    ap.add_argument("--source", help="camera: armcam | http://IP:8080 | index (default config/vision.yaml)")
    ap.add_argument("--settle", type=float, default=1.5, help="seconds still before each snapshot")
    ap.add_argument("--max-speed", type=float, default=12.0, help="peak deg/s per joint")
    ap.add_argument("--max-torque", type=float, default=4.5, help="kg·cm per pitch servo (model)")
    ap.add_argument("--color", default="blue", help="fingertip plasticine color")
    ap.add_argument("--out", help="dataset folder (default datasets/motion_<date>)")
    ap.add_argument("--no-viewer", action="store_true")
    args = ap.parse_args()

    import yaml

    poses = yaml.safe_load(Path(args.poses).read_text()) if args.poses else PRESETS[args.preset]
    steps = [("rest", REST, 90, 0.5)]
    for p in poses:
        steps.append((p["name"], tuple(p["q_deg"]), float(p.get("gripper", 90)), 0.0))
    steps.append(("rest", REST, 90, 0.5))

    cal = load_calibration()
    sim = ArmSim()
    safety = SafetyChecker(sim)
    to_robot = SimToRobot(sim)

    robot, start = None, None
    if args.robot:
        from arm_ai.hardware import ServoBridge

        robot = ServoBridge(args.robot)
        start = robot.firmware_positions
        if not start:
            robot.close()
            sys.exit("The board did not report its position: not moving.")
        report = robot.command("?")
        print("board:", report)
        errs0, pca_ok = board_health(report)
        if not pca_ok:
            robot.close()
            sys.exit("The ESP32 cannot read the PCA9685: not moving.")
    if start is None:
        start = channels_line(np.radians(REST), 90, cal)
    q0, _ = servo_degrees_to_sim(start, cal)
    segs = plan(q0, start[cal["gripper"]["channel"]], steps, args.max_speed, cal)
    print(f"Checking the path in MuJoCo (peak {args.max_speed}°/s, torque limit {args.max_torque} kg·cm):")
    ok, worst = check(segs, safety, args.max_torque, cal)
    for p in poses:
        tip = to_robot.point(sim.fk(np.radians(p["q_deg"])))
        servo = channels_line(np.radians(p["q_deg"]), p.get("gripper", 90), cal)
        print(f"  {p['name']:14s} sim {p['q_deg']} → servo {[round(x, 1) for x in servo]} → claw tip "
              f"X {tip[0]:.0f} Y {tip[1]:.0f} Z {tip[2]:.0f} mm")
    if not ok:
        if robot:
            robot.close()
        sys.exit("Path rejected: nothing was sent.")
    if robot is None:
        print("Dry run OK. Add --robot auto to move the real arm and record.")
        return

    import cv2

    from arm_ai.vision.gripper import detect_claw
    from arm_ai.vision.sources import open_source
    from arm_ai.vision.workspace import Workspace

    cfg = load_vision_config()
    ws = Workspace.load(cfg["workspace_file"], cfg["camera_file"])
    src = open_source(args.source or cfg["source"])
    out = Path(args.out) if args.out else ROOT / "datasets" / time.strftime("motion_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    names = {p["name"] for p in poses}

    def capture(name, q, g):
        if name not in names:
            return
        t_cmd = time.time_ns()
        time.sleep(args.settle)
        img, meta = src.snapshot()
        k = len(rows)
        fname = f"pose_{k:03d}.jpg"
        cv2.imwrite(str(out / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        tip = to_robot.point(sim.fk(q))
        guess = ws.robot_to_pixel([tip])[0]
        claw = detect_claw(img, args.color, near=guess, near_px=300)
        row = {"idx": k, "name": name, "t_cmd_unix_ns": t_cmd,
               "t_capture_unix_ns": meta.get("x-capture-unix-ns", ""), "image": fname}
        for i, dg in enumerate(channels_line(q, g, cal)):
            row[f"servo{i}_deg"] = round(dg, 2)
        for j, n in enumerate(ARM_JOINTS):
            row[f"q_{n}_deg"] = round(float(np.degrees(q[j])), 3)
        row.update({"model_x": round(tip[0], 2), "model_y": round(tip[1], 2), "model_z": round(tip[2], 2),
                    "model_u": round(guess[0], 1), "model_v": round(guess[1], 1)})
        if claw is None:
            row.update({"n_tips": 0})
            print(f"  {name}: claw NOT found (expected near pixel {guess.round(0)})")
        else:
            p, yaw = claw.to_robot(ws, tip[2])
            row.update({"n_tips": len(claw.tips), "tip_u": round(claw.center[0], 2), "tip_v": round(claw.center[1], 2),
                        "cam_x": round(p[0], 2), "cam_y": round(p[1], 2),
                        "diff_x": round(p[0] - tip[0], 2), "diff_y": round(p[1] - tip[1], 2),
                        "opening_px": round(claw.opening_px, 1), "opening_dir_deg": "" if yaw is None else round(yaw, 1)})
            print(f"  {name}: claw seen at pixel {claw.center.round(0)} ({len(claw.tips)} tips) → "
                  f"X {p[0]:.1f} Y {p[1]:.1f} mm at Z {tip[2]:.0f}; model says X {tip[0]:.1f} Y {tip[1]:.1f}; "
                  f"difference {p[0] - tip[0]:+.1f}, {p[1] - tip[1]:+.1f} mm")
            vis = img.copy()
            for t in claw.tips:
                cv2.circle(vis, tuple(np.round(t).astype(int)), 14, (0, 255, 255), 2)
            cv2.drawMarker(vis, tuple(np.round(guess).astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
            cv2.imwrite(str(out / f"pose_{k:03d}_check.jpg"), vis)
        rows.append(row)

    fw_speed = None
    rep = robot.command("?")
    if " SPD " in rep:
        fw_speed = float(rep.split(" SPD ")[1].split()[0])
        robot.command(f"S {min(600.0, 2 * args.max_speed):.0f}")
    viewer = None
    if not args.no_viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
    try:
        run_segments(segs, robot, sim, cal, viewer, after_step=capture)
        print("Done.")
    except KeyboardInterrupt:
        print("Stopped: the arm holds the last pose sent.")
    finally:
        time.sleep(0.5)
        if fw_speed is not None:
            robot.command(f"S {fw_speed:.0f}")
        report = robot.command("?")
        errs1, pca_ok = board_health(report)
        if errs1 is not None and (not pca_ok or errs1 > errs0):
            print(f"WARNING: {errs1 - errs0} I2C errors during the run: the arm may not have followed.")
        robot.close()
        src.close()
        if viewer is not None:
            viewer.close()
        if rows:
            keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
            with open(out / "poses.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
            (out / "info.json").write_text(json.dumps({"settle_s": args.settle, "color": args.color,
                                                       "workspace": cfg["workspace_file"], "poses": poses}, indent=1))
            print(f"dataset: {out.relative_to(ROOT)} ({len(rows)} poses)")


if __name__ == "__main__":
    main()
