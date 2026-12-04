"""Lower the claw tip onto the table at one point, step by step, holding at each height so a
person can say when it touches ("homing" the height). The arm STAYS at the last step.

    .venv/bin/mjpython scripts/touch_table.py --robot auto --z 40 20 10        # approach
    .venv/bin/mjpython scripts/touch_table.py --robot auto --z 5 3 1           # continue down
    .venv/bin/mjpython scripts/touch_table.py --robot auto --rest              # back to rest

Heights are the MODEL's claw tip height above the table (mm), at --x/--y (robot frame, mm),
tool pointing down. If the real tip touches at model height h, the model is h mm too high there
(the real arm sits h mm lower). Every step is checked in MuJoCo first (collisions, load) and
moves at most --max-speed. Never more than 10 mm per step below 10 mm of height.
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
from arm_ai.ik import solve_ik  # noqa: E402
from arm_ai.safety import SafetyChecker  # noqa: E402
from arm_ai.sim import SimToRobot, robot_to_sim  # noqa: E402


def ik_down(sim, conv, x, y, z, q0):
    """Claw tip at (x, y, z) mm, tool as close to straight down as reachable (≤ 25°)."""
    target = robot_to_sim(conv, [x, y, z])
    q, err, ok = solve_ik(sim, target, q0=q0, tool_dir=np.array([0, 0, -1.0]), dir_weight=0.1,
                          dir_tol=np.radians(25), tol=5e-4, restarts=8)
    q[4] = 0.0
    tip = conv.point(sim.fk(q))
    if not ok or np.linalg.norm(tip - [x, y, z]) > 1.5:  # (claw-floor contact allowed by the caller)
        raise RuntimeError(f"no pose puts the tip at ({x}, {y}, {z}) mm with the tool pointing down")
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=None, help="serial port or 'auto' (omit = dry run)")
    ap.add_argument("--x", type=float, default=170.0)
    ap.add_argument("--y", type=float, default=-14.0, help="-14 = straight in the arm's plane")
    ap.add_argument("--z", type=float, nargs="+", default=[40, 20, 10], help="model tip heights (mm)")
    ap.add_argument("--hold", type=float, default=4.0, help="seconds still at each height")
    ap.add_argument("--rest", action="store_true", help="just go back to rest")
    ap.add_argument("--max-speed", type=float, default=10.0)
    ap.add_argument("--shoulder-torque", type=float, default=10.0, help="kg·cm limit, 20 kg TD-8120MG (model)")
    ap.add_argument("--max-torque", type=float, default=6.5, help="kg·cm limit, elbow / wrist MG996R (model)")
    args = ap.parse_args()

    cal = load_calibration()
    sim = ArmSim()
    safety = SafetyChecker(sim)
    claw = sim.model.body("claw").id          # touching the table is the point: the claw may
    safety.floor_geoms = [g for g in safety.floor_geoms if sim.model.geom_bodyid[g] != claw]
    conv = SimToRobot(sim)
    robot, start = None, None
    if args.robot:
        from arm_ai.hardware import ServoBridge

        robot = ServoBridge(args.robot)
        start = robot.firmware_positions
        report = robot.command("?")
        errs0, pca_ok = board_health(report)
        if not start or not pca_ok:
            robot.close()
            sys.exit("board position unknown or PCA not answering: not moving")
    if start is None:
        start = channels_line(np.radians(REST), 90, cal)
    q_start, _ = servo_degrees_to_sim(start, cal)
    g = 90.0

    steps = []
    if args.rest:
        steps = [("rest", REST, g, 0.5)]
    else:
        zs = list(args.z)
        prev = conv.point(sim.fk(q_start))[2]
        for z in zs:
            if z < 10 and prev - z > 10.5:
                sys.exit(f"step to {z} mm is more than 10 mm below {prev:.0f} mm: go down in smaller steps")
            prev = z
        q = np.radians([0, -5, 75, 100, 0])
        for z in zs:
            q = ik_down(sim, conv, args.x, args.y, z, q)
            steps.append((f"tip at {z:g} mm", tuple(float(v) for v in np.round(np.degrees(q), 2)), g, args.hold))
    segs = plan(q_start, start[cal["gripper"]["channel"]], steps, args.max_speed, cal)
    print(f"Checking the path in MuJoCo (peak {args.max_speed}°/s, load limits: shoulder "
          f"{args.shoulder_torque}, elbow / wrist {args.max_torque} kg·cm):")
    ok, worst = check(segs, safety, args.shoulder_torque, cal)
    if worst[2] > args.max_torque or worst[3] > args.max_torque:
        print(f"  FAIL: elbow {worst[2]:.1f} / wrist {worst[3]:.1f} kg·cm > {args.max_torque}")
        ok = False
    for name, q_deg, gg, _ in steps:
        servo = channels_line(np.radians(q_deg), gg, cal)
        tilt = np.degrees(np.arccos(np.clip(-sim.fk_tool_dir(np.radians(q_deg))[2], -1, 1)))
        print(f"  {name:12s} sim {[round(v, 1) for v in q_deg]} → servo {[round(v, 1) for v in servo]}  "
              f"(tool {tilt:.0f}° from vertical)")
    if not ok:
        if robot:
            robot.close()
        sys.exit("Path rejected: nothing was sent.")
    if robot is None:
        print("Dry run OK. Add --robot auto to move the real arm.")
        return
    rep = robot.command("?")
    fw = float(rep.split(" SPD ")[1].split()[0]) if " SPD " in rep else None
    if fw:
        robot.command(f"S {min(600.0, 2 * args.max_speed):.0f}")
    t0 = time.time()

    def stamp(name, q, gg):
        print(f"    [{time.time() - t0:5.1f} s] at '{name}' (held {args.hold:g} s)")

    try:
        run_segments(segs, robot, sim, cal, None, after_step=stamp)
        print("Holding the last pose." if not args.rest else "At rest.")
    except KeyboardInterrupt:
        print("Stopped: the arm holds the last pose sent.")
    finally:
        time.sleep(0.3)
        if fw:
            robot.command(f"S {fw:.0f}")
        errs1, ok1 = board_health(robot.command("?"))
        if errs1 is not None and (not ok1 or errs1 > errs0):
            print("WARNING: I2C errors during the run: the arm may not have followed.")
        robot.close()


if __name__ == "__main__":
    main()
