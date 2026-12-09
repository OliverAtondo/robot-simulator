"""Smooth step sequence on the real arm (and the simulation at the same time).

    .venv/bin/python   scripts/arm_sequence.py                       # dry run: check + mapping only
    .venv/bin/mjpython scripts/arm_sequence.py --robot auto          # real arm + viewer
    .venv/bin/mjpython scripts/arm_sequence.py --robot auto --loops 2

The sequence keeps the arm folded in a "Z" (shoulder / elbow / wrist bent against each
other) so its weight stays over the base: never stretched out horizontally. Every step is
a minimum-jerk move (starts and stops with zero velocity and acceleration) with a peak
speed of --max-speed deg/s.

BEFORE moving anything the whole path is checked in MuJoCo, every 20 ms sample:
  - no collision with the floor / itself (SafetyChecker),
  - gravity torque of every pitch servo <= --max-torque kg·cm (MG996R stall ≈ 11 at 6 V),
and the per-servo mapping (sim angle → measured direction → servo degrees) is printed.
If anything fails, nothing is sent.

The gripper is driven in servo degrees between GRIPPER_OPEN and GRIPPER_HOLD only: the
"closed" value in servo_calibration.yaml is still an estimate, so it never squeezes.
Ctrl+C: stops sending; the ESP32 holds the last pose.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai import ARM_JOINTS, ArmSim, play  # noqa: E402
from arm_ai.calibration import load_calibration  # noqa: E402
from arm_ai.hardware import servo_degrees_to_sim  # noqa: E402
from arm_ai.safety import SafetyChecker  # noqa: E402

TICK = 0.02
GRIPPER_OPEN, GRIPPER_HOLD = 80.0, 110.0   # servo degrees (+ closes on this arm)

# (name, sim q in degrees: base_yaw, shoulder, elbow, wrist_pitch, wrist_roll, gripper servo deg, pause s)
REST = (0, 15, -30, 25, 0)
UP = (0, 5, -10, 10, 0)
CROUCH = (0, -20, 35, 80, 0)          # Z fold: gripper low and in front, weight over the base
SEQUENCE = [
    ("rest",                 REST, 90, 0.5),
    ("stand up",             UP, 90, 0.5),
    ("open gripper",         UP, GRIPPER_OPEN, 0.3),
    ("crouch (Z) to pick",   CROUCH, GRIPPER_OPEN, 0.5),
    ("close gripper",        CROUCH, GRIPPER_HOLD, 0.6),
    ("lift up",              UP, GRIPPER_HOLD, 0.5),
    ("turn left 35°",        (35, 5, -10, 10, 0), GRIPPER_HOLD, 0.3),
    ("crouch (Z) to place",  (35, -20, 35, 80, 0), GRIPPER_HOLD, 0.5),
    ("open gripper",         (35, -20, 35, 80, 0), GRIPPER_OPEN, 0.6),
    ("lift up",              (35, 5, -10, 10, 0), GRIPPER_OPEN, 0.3),
    ("turn back",            UP, GRIPPER_OPEN, 0.3),
    ("wrist roll +30",       (0, 5, -10, 10, 30), GRIPPER_OPEN, 0.2),
    ("wrist roll -30",       (0, 5, -10, 10, -30), GRIPPER_OPEN, 0.2),
    ("wrist roll 0",         UP, 90, 0.3),
    ("rest",                 REST, 90, 0.5),
]
# Only the base turns; every other servo holds the rest pose. Long holds to read a multimeter.
BASE_ONLY = [
    ("rest",                 REST, 90, 0.5),
    ("base left 15°",        (15, 15, -30, 25, 0), 90, 4.0),
    ("base right 15°",       (-15, 15, -30, 25, 0), 90, 4.0),
    ("base center",          REST, 90, 1.0),
]

def _each_joint(delta=5.0, hold=2.0, only=None):
    """Every servo alone, +delta / -delta / back around REST (sim degrees), then the gripper.
    only: servo letters / names to include (A base .. E wrist_roll, F gripper)."""
    letters = dict(zip("ABCDEF", list(ARM_JOINTS) + ["gripper"]))
    keep = None if not only else {letters.get(o.upper(), o) for o in only}
    steps = [("rest", REST, 90, 0.5)]
    for i, name in enumerate(ARM_JOINTS):
        if keep is not None and name not in keep:
            continue
        for sign, label in ((1, f"+{delta:g}"), (-1, f"-{delta:g}"), (0, "back")):
            q = list(REST)
            q[i] += sign * delta
            steps.append((f"{name} {label}", tuple(q), 90, hold))
    if keep is None or "gripper" in keep:
        for g, label in ((90 + delta, f"+{delta:g} (closes)"), (90 - delta, f"-{delta:g} (opens)"), (90, "back")):
            steps.append((f"gripper {label}", REST, g, hold))
    return steps


# Only the shoulder, ±5° around rest, long holds: to check a NEW shoulder servo's direction / center.
SHOULDER_ONLY = [
    ("rest",                 REST, 90, 1.0),
    ("shoulder +5 (forward/down)", (0, 20, -30, 25, 0), 90, 4.0),
    ("shoulder -5 (back/up)",      (0, 10, -30, 25, 0), 90, 4.0),
    ("shoulder back to rest",      REST, 90, 1.0),
]
SEQUENCES = {"full": SEQUENCE, "base": BASE_ONLY, "joints": _each_joint(), "shoulder": SHOULDER_ONLY}


def pick_steps(sim, safety, cal, grasp_z=0.015, clearance=0.045, grip=110.0):
    """Pick an object from the floor and put it back, at most 2 servos moving per step.

    Grasp pose = min_torque_ik (lowest max gravity torque, tool near vertical, 10° away from
    every servo stop). Approach = the same pose with only the SHOULDER moved back until the
    tip is `clearance` above the grasp height, so going down / up moves one servo only.
    Returns (steps, info) — info has where to put the object.
    """
    from arm_ai.ik import min_torque_ik

    q_g, info = min_torque_ik(sim, safety, grasp_z, cal=cal)
    if q_g is None:
        raise RuntimeError("no safe grasp pose at that height")
    q_a = q_g.copy()
    while sim.fk(q_a)[2] < info["z"] + clearance:
        q_a[1] -= np.radians(1.0)
        if q_a[1] < sim.ctrl_low[1]:
            raise RuntimeError("cannot lift the tip with the shoulder alone")
    sh_g, sh_a = np.degrees(q_g[1]), np.degrees(q_a[1])
    el, wr = np.degrees(q_g[2]), np.degrees(q_g[3])
    r_deg = REST
    tuck = (0, sh_a, r_deg[2], r_deg[3], 0)           # rest elbow / wrist, approach shoulder
    above = (0, sh_a, el, wr, 0)
    down = (0, sh_g, el, wr, 0)
    G_OPEN, G_REST = GRIPPER_OPEN, 90
    steps = [
        ("rest",                         REST, G_REST, 0.5),
        ("open gripper",                 REST, G_OPEN, 0.3),
        ("shoulder to approach",         tuck, G_OPEN, 0.3),
        ("elbow+wrist: over the object", above, G_OPEN, 0.8),
        ("shoulder: go down",            down, G_OPEN, 0.5),
        ("close gripper",                down, grip, 0.8),
        ("shoulder: lift",               above, grip, 0.3),
        ("elbow+wrist: tuck in",         tuck, grip, 0.3),
        ("shoulder: rest, holding",      REST, grip, 2.0),
        ("shoulder to approach",         tuck, grip, 0.3),
        ("elbow+wrist: over the spot",   above, grip, 0.5),
        ("shoulder: put down",           down, grip, 0.5),
        ("open gripper",                 down, G_OPEN, 0.5),
        ("shoulder: lift",               above, G_OPEN, 0.3),
        ("elbow+wrist: tuck in",         tuck, G_OPEN, 0.3),
        ("shoulder + gripper: rest",     REST, G_REST, 0.5),
    ]
    p = sim.fk(q_g)
    info.update(xy=p[:2].copy(), approach_shoulder=sh_a)
    return steps, info


def moving_servos(a, b) -> int:
    """How many servos change between two steps (5 joints + gripper)."""
    return sum(abs(x - y) > 1e-6 for x, y in zip(list(a[1]) + [a[2]], list(b[1]) + [b[2]]))


def board_health(report: str) -> tuple[int | None, bool]:
    """(I2C error count, PCA answering) from the ESP32 '?' report. (None, True) = old sketch."""
    p = report.split()
    if "I2CERR" not in p:
        return None, True
    i = p.index("I2CERR")
    errs = int(p[i + 1])
    pca = p[i + 3:i + 9]
    return errs, "off" not in pca


def min_jerk(n: int) -> np.ndarray:
    s = np.arange(1, n + 1) / n
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def to_servo(q_rad, cal) -> np.ndarray:
    out = np.zeros(5)
    for i, (name, qi) in enumerate(zip(ARM_JOINTS, q_rad)):
        c = cal["joints"][name]
        out[i] = c["center"] + c["direction"] * np.degrees(qi)
    return out


def channels_line(q_rad, grip_deg, cal) -> list[float]:
    n_ch = 1 + max([c["channel"] for c in cal["joints"].values()] + [cal["gripper"]["channel"]])
    out = [90.0] * n_ch
    for name, d in zip(ARM_JOINTS, to_servo(play.command(q_rad), cal)):   # servo play pre-compensation
        c = cal["joints"][name]
        out[c["channel"]] = float(np.clip(d, c["min"], c["max"]))
    out[cal["gripper"]["channel"]] = float(grip_deg)
    return out


def plan(start_q, start_g, steps, max_speed, cal):
    """List of (step name, [(q_rad, grip_deg), ...]) sampled at TICK, minimum-jerk."""
    segs, q0, g0 = [], np.asarray(start_q, float), float(start_g)
    for name, q_deg, g1, pause in steps:
        q1 = np.radians(q_deg)
        # the gripper carries no arm weight: it moves at 2x the joint speed (less time loaded)
        span = max(np.degrees(np.abs(q1 - q0)).max(), abs(g1 - g0) / 2)
        dur = 1.875 * span / max_speed            # min-jerk peak speed = 1.875 * mean speed
        n = max(int(np.ceil(dur / TICK)), 1)
        s = min_jerk(n)
        pts = [(q0 + (q1 - q0) * k, g0 + (g1 - g0) * k) for k in s]
        pts += [(q1, float(g1))] * int(pause / TICK)
        segs.append((name, pts))
        q0, g0 = q1, float(g1)
    return segs


def check(segs, safety, max_torque, cal):
    worst, ok = np.zeros(5), True
    for name, pts in segs:
        seg_worst = np.zeros(5)
        for q, _ in pts:
            for name_j, d in zip(ARM_JOINTS, to_servo(q, cal)):
                c = cal["joints"][name_j]
                if not c["min"] <= d <= c["max"]:
                    print(f"  FAIL {name}: {name_j} needs {d:.1f}° (limits {c['min']}-{c['max']})")
                    return False, worst
            if not safety.is_safe(q):
                print(f"  FAIL {name}: collision / torque at q = {np.degrees(q).round(1)}")
                return False, worst
            seg_worst = np.maximum(seg_worst, np.abs(safety.last_torque) / 9.81 * 100)
        worst = np.maximum(worst, seg_worst)
        if seg_worst.max() > max_torque:
            print(f"  FAIL {name}: torque {seg_worst.max():.1f} kg·cm > {max_torque}")
            ok = False
        dur = len(pts) * TICK
        print(f"  ok  {name:22s} {dur:4.1f} s   max torque {seg_worst.max():4.1f} kg·cm")
    return ok, worst


def print_mapping(steps, cal):
    dirs = [cal["joints"][n]["direction"] for n in ARM_JOINTS]
    print(f"\n{'step':22s} " + " ".join(f"{n[:11]:>16s}" for n in ARM_JOINTS) + "  gripper")
    print(f"{'(sim° → dir → servo°)':22s} " + " ".join(f"{'dir ' + format(d, '+d'):>16s}" for d in dirs))
    for name, q_deg, g, _ in steps:
        servo = to_servo(np.radians(q_deg), cal)
        cells = " ".join(f"{q:6.0f} → {s:6.1f}" .rjust(16) for q, s in zip(q_deg, servo))
        print(f"{name:22s} {cells}  {g:5.0f}")


def run_segments(segs, robot, sim, cal, viewer=None, after_step=None, on_tick=None) -> None:
    """Stream the planned samples at 50 Hz to the real arm (if any) and the simulation.
    after_step(name, q, g): called at the end of every step (after its pause), arm still."""
    m, d = sim.model, sim.data
    t_next = time.perf_counter()
    for name, pts in segs:
        print(f"→ {name}")
        for q, g in pts:
            if robot is not None:
                robot.send_degrees(channels_line(q, g, cal))
            d.qpos[sim.arm_qadr] = q
            d.ctrl[sim.arm_act] = q
            mujoco.mj_kinematics(m, d)
            if on_tick is not None:
                on_tick(name, q, g)
            if viewer is not None:
                if not viewer.is_running():
                    raise KeyboardInterrupt
                viewer.sync()
            t_next += TICK
            wait = t_next - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            else:
                t_next = time.perf_counter()
        if after_step is not None and pts:
            after_step(name, pts[-1][0], pts[-1][1])
            t_next = time.perf_counter()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default=None, help="serial port or 'auto' (omit = dry run)")
    ap.add_argument("--max-speed", type=float, default=15.0, help="peak deg/s per joint")
    ap.add_argument("--max-torque", type=float, default=3.0, help="kg·cm per pitch servo")
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--sequence", choices=sorted(SEQUENCES) + ["pick"], default="full")
    ap.add_argument("--grasp-z", type=float, default=0.025,
                    help="pick: claw tip height (m) when closing; real arm sags, start high")
    ap.add_argument("--grip", type=float, default=110.0,
                    help="pick: gripper servo degrees when closed on the object (+ closes)")
    ap.add_argument("--max-servos", type=int, default=6, help="max servos moving in one step")
    ap.add_argument("--only", nargs="+", help="joints sequence: only these servos (letters A-F or names), e.g. D E")
    ap.add_argument("--no-viewer", action="store_true")
    args = ap.parse_args()

    cal = load_calibration()
    sim = ArmSim()
    safety = SafetyChecker(sim)

    robot, start_degs = None, None
    if args.robot:
        from arm_ai.hardware import ServoBridge

        robot = ServoBridge(args.robot)
        start_degs = robot.firmware_positions
        if not start_degs:
            robot.close()
            sys.exit("The board did not report its position: not moving (ESP32 sketch needed).")
        report = robot.command("?")
        print("board:", report)
        errs0, pca_ok = board_health(report)
        if not pca_ok:
            robot.close()
            sys.exit("The ESP32 cannot read the PCA9685 (PCA off / I2C errors): check VCC, GND, "
                     "SDA→21, SCL→22 and the common ground. Not moving.")
    if start_degs is None:
        start_degs = channels_line(np.radians(REST), 90, cal)
    q_start, _ = servo_degrees_to_sim(start_degs, cal)
    g_start = start_degs[cal["gripper"]["channel"]]

    if args.sequence == "pick":
        seq, info = pick_steps(sim, safety, cal, grasp_z=args.grasp_z, grip=args.grip)
        axis = sim.data.joint("base_yaw").xanchor[:2]
        print(f"\nPUT THE OBJECT: straight in front of the arm (base servo at 90), its centre "
              f"{info['r'] * 100:.1f} cm from the base's rotation axis (world x {info['xy'][0] * 100:.1f}, "
              f"y {info['xy'][1] * 100:.1f} cm; axis at {axis[0] * 100:.1f}, {axis[1] * 100:.1f}). "
              f"Claw tip at {info['z'] * 100:.1f} cm, tilted {info['tilt_deg']:.0f}° from vertical. "
              f"Grasp torque: " + ", ".join(f"{n} {t:.1f}" for n, t in zip(ARM_JOINTS, info["torque_kgcm"]))
              + " kg·cm")
    elif args.sequence == "joints" and args.only:
        seq = _each_joint(only=args.only)
    else:
        seq = SEQUENCES[args.sequence]
    q0_deg = tuple(np.round(np.degrees(servo_degrees_to_sim(start_degs, cal)[0]), 1))
    start_step = ("start", q0_deg, round(start_degs[cal["gripper"]["channel"]], 1), 0)
    for a, b in zip([start_step] + seq, seq):
        n = moving_servos(a, b)
        if n > args.max_servos:
            if robot:
                robot.close()
            sys.exit(f"Step '{b[0]}' moves {n} servos (> --max-servos {args.max_servos}): not moving.")
    steps = seq * args.loops
    print_mapping(seq, cal)
    print(f"\nChecking the path in MuJoCo (peak {args.max_speed}°/s, torque limit {args.max_torque} kg·cm):")
    segs = plan(q_start, g_start, steps, args.max_speed, cal)
    ok, worst = check(segs, safety, args.max_torque, cal)
    total = sum(len(p) for _, p in segs) * TICK
    print(f"worst torque per joint (kg·cm): " +
          ", ".join(f"{n} {t:.1f}" for n, t in zip(ARM_JOINTS, worst)) + f"   total {total:.0f} s")
    if not ok:
        if robot:
            robot.close()
        sys.exit("Path rejected: nothing was sent.")
    if robot is None:
        print("Dry run OK. Add --robot auto to move the real arm.")
        if args.no_viewer:
            return

    viewer = None
    if not args.no_viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 120, -20, 0.9
        viewer.cam.lookat[:] = [0.05, 0, 0.2]

    fw_speed = None
    if robot is not None:
        rep = robot.command("?")
        if " SPD " in rep:  # ESP32 ramp a bit above ours: it follows, never adds steps
            fw_speed = float(rep.split(" SPD ")[1].split()[0])
            print("board:", robot.command(f"S {min(600.0, 2 * args.max_speed):.0f}"))

    try:
        run_segments(segs, robot, sim, cal, viewer)
        print("Sequence done.")
    except KeyboardInterrupt:
        print("Stopped: the arm holds the last pose sent.")
    finally:
        if robot is not None:
            time.sleep(0.5)
            if fw_speed is not None:
                robot.command(f"S {fw_speed:.0f}")
            report = robot.command("?")
            print("board:", report)
            errs1, pca_ok = board_health(report)
            if errs1 is not None and (not pca_ok or errs1 > errs0):
                print(f"WARNING: {errs1 - errs0} I2C errors during the run"
                      f"{'' if pca_ok else ', PCA not answering'}: the real arm may NOT have "
                      "followed the simulation.")
            robot.close()
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
