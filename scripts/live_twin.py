"""Live digital twin: move the arm in MuJoCo and the real arm follows.

    .venv/bin/mjpython scripts/live_twin.py                # real arm (auto port)
    .venv/bin/mjpython scripts/live_twin.py --sim-only     # practice without the arm
    .venv/bin/mjpython scripts/live_twin.py --max-speed 10

How to move it (MuJoCo window):
  - Right panel → "Control": one slider per joint (angles in rad, sim convention).
  - Or double-click a link, then Ctrl + right-drag to push it with the mouse.

Terminal (type + Enter while the window is open):
  o / c          open / close the gripper (the CAD claw is rigid: only the real one moves)
  g <0..1>       gripper opening (0 = closed, 1 = open)
  rest / zero    sliders to the rest pose / arm straight up (the real arm follows, rate-limited)
  ?              per-servo mapping: sim angle → direction → servo degrees sent, + board report

What you see:
  - The solid arm is the simulation (where you WANT the arm).
  - A translucent ORANGE ghost = where the REAL arm is being commanded, shown while it lags
    behind (speed limit). It turns RED when the pose is BLOCKED by the safety check.

Safety, every tick (50 Hz):
  - The real arm follows the simulated pose with at most --max-speed deg/s per joint.
  - Servo degrees go through config/servo_calibration.yaml (centers, measured directions,
    5-175° limits), exactly like every other script.
  - A pose that hits the floor / itself or needs > 60% of a servo's torque is NOT sent: the
    real arm holds the last safe pose and the overlay says BLOCKED.
  - It starts from where the ESP32 says the servos are, so nothing jumps.
  - On close it ramps back to the rest pose (REST_DEG of the bridge sketch).

Efficiency: a J line is only sent when a servo degree changes (plus a 0.5 s keep-alive),
the safety check only runs when the commanded pose moves, and the ESP32's own ramp speed
is matched to --max-speed so the real arm moves smoothly instead of in 50 Hz steps.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai import ARM_JOINTS, ArmSim  # noqa: E402
from arm_ai.calibration import load_calibration  # noqa: E402
from arm_ai.hardware import servo_degrees_to_sim, sim_to_servo_degrees  # noqa: E402
from arm_ai.safety import SafetyChecker  # noqa: E402

REST_DEG = [90, 105, 120, 86, 90, 90]  # = REST_DEG in hardware/esp32_servo_bridge
TICK = 0.02
DEADBAND = np.radians(0.1)     # ignore physics jitter below this (servo resolution ≈ 0.44°)
GHOST_SHOW = np.radians(1.0)   # show the ghost when the real arm is this far behind
KEEPALIVE = 0.5                # s: resend the same J line at least this often
GHOST_LAG = (1.0, 0.55, 0.1, 0.35)
GHOST_BLOCKED = (1.0, 0.1, 0.1, 0.45)


def mapping_table(q, g, degs, cal) -> str:
    """Per-servo mapping: sim angle → measured direction → servo degrees sent."""
    rows = [f"{'joint':12s} {'sim q':>8s} {'dir':>4s} {'center':>6s} {'servo':>7s}"]
    for name, qi in zip(ARM_JOINTS, q):
        c = cal["joints"][name]
        rows.append(f"{name:12s} {np.degrees(qi):7.1f}° {c['direction']:+4d} {c['center']:6.0f} "
                    f"{degs[c['channel']]:6.1f}°")
    gc = cal["gripper"]
    rows.append(f"{'gripper':12s} {g:7.2f}  open {gc['open']} / closed {gc['closed']} → "
                f"{degs[gc['channel']]:6.1f}°")
    return "\n".join(rows)


def start_stdin_reader() -> queue.Queue:
    cmds: queue.Queue = queue.Queue()

    def run():
        for line in sys.stdin:
            cmds.put(line.strip())

    threading.Thread(target=run, daemon=True).start()
    return cmds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="auto", help="serial port or 'auto'")
    ap.add_argument("--sim-only", action="store_true", help="do not connect to the real arm")
    ap.add_argument("--max-speed", type=float, default=20.0, help="deg/s per joint on the real arm")
    args = ap.parse_args()

    cal = load_calibration()
    sim = ArmSim()
    m, d = sim.model, sim.data
    safety = SafetyChecker(sim)
    q_rest, g_rest = servo_degrees_to_sim(REST_DEG, cal)
    q_rest = np.clip(q_rest, sim.ctrl_low, sim.ctrl_high)

    robot = None
    fw_speed = None
    start = list(REST_DEG)
    if not args.sim_only:
        from arm_ai.hardware import ServoBridge

        robot = ServoBridge(args.robot)
        if robot.firmware_positions:
            start = robot.firmware_positions
        report = robot.command("?")
        print("board:", report)
        if " SPD " in report:  # ESP32 sketch: match its ramp to ours (smooth, never faster)
            fw_speed = float(report.split(" SPD ")[1].split()[0])
            print("board:", robot.command(f"S {min(600.0, 1.5 * args.max_speed):.0f}"))
    q_cmd, g_cmd = servo_degrees_to_sim(start, cal)
    q_cmd = np.clip(q_cmd, sim.ctrl_low, sim.ctrl_high)
    sim.reset(q_cmd)
    has_gripper = sim.gripper_act is not None   # the CAD model has no gripper actuator
    g_target = g_cmd
    if has_gripper:
        sim.set_gripper(g_cmd)
        glo, ghi = m.actuator_ctrlrange[sim.gripper_act]

    step = np.radians(args.max_speed) * TICK
    gc = cal["gripper"]
    g_step = args.max_speed * TICK / max(abs(gc["open"] - gc["closed"]), 1e-6)  # same deg/s
    n_sub = max(int(round(TICK / sim.dt)), 1)
    blocked = False
    tau = np.abs(safety.gravity_torque(q_cmd)) / 9.81 * 100  # kg·cm
    last_sent, t_sent = None, 0.0

    def send(force=False):
        nonlocal last_sent, t_sent
        degs = sim_to_servo_degrees(q_cmd, g_cmd, cal)
        key = tuple(round(x, 1) for x in degs)
        now = time.perf_counter()
        if robot is not None and (force or key != last_sent or now - t_sent > KEEPALIVE):
            robot.send_degrees(degs)
            last_sent, t_sent = key, now
        return degs

    degs = send(force=True)
    print("start pose:\n" + mapping_table(q_cmd, g_cmd, degs, cal))

    # Ghost of the commanded real pose: its own MjData, only kinematics (cheap).
    ghost = mujoco.MjData(m)
    ghost.qpos[:] = d.qpos
    moving_bodies = {m.jnt_bodyid[j] for j in sim.arm_jnt}
    ghost_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in moving_bodies}
    vopt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()

    def draw_ghost(scn, show, rgba):
        scn.ngeom = 0
        if not show:
            return
        ghost.qpos[sim.arm_qadr] = q_cmd
        mujoco.mj_kinematics(m, ghost)
        mujoco.mjv_addGeoms(m, ghost, vopt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
        for i in range(scn.ngeom):
            g = scn.geoms[i]
            ours = g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid in ghost_geoms
            g.rgba[:] = rgba if ours else (0, 0, 0, 0)

    cmds = start_stdin_reader()

    def handle(line: str):
        nonlocal g_target
        p = line.lower().split()
        if not p:
            return
        if p[0] in ("o", "c", "g"):
            g_target = {"o": 1.0, "c": 0.0}.get(p[0]) if p[0] != "g" else float(np.clip(float(p[1]), 0, 1))
            if has_gripper:
                sim.set_gripper(g_target)
            print(f"  gripper → {g_target:.2f}")
        elif p[0] in ("rest", "zero"):
            q = q_rest if p[0] == "rest" else np.clip(np.zeros(sim.n_arm), sim.ctrl_low, sim.ctrl_high)
            d.ctrl[sim.arm_act] = q
            print(f"  sliders → {p[0]}")
        elif p[0] == "?":
            print(mapping_table(q_cmd, g_cmd, sim_to_servo_degrees(q_cmd, g_cmd, cal), cal))
            if robot is not None:
                print("  board:", robot.command("?"))
        else:
            print("  commands: o | c | g <0..1> | rest | zero | ?")

    try:
        with mujoco.viewer.launch_passive(m, d) as viewer:
            viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 120, -20, 0.9
            viewer.cam.lookat[:] = [0.05, 0, 0.2]
            print("Move the Control sliders (right panel) or Ctrl+right-drag a link. "
                  "Terminal: o / c / g <0..1> / rest / zero / ?. Close the window to stop.")
            next_t = time.perf_counter()
            while viewer.is_running():
                with viewer.lock():
                    while not cmds.empty():
                        try:
                            handle(cmds.get_nowait())
                        except (ValueError, IndexError) as e:
                            print(f"  ? {e}")
                    sim.step(n_sub)                    # sim follows the sliders / the mouse
                    q_want = np.clip(sim.q(), sim.ctrl_low, sim.ctrl_high)
                    if has_gripper:
                        g_target = float((d.ctrl[sim.gripper_act] - glo) / (ghi - glo))

                # real arm: rate-limited towards the simulated pose, only through safe poses
                delta = q_want - q_cmd
                delta[np.abs(delta) < DEADBAND] = 0.0
                if delta.any():
                    q_next = q_cmd + np.clip(delta, -step, step)
                    blocked = not safety.is_safe(q_next)
                    tau = np.abs(safety.last_torque) / 9.81 * 100  # kg·cm (of the tried pose)
                    if not blocked:
                        q_cmd = q_next
                else:
                    blocked = False
                g_cmd += float(np.clip(g_target - g_cmd, -g_step, g_step))
                degs = send()

                names = "\n".join(list(ARM_JOINTS) + ["gripper", "", "max torque"])
                vals = "\n".join([f"{x:6.1f}°" for x in degs] + ["", f"{tau.max():.1f} kg·cm"])
                if blocked:
                    names, vals = "BLOCKED (floor / collision / torque)\n" + names, "\n" + vals
                if robot is None:
                    names, vals = "SIM ONLY\n" + names, "\n" + vals
                lag = np.abs(q_want - q_cmd).max()
                with viewer.lock():
                    draw_ghost(viewer.user_scn, blocked or lag > GHOST_SHOW,
                               GHOST_BLOCKED if blocked else GHOST_LAG)
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  names, vals))
                viewer.sync()

                next_t += TICK                         # fixed 50 Hz, no drift
                wait = next_t - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                else:
                    next_t = time.perf_counter()       # overran: do not try to catch up

        if robot is not None:
            print("Window closed: ramping back to rest...")
            while np.abs(q_rest - q_cmd).max() > 1e-4 or abs(g_rest - g_cmd) > 1e-3:
                q_cmd = q_cmd + np.clip(q_rest - q_cmd, -step, step)
                g_cmd += float(np.clip(g_rest - g_cmd, -g_step, g_step))
                send()
                time.sleep(TICK)
            time.sleep(0.5)
    finally:
        if robot is not None:
            if fw_speed is not None:
                robot.command(f"S {fw_speed:.0f}")
            print("board:", robot.command("?"))
            robot.close()


if __name__ == "__main__":
    main()
