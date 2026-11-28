"""Live digital twin: move the arm in MuJoCo and the real arm follows.

    .venv/bin/mjpython scripts/live_twin.py                # real arm (auto port)
    .venv/bin/mjpython scripts/live_twin.py --sim-only     # practice without the arm
    .venv/bin/mjpython scripts/live_twin.py --max-speed 10

How to move it (MuJoCo window):
  - Right panel → "Control": one slider per joint (angles in rad, sim convention). The CAD
    model has no gripper actuator: the real gripper stays where it is.
  - Or double-click a link, then Ctrl + right-drag to push it with the mouse.

Safety, every tick (50 Hz):
  - The real arm follows the simulated pose with at most --max-speed deg/s per joint.
  - Servo degrees go through config/servo_calibration.yaml (centers, measured directions,
    5-175° limits), exactly like every other script.
  - A pose that hits the floor / itself or needs > 60% of a servo's torque is NOT sent: the
    real arm holds the last safe pose and the overlay says BLOCKED.
  - It starts from where the ESP32 says the servos are, so nothing jumps.
  - On close it ramps back to the rest pose (REST_DEG of the bridge sketch).
"""

from __future__ import annotations

import argparse
import sys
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

REST_DEG = [90, 75, 120, 95, 90, 90]  # = REST_DEG in hardware/esp32_servo_bridge
TICK = 0.02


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

    robot = None
    start = list(REST_DEG)
    if not args.sim_only:
        from arm_ai.hardware import ServoBridge

        robot = ServoBridge(args.robot)
        if robot.firmware_positions:
            start = robot.firmware_positions
        print("board:", robot.command("?"))
    q_cmd, g_cmd = servo_degrees_to_sim(start, cal)
    q_cmd = np.clip(q_cmd, sim.ctrl_low, sim.ctrl_high)
    sim.reset(q_cmd)
    has_gripper = sim.gripper_act is not None   # the CAD model has no gripper actuator
    if has_gripper:
        sim.set_gripper(g_cmd)
        glo, ghi = m.actuator_ctrlrange[sim.gripper_act]

    step = np.radians(args.max_speed) * TICK
    blocked = False

    def send():
        degs = sim_to_servo_degrees(q_cmd, g_cmd, cal)
        if robot is not None:
            robot.send_degrees(degs)
        return degs

    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 120, -20, 0.9
        viewer.cam.lookat[:] = [0.05, 0, 0.2]
        print("Move the Control sliders (right panel) or Ctrl+right-drag a link. Close the window to stop.")
        while viewer.is_running():
            t0 = time.time()
            with viewer.lock():
                sim.step(int(TICK / sim.dt))           # sim follows the sliders / the mouse
                q_want = np.clip(sim.q(), sim.ctrl_low, sim.ctrl_high)
                g_want = float((d.ctrl[sim.gripper_act] - glo) / (ghi - glo)) if has_gripper else g_cmd
            # real arm: rate-limited towards the simulated pose, only through safe poses
            q_next = q_cmd + np.clip(q_want - q_cmd, -step, step)
            blocked = not safety.is_safe(q_next)
            if not blocked:
                q_cmd = q_next
            g_cmd += float(np.clip(g_want - g_cmd, -0.02, 0.02))
            degs = send()
            tau = np.abs(safety.gravity_torque(q_cmd)) / 9.81 * 100  # kg·cm
            names = "\n".join(list(ARM_JOINTS) + ["gripper", "", "max torque"])
            vals = "\n".join([f"{x:6.1f}°" for x in degs] + ["", f"{tau.max():.1f} kg·cm"])
            if blocked:
                names, vals = "BLOCKED (floor / collision / torque)\n" + names, "\n" + vals
            if robot is None:
                names, vals = "SIM ONLY\n" + names, "\n" + vals
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              names, vals))
            viewer.sync()
            time.sleep(max(0.0, TICK - (time.time() - t0)))

    if robot is not None:
        print("Window closed: ramping back to rest...")
        while np.abs(q_rest - q_cmd).max() > 1e-4 or abs(g_rest - g_cmd) > 1e-3:
            q_cmd = q_cmd + np.clip(q_rest - q_cmd, -step, step)
            g_cmd += float(np.clip(g_rest - g_cmd, -0.02, 0.02))
            send()
            time.sleep(TICK)
        time.sleep(0.5)
        print("board:", robot.command("?"))
        robot.close()


if __name__ == "__main__":
    main()
