"""Servo calibration assistant: jog each servo, compare the real arm with the simulation,
and measure backlash and sag. It NEVER modifies config/servo_calibration.yaml: what you
measure is written to config/servo_calibration.measured.yaml for you to compare.

    python scripts/servo_jog.py --robot auto        # real arm + simulated mirror
    python scripts/servo_jog.py                     # simulation only (to practice)

On connect it starts from where the board says the servos are (ESP32 sketch) or from
the pose the Uno sketch boots into, so nothing jumps.
All moves are ramped at --max-speed deg/s (default 40).

Commands (type and press Enter):
  j <joint>        select: 0-4 or base_yaw/shoulder/elbow/wrist_pitch/wrist_roll, 5 or g = gripper
  + [n] / - [n]    move the selected servo n degrees (default 1)
  = <deg>          servo to <deg> (servo degrees, 0-180)
  q <deg>          selected joint to <deg> in SIMULATION angle (uses the calibration)
  zero             every joint to q = 0 (arm straight up)
  pose a b c d e   joints to q (deg, simulation angles)
  g <0..1>         gripper opening (0 closed, 1 open)
  mark <what>      store the current servo degrees as center|min|max (joint) or open|closed (gripper)
  level <deg>      sag check: put the iPhone (Measure app → Level) on the link driven by the
                   selected pitch joint and type the angle it reads; compares with the model
  backlash         measures the selected joint's dead zone (follow the prompts)
  show             config vs measured values
  save             write config/servo_calibration.measured.yaml
  quit
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import yaml  # noqa: E402

from arm_ai import ARM_JOINTS, ArmSim  # noqa: E402
from arm_ai.calibration import CALIBRATION_FILE, load_calibration  # noqa: E402

MEASURED_FILE = CALIBRATION_FILE.with_name("servo_calibration.measured.yaml")
BOOT_DEGREES = [90, 90, 90, 90, 90, 70]   # target[] at boot in arduino_servo_bridge.ino (Uno + PCA9685)
PITCH_LINK_END = {"shoulder": "elbow", "elbow": "wrist_pitch", "wrist_pitch": None}  # None = tcp


class Jogger:
    def __init__(self, sim: ArmSim, cal: dict, robot=None, viewer=None, max_speed=40.0):
        self.sim, self.cal, self.robot, self.viewer = sim, cal, robot, viewer
        self.max_speed = max_speed
        self.names = list(ARM_JOINTS) + ["gripper"]
        self.chan = [cal["joints"][n]["channel"] for n in ARM_JOINTS] + [cal["gripper"]["channel"]]
        n_ch = max(self.chan) + 1
        self.deg = [float(BOOT_DEGREES[c]) if c < len(BOOT_DEGREES) else 90.0 for c in range(n_ch)]
        fw = getattr(robot, "firmware_positions", None)  # ESP32 sketch reports where it is
        if fw and len(fw) >= n_ch:
            self.deg = [float(x) for x in fw[:n_ch]]
        self.sel = 0
        self.measured = {"joints": {}, "gripper": {}, "level_checks": [], "backlash_deg": {}}
        if MEASURED_FILE.exists():
            self.measured.update(yaml.safe_load(MEASURED_FILE.read_text()) or {})
        self._send()

    # ------------------------------------------------------------------ conversions
    def q_of(self, i) -> float:
        c = self.cal["joints"][ARM_JOINTS[i]]
        return np.radians((self.deg[self.chan[i]] - c["center"]) / c["direction"])

    def deg_of_q(self, i, q_rad) -> float:
        c = self.cal["joints"][ARM_JOINTS[i]]
        return c["center"] + c["direction"] * np.degrees(q_rad)

    def _send(self):
        if self.robot is not None:
            self.robot.send_degrees(self.deg)
        q = np.array([self.q_of(i) for i in range(len(ARM_JOINTS))])
        d = self.sim.data
        d.qpos[self.sim.arm_qadr] = q
        d.ctrl[self.sim.arm_act] = q
        import mujoco

        mujoco.mj_forward(self.sim.model, d)
        if self.viewer is not None:
            self.viewer.sync()

    # ------------------------------------------------------------------ motion
    def ramp(self, targets: dict[int, float]):
        """targets: {channel: servo degrees}. Smooth, speed-limited."""
        targets = {c: float(np.clip(v, 0, 180)) for c, v in targets.items()}
        span = max(abs(v - self.deg[c]) for c, v in targets.items()) if targets else 0
        n = max(int(span / self.max_speed / 0.02), 1)
        start = {c: self.deg[c] for c in targets}
        for k in range(1, n + 1):
            for c, v in targets.items():
                self.deg[c] = start[c] + (v - start[c]) * k / n
            self._send()
            time.sleep(0.02)

    def set_servo(self, i, deg):
        name = self.names[i]
        if name != "gripper":
            c = self.cal["joints"][name]
            if not c["min"] <= deg <= c["max"]:
                print(f"  note: {deg:.1f} is outside the configured range [{c['min']}, {c['max']}]")
        self.ramp({self.chan[i]: deg})

    # ------------------------------------------------------------------ measurements
    def link_inclination(self, i) -> float:
        """Model inclination (deg above horizontal) of the link driven by pitch joint i."""
        d = self.sim.data
        name = ARM_JOINTS[i]
        a = d.joint(name).xanchor
        end = PITCH_LINK_END[name]
        b = self.sim.tcp_pos() if end is None else d.joint(end).xanchor
        v = b - a
        return float(np.degrees(np.arctan2(v[2], np.linalg.norm(v[:2]))))

    def backlash(self):
        i = self.sel
        if self.names[i] == "gripper":
            print("  not for the gripper")
            return
        c = self.chan[i]
        x = self.deg[c]
        print("  Put the iPhone (Measure → Level) or a protractor on the link. Values in degrees.")
        self.ramp({c: x - 8})
        self.ramp({c: x})
        time.sleep(0.8)
        a = float(input(f"  arrived at {x:.1f} from BELOW. Reading: "))
        self.ramp({c: x + 8})
        self.ramp({c: x})
        time.sleep(0.8)
        b = float(input(f"  arrived at {x:.1f} from ABOVE. Reading: "))
        bl = abs(a - b)
        self.measured["backlash_deg"][self.names[i]] = round(bl, 2)
        print(f"  backlash ≈ {bl:.1f} deg  (put it in config/pick_place.yaml motion.preload_deg if > 1)")

    def show(self):
        print(f"{'joint':12s} {'ch':>3s} {'now':>6s} {'q(deg)':>7s} | config c/dir/min/max | measured")
        for i, n in enumerate(self.names):
            mark = ">" if i == self.sel else " "
            if n == "gripper":
                g = self.cal["gripper"]
                print(f"{mark}{n:11s} {self.chan[i]:3d} {self.deg[self.chan[i]]:6.1f} {'':7s} | "
                      f"closed {g['closed']} open {g['open']}        | {self.measured['gripper']}")
            else:
                c = self.cal["joints"][n]
                print(f"{mark}{n:11s} {self.chan[i]:3d} {self.deg[self.chan[i]]:6.1f} "
                      f"{np.degrees(self.q_of(i)):7.1f} | {c['center']:3}/{c['direction']:+d}/{c['min']:3}/{c['max']:3}"
                      f"      | {self.measured['joints'].get(n, {})}")
        if self.measured["backlash_deg"]:
            print("backlash (deg):", self.measured["backlash_deg"])

    def save(self):
        MEASURED_FILE.write_text(
            "# Written by scripts/servo_jog.py. NOT used by the code: compare it with\n"
            "# servo_calibration.yaml and copy by hand whatever you decide to change.\n"
            + yaml.safe_dump(self.measured, sort_keys=False))
        print(f"  saved {MEASURED_FILE.name}")

    # ------------------------------------------------------------------ REPL
    def handle(self, line: str) -> bool:
        p = line.split()
        if not p:
            return True
        cmd, args = p[0].lower(), p[1:]
        i = self.sel
        c = self.chan[i]
        if cmd in ("quit", "exit"):
            return False
        if cmd == "j":
            a = args[0]
            self.sel = 5 if a in ("g", "gripper") else (int(a) if a.isdigit() else ARM_JOINTS.index(a))
            print(f"  selected {self.names[self.sel]}")
        elif cmd in ("+", "-"):
            step = float(args[0]) if args else 1.0
            self.set_servo(i, self.deg[c] + (step if cmd == "+" else -step))
        elif cmd == "=":
            self.set_servo(i, float(args[0]))
        elif cmd == "q" and i < 5:
            self.set_servo(i, self.deg_of_q(i, np.radians(float(args[0]))))
        elif cmd == "zero":
            self.ramp({self.chan[k]: self.deg_of_q(k, 0.0) for k in range(5)})
        elif cmd == "pose":
            self.ramp({self.chan[k]: self.deg_of_q(k, np.radians(float(v))) for k, v in enumerate(args[:5])})
        elif cmd == "g":
            g = self.cal["gripper"]
            self.ramp({self.chan[5]: g["closed"] + float(args[0]) * (g["open"] - g["closed"])})
        elif cmd == "mark":
            what = args[0]
            if self.names[i] == "gripper":
                self.measured["gripper"][what] = round(self.deg[c], 1)
            else:
                self.measured["joints"].setdefault(self.names[i], {})[what] = round(self.deg[c], 1)
            print(f"  {self.names[i]}.{what} = {self.deg[c]:.1f}")
        elif cmd == "level":
            n = self.names[i]
            if n not in PITCH_LINK_END:
                print("  select shoulder, elbow or wrist_pitch")
            else:
                model = self.link_inclination(i)
                real = float(args[0])
                print(f"  model {model:.1f} deg, real {real:.1f} deg → error {real - model:+.1f} deg "
                      f"(negative = sags below the model)")
                self.measured["level_checks"].append(
                    {"joint": n, "servo_deg": [round(x, 1) for x in self.deg],
                     "model_deg": round(model, 2), "real_deg": real})
        elif cmd == "backlash":
            self.backlash()
        elif cmd == "show":
            self.show()
        elif cmd == "save":
            self.save()
        else:
            print(__doc__.split("Commands")[1])
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=None, help="serial port, or 'auto'")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--max-speed", type=float, default=40.0, help="deg/s")
    args = ap.parse_args()

    cal = load_calibration()
    sim = ArmSim()
    robot = None
    if args.robot:
        from arm_ai.hardware import ServoBridge

        robot = ServoBridge(args.robot)
        print(f"Connected to {robot.port}. Hand on the power switch.")
    viewer = None
    if not args.no_viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
    jog = Jogger(sim, cal, robot, viewer, args.max_speed)
    jog.show()
    try:
        while True:
            try:
                line = input(f"[{jog.names[jog.sel]}]> ")
            except EOFError:
                break
            try:
                if not jog.handle(line):
                    break
            except (ValueError, IndexError) as e:
                print(f"  ? {e}")
    except KeyboardInterrupt:
        pass
    finally:
        if robot is not None:
            robot.close()
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
