"""Classic control demo: IK moves the TCP to random points (no AI).

    python scripts/ik_demo.py
    python scripts/ik_demo.py --robot COM3     # mirror the motion on the real arm
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mujoco.viewer  # noqa: E402

from arm_ai import ArmSim  # noqa: E402
from arm_ai.ik import solve_ik  # noqa: E402


def random_reachable_target(sim: ArmSim, rng) -> np.ndarray:
    while True:
        p = sim.fk(rng.uniform(sim.ctrl_low * 0.8, sim.ctrl_high * 0.8))
        if p[2] > 0.04 and np.linalg.norm(p[:2]) > 0.08:
            return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--robot", default=None, help="serial port of the real arm, e.g. COM3")
    args = ap.parse_args()

    sim = ArmSim(args.model)
    robot = None
    if args.robot:
        from arm_ai.hardware import ServoBridge

        robot = ServoBridge(args.robot)

    rng = np.random.default_rng(0)
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        while viewer.is_running():
            target = random_reachable_target(sim, rng)
            sim.set_target_marker(target)
            q_goal, err, ok = solve_ik(sim, target)
            print(f"target {np.round(target, 3)}  IK error {err * 1000:.1f} mm  {'OK' if ok else 'did not converge'}")
            q_start = sim.arm_ctrl()
            for s in np.linspace(0, 1, 60):  # smooth interpolation, ~1.2 s
                q = q_start + s * (q_goal - q_start)
                sim.set_arm_targets(q)
                if robot:
                    robot.send(q, gripper=1.0)
                sim.step(int(0.02 / sim.dt))
                viewer.sync()
                time.sleep(0.02)
            time.sleep(0.5)


if __name__ == "__main__":
    main()
