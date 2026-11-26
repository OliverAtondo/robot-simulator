"""Open the model in the MuJoCo viewer.

    python scripts/view_model.py                  # interactive viewer (Control tab = sliders)
    python scripts/view_model.py --sweep          # moves each joint to verify its axis
    python scripts/view_model.py --model models/pick_place.xml
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402

from arm_ai import ARM_JOINTS, ArmSim  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--sweep", action="store_true", help="sweep the joints one at a time")
    args = ap.parse_args()

    sim = ArmSim(args.model)
    print(f"Model: {sim.model_path}")
    if not args.sweep:
        mujoco.viewer.launch(sim.model, sim.data)
        return

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        t0, period = time.time(), 3.0
        while viewer.is_running():
            t = time.time() - t0
            i = int(t // period) % (sim.n_arm + 1)
            phase = np.sin(2 * np.pi * (t % period) / period)
            q = np.zeros(sim.n_arm)
            if i < sim.n_arm:
                q[i] = phase * 0.8 * sim.ctrl_high[i]
                sim.set_gripper(0.5)
            else:
                sim.set_gripper(0.5 + 0.5 * phase)  # last segment: gripper
            sim.set_arm_targets(q)
            name = ARM_JOINTS[i] if i < sim.n_arm else "gripper"
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              "moving:", name))
            sim.step(int(0.02 / sim.dt))
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
