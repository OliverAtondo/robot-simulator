"""Evaluate a trained policy in the viewer (and optionally on the real arm).

    python scripts/evaluate.py runs/sac_xxx/best_model.zip
    python scripts/evaluate.py runs/sac_xxx/best_model.zip --robot COM3
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stable_baselines3 import PPO, SAC  # noqa: E402

from arm_ai.envs import ReachEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", help="path to the .zip saved by train.py")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--model", default=None)
    ap.add_argument("--robot", default=None, help="serial port of the real arm, e.g. COM3")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    algo = PPO if "ppo" in Path(args.policy).parent.name.lower() else SAC
    policy = algo.load(args.policy)
    env = ReachEnv(model_path=args.model, render_mode=None if args.no_render else "human")

    robot = None
    if args.robot:
        from arm_ai.hardware import ServoBridge

        robot = ServoBridge(args.robot)

    successes, final_d = [], []
    for ep in range(args.episodes):
        obs, info = env.reset()
        done = False
        while not done:
            action, _ = policy.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            done = term or trunc
            if robot:
                robot.send(env.sim.arm_ctrl(), gripper=1.0)
            if not args.no_render:
                time.sleep(env.frame_skip * env.sim.dt)
        successes.append(info["is_success"])
        final_d.append(info["distance"])
        print(f"episode {ep:3d}: final distance {info['distance'] * 1000:6.1f} mm  "
              f"{'OK' if info['is_success'] else '--'}")
    print(f"\nSuccess: {np.mean(successes) * 100:.0f}%   mean distance: {np.mean(final_d) * 1000:.1f} mm")
    env.close()


if __name__ == "__main__":
    main()
