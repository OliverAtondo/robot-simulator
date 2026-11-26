"""Train an RL policy (Stable-Baselines3) for the reach task.

    python scripts/train.py                          # SAC, 300k steps
    python scripts/train.py --algo ppo --steps 1000000 --n-envs 8
    tensorboard --logdir runs                        # learning curves

The model is saved to runs/<algo>_<date>/final_model.zip (and the best one to best_model.zip).
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402

from arm_ai.envs import ReachEnv  # noqa: E402
from arm_ai.paths import ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["sac", "ppo"], default="sac")
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--model", default=None, help="MJCF file (default: arm_cad.xml)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run_dir = ROOT / "runs" / f"{args.algo}_{time.strftime('%Y%m%d_%H%M%S')}"
    env_kwargs = {"model_path": args.model}
    env = make_vec_env(ReachEnv, n_envs=args.n_envs, seed=args.seed, env_kwargs=env_kwargs)
    eval_env = make_vec_env(ReachEnv, n_envs=1, seed=args.seed + 1000, env_kwargs=env_kwargs)

    if args.algo == "sac":
        model = SAC("MlpPolicy", env, learning_rate=3e-4, batch_size=256, gamma=0.98,
                    policy_kwargs={"net_arch": [256, 256]}, tensorboard_log=str(run_dir), verbose=1,
                    seed=args.seed)
    else:
        model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256, gamma=0.98, ent_coef=0.0,
                    policy_kwargs={"net_arch": [256, 256]}, tensorboard_log=str(run_dir), verbose=1,
                    seed=args.seed)

    eval_cb = EvalCallback(eval_env, best_model_save_path=str(run_dir), log_path=str(run_dir),
                           eval_freq=max(10_000 // args.n_envs, 1), n_eval_episodes=20)
    model.learn(total_timesteps=args.steps, callback=eval_cb, progress_bar=True)
    model.save(run_dir / "final_model")
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
