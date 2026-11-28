"""Self-calibration of the reach: learns to compensate sag, backlash bias and servo errors.

With ONE ball in the pick area, the arm repeatedly picks it and puts it down on a grid of
points. The camera measures where the ball really ended up. From those pairs
(commanded, measured) it fits config/reach_correction.yaml, which sort_balls.py then uses.
It measures the whole chain (servos + kinematics + camera + gripper release), so
detector bias or a slightly wrong camera pose are absorbed too.

    python scripts/calibrate_reach.py --robot auto              # real arm (~5 min)
    python scripts/calibrate_reach.py --robot auto --validate 8 # check the result
    # simulation test with a fake miscalibration (deg per joint):
    python scripts/calibrate_reach.py --sim-bias 4 -3 3 2 0 --headless
    python scripts/calibrate_reach.py --sim-bias 4 -3 3 2 0 --headless --validate 8

Real arm: put the ball anywhere in the pick area before starting. If a grasp fails, the
script retries; if the ball rolls away, put it back in the pick area and press Enter.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.correction import ReachCorrection  # noqa: E402
from arm_ai.paths import ROOT  # noqa: E402
from arm_ai.runtime import Runtime  # noqa: E402
from arm_ai.vision import load_task_config  # noqa: E402


def grid_points(cfg, nx=4, ny=3, margin=0.015):
    a = cfg["pick_area"]
    xs = np.linspace(a["x"][0] + margin, a["x"][1] - margin, nx)
    ys = np.linspace(a["y"][0] + margin, a["y"][1] - margin, ny)
    pts = [np.array([x, y]) for i, x in enumerate(xs) for y in (ys if i % 2 == 0 else ys[::-1])]
    return pts  # serpentine: short moves between consecutive targets


def find_ball(sorter, near=None, max_dist=0.08, interactive=False):
    for _ in range(3):
        sorter.ex.go_home()
        obs = sorter.observe()
        balls = [b for b in obs.balls if not sorter.on_a_plate(b)]
        if near is not None:
            balls = [b for b in balls if np.linalg.norm(b - near) < max_dist]
        if balls:
            ref = near if near is not None else np.zeros(2)
            return min(balls, key=lambda b: np.linalg.norm(b - ref))
        if not interactive:
            return None
        input("Ball not found. Put it in the pick area and press Enter...")
    return None


def pick_with_retry(sorter, ball, interactive, tries=3):
    for _ in range(tries):
        if not sorter.pick(ball):
            return None
        sorter.ex.go_home()
        after = sorter.observe()
        if not any(np.linalg.norm(b - ball) < 0.03 for b in after.balls):
            return ball  # the ball left the table: grasped
        sorter.log("  grasp failed, retrying")
        sorter.ex.set_gripper(sorter.g_open, 0.3)
        if sorter.grasp_hook:
            sorter.grasp_hook(False)
        ball = find_ball(sorter, near=ball, interactive=interactive)
        if ball is None:
            return None
    return None


def run_trials(rt, sorter, targets, interactive):
    """Place the ball at each target; returns (commanded aims, measured positions, targets)."""
    aims, measured, used = [], [], []
    ball = find_ball(sorter, interactive=interactive)
    for i, t in enumerate(targets):
        if ball is None:
            print("Lost the ball, stopping.")
            break
        if pick_with_retry(sorter, ball, interactive) is None:
            print(f"  could not pick the ball at {np.round(ball * 100, 1)} cm")
            ball = find_ball(sorter, interactive=interactive)
            continue
        aim = sorter.corr.command_for(t)
        if not sorter.place_low(t):
            print(f"  target {np.round(t * 100, 1)} unreachable, skipped")
            sorter.ex.set_gripper(sorter.g_open, 0.3)
            if sorter.grasp_hook:
                sorter.grasp_hook(False)
            ball = find_ball(sorter, interactive=interactive)
            continue
        if rt.is_sim:
            rt.executor.wait(0.5)  # let it settle
        ball = find_ball(sorter, near=t, interactive=interactive)
        if ball is None:
            print("  ball not seen near the target (rolled away?)")
            ball = find_ball(sorter, interactive=interactive)
            continue
        err = (ball - t) * 1000
        print(f"[{i + 1:2d}/{len(targets)}] target {t[0] * 100:5.1f},{t[1] * 100:5.1f} cm  "
              f"error {err[0]:+5.1f},{err[1]:+5.1f} mm  |{np.linalg.norm(err):4.1f}| mm")
        aims.append(aim)
        measured.append(ball.copy())
        used.append(t)
    return np.array(aims), np.array(measured), np.array(used)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--robot", default=None, help="serial port of the real arm, or 'auto'")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--grid", type=int, nargs=2, default=[4, 3], help="points along x and y")
    ap.add_argument("--repeat", type=int, default=1, help="visit the grid N times (averages backlash noise)")
    ap.add_argument("--validate", type=int, default=0,
                    help="do not fit: place at N random points WITH the current correction and report")
    ap.add_argument("--sim-bias", type=float, nargs=5, default=None,
                    help="simulation only: fake servo offsets (deg) to test the correction")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_task_config(args.config)
    show = args.robot is None and not args.headless
    rt = Runtime.create(cfg, robot_port=args.robot, speed=args.speed, headless=not show, seed=args.seed,
                        ctrl_bias_deg=args.sim_bias)
    viewer = None
    if show:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(rt.sim.model, rt.sim.data)
        rt.executor.viewer, rt.executor.realtime = viewer, True
    interactive = not rt.is_sim
    corr_path = ROOT / cfg["correction"]
    try:
        sorter = rt.sorter(use_correction=bool(args.validate))
        if rt.is_sim:
            rt.scatter_balls(n=1)
        if args.validate:
            a = cfg["pick_area"]
            rng = np.random.default_rng(args.seed + 1)
            targets = [np.array([rng.uniform(a["x"][0] + 0.015, a["x"][1] - 0.015),
                                 rng.uniform(a["y"][0] + 0.015, a["y"][1] - 0.015)])
                       for _ in range(args.validate)]
            print(f"Validating {'WITH' if corr_path.exists() else 'WITHOUT (no file)'} correction")
            _, measured, used = run_trials(rt, sorter, targets, interactive)
            e = np.linalg.norm(measured - used, axis=1) * 1000
            print(f"\nError: mean {e.mean():.1f} mm, max {e.max():.1f} mm  ({len(e)} placements)")
            return

        targets = grid_points(cfg, *args.grid) * args.repeat
        print(f"Calibrating with {len(targets)} placements (no correction applied)")
        aims, measured, used = run_trials(rt, sorter, targets, interactive)
        if len(aims) < 4:
            sys.exit("Too few successful placements to fit a correction.")
        e_before = np.linalg.norm(measured - used, axis=1) * 1000
        corr = ReachCorrection.fit(aims, measured)
        # leave-one-out estimate of the error after correction
        loo = []
        for k in range(len(aims)):
            keep = np.arange(len(aims)) != k
            c = ReachCorrection.fit(aims[keep], measured[keep])
            loo.append(np.linalg.norm(c.command_for(measured[k]) - aims[k]) * 1000)
        print(f"\nWithout correction: mean {e_before.mean():.1f} mm, max {e_before.max():.1f} mm")
        print(f"Expected with correction (leave-one-out): mean {np.mean(loo):.1f} mm, max {np.max(loo):.1f} mm")
        corr.save(corr_path, {"samples": len(aims), "error_before_mm": float(e_before.mean()),
                              "expected_error_mm": float(np.mean(loo)),
                              "data": {"commanded": aims.round(4).tolist(), "measured": measured.round(4).tolist()}})
        print(f"Saved {corr_path.relative_to(ROOT)}. Check it with --validate 8")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if viewer is not None:
            viewer.close()
        rt.close()


if __name__ == "__main__":
    main()
