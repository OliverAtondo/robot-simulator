"""Pick the white balls the camera sees and drop them into the plates.

    python scripts/sort_balls.py                       # simulation (viewer)
    python scripts/sort_balls.py --headless --rounds 3 # simulation, statistics only
    python scripts/sort_balls.py --robot auto          # REAL arm + iPhone camera
    python scripts/sort_balls.py --robot auto --speed 0.5 --viewer
    python scripts/sort_balls.py --reach-map           # where the arm can pick / drop

Settings: config/pick_place.yaml. Reach correction (after calibrate_reach.py):
config/reach_correction.yaml (--no-correction to ignore it).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.runtime import Runtime  # noqa: E402
from arm_ai.vision import load_task_config  # noqa: E402


def reach_map(rt: Runtime):
    cfg, pl = rt.cfg, rt.planner
    g = cfg["grasp"]
    yaws = range(-90, 91, 15)
    print("Tool-down reach. Number = tool tilt (deg), '.' = unreachable.  Table frame, yaw 0 = +X")
    print("yaw (deg)       " + "".join(f"{a:5d}" for a in yaws))
    for label, z in (("pick", g["tcp_z"]), ("drop", g["drop_z"])):
        for r in (0.06, 0.10, 0.14, 0.18, 0.22, 0.26):
            row = ""
            for a in yaws:
                q = pl.solve(r * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]), z)
                row += "    ." if q is None else f"{pl.tilt_deg(q):5.0f}"
            print(f"{label} r={r * 100:4.0f} cm   {row}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--robot", default=None, help="serial port of the real arm, or 'auto'")
    ap.add_argument("--viewer", action="store_true", help="with --robot: also show the simulated mirror")
    ap.add_argument("--headless", action="store_true", help="simulation without a window")
    ap.add_argument("--rounds", type=int, default=1, help="simulation: rounds of scattered balls")
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--no-correction", action="store_true")
    ap.add_argument("--reach-map", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_task_config(args.config)
    show = (args.robot is None and not args.headless) or args.viewer
    viewer = None
    if show:
        import mujoco.viewer
    rt = Runtime.create(cfg, robot_port=args.robot, speed=args.speed, headless=args.headless, seed=args.seed)
    if args.reach_map:
        reach_map(rt)
        return
    try:
        if show:
            viewer = mujoco.viewer.launch_passive(rt.sim.model, rt.sim.data)
            rt.executor.viewer = viewer
            rt.executor.realtime = True
        sorter = rt.sorter(use_correction=not args.no_correction)
        if rt.is_sim:
            totals = []
            for k in range(args.rounds):
                rt.scatter_balls()
                sorter.plate_count = {p: 0 for p in sorter.plate_count}
                sorter.run()
                in_plates = sum(sorter.on_a_plate(rt.ball_table_xy(b)) and rt.sim.data.body(b).xpos[2] < 0.06
                                for b in rt.balls())
                totals.append(in_plates)
                print(f"Round {k + 1}: {in_plates}/{len(rt.balls())} balls in a plate")
            print(f"\nAverage: {np.mean(totals):.2f}/{len(rt.balls())}")
        else:
            print("REAL ARM. Keep a hand on the servo power switch. Ctrl+C stops.")
            n = sorter.run()
            print(f"Done: {n} balls placed")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if viewer is not None:
            viewer.close()
        rt.close()


if __name__ == "__main__":
    main()
