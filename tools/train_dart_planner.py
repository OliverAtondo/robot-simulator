"""Train / evaluate the DART grasp planner in MuJoCo (laptop): random scenes, real collision checks.

    .venv/bin/python tools/train_dart_planner.py --trials 60
    .venv/bin/python tools/train_dart_planner.py --trials 60 --view     # watch a few in the viewer

Each trial: the basket (walls, corner posts, floor: config/objects.yaml) at a random reachable spot
and angle, the 4 objects at random poses (each resting one of its ways, random rotation, not
overlapping). The DART planner (no MuJoCo inside) is asked to put one object in the basket, exactly
as with a camera detection. The planned trajectory is then replayed in MuJoCo and checked for
contacts: arm vs basket, arm vs table, arm vs the OTHER objects (the target sits between the
fingers, so the claw's convex hull touching it is expected). Report: success rate, failure
reasons, planning time. Use it after any change to the planner / calibration (and to compare
settings): `--z-frac 0.35 0.45 0.55` evaluates several grasp heights (fraction of the object height).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "DART"))
from arm_ai import ArmSim  # noqa: E402
from arm_ai.sim import robot_to_sim, SimToRobot  # noqa: E402
from dart.detector import load_objects  # noqa: E402
from dart.grasp import Basket, GraspError, GraspPlanner, plan_release_in_basket, rect_poly  # noqa: E402
from dart.ik import IK, IKError  # noqa: E402
from dart.kinematics import Arm  # noqa: E402
from dart.motion import Motion  # noqa: E402

REST_Q = np.radians([0, 15, -30, 25, 0])


def random_scene(rng, cfg):
    """Basket + 4 objects, robot frame (mm). Returns (basket dict, [objects])."""
    for _ in range(200):
        R, th = rng.uniform(190, 250), np.radians(rng.uniform(-60, 60))
        bc = np.array([R * np.cos(th), R * np.sin(th)])
        ba = rng.uniform(0, np.pi)
        objs = []
        for name, spec in cfg["objects"].items():
            ok = False
            for _ in range(100):
                pose_name = rng.choice(list(spec["poses"]))
                p = spec["poses"][pose_name]
                if p["grasp"] == "none":
                    continue
                R2, th2 = rng.uniform(175, 265), np.radians(rng.uniform(-65, 65))
                c = np.array([R2 * np.cos(th2), R2 * np.sin(th2)])
                a = rng.uniform(0, np.pi)
                if np.linalg.norm(c - bc) < 110 + p["long"] / 2:
                    continue
                if any(np.linalg.norm(c - o["centre"]) < (p["long"] + o["long"]) / 2 + 25 for o in objs):
                    continue
                long_dir = np.array([np.cos(a), np.sin(a)])
                objs.append({"cls": name, "pose": pose_name, "centre": c, "long": float(p["long"]), "short": float(p["short"]),
                             "height": float(p["height"]), "close_dir": np.array([-long_dir[1], long_dir[0]]), "conf": 1.0,
                             "angle": a})
                ok = True
                break
            if not ok:
                break
        if len(objs) == len(cfg["objects"]):
            return {"centre": bc, "angle": ba}, objs
    raise RuntimeError("could not place the scene")


def scene_edit(conv, cfg, basket, objs):
    import mujoco

    b = cfg["basket"]

    def edit(spec):
        u = np.array([np.cos(basket["angle"]), np.sin(basket["angle"])])
        bk = Basket(b, basket["centre"], u)
        body = spec.worldbody.add_body(name="basket")
        for i, ((u0, u1), (v0, v1), (z0, z1)) in enumerate(bk.boxes):
            cu, cv, cz = (u0 + u1) / 2, (v0 + v1) / 2, (z0 + z1) / 2
            p = bk.c + cu * bk.u + cv * bk.v
            g = body.add_geom(name=f"basket_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                              size=[(u1 - u0) / 2000, (v1 - v0) / 2000, (z1 - z0) / 2000],
                              pos=robot_to_sim(conv, [p[0], p[1], cz]).tolist(), rgba=[0.85, 0.7, 0.45, 1])
            g.contype, g.conaffinity = 1, 1
            ang = basket["angle"] + np.arctan2(conv.X[1], conv.X[0])
            g.quat = [np.cos(ang / 2), 0, 0, np.sin(ang / 2)]
        for k, o in enumerate(objs):
            ob = spec.worldbody.add_body(name=f"obj_{o['cls']}")
            ang = o["angle"] + np.arctan2(conv.X[1], conv.X[0])
            c = robot_to_sim(conv, [o["centre"][0], o["centre"][1], o["height"] / 2])
            g = ob.add_geom(name=f"obj_{o['cls']}", type=mujoco.mjtGeom.mjGEOM_BOX,
                            size=[o["long"] / 2000, o["short"] / 2000, o["height"] / 2000], pos=c.tolist(),
                            rgba=[0.15, 0.15, 0.15, 1] if o["cls"] != "encendedor" else [0.8, 0.1, 0.1, 1])
            g.quat = [np.cos(ang / 2), 0, 0, np.sin(ang / 2)]
            g.contype, g.conaffinity = 1, 1
    return edit


def contacts(sim, q, target):
    import mujoco

    m, d = sim.model, sim.data
    d.qpos[sim.arm_qadr] = q
    mujoco.mj_forward(m, d)
    hits = []
    arm_bodies = {m.body(n).id for n in ("link1", "link2", "link3", "link4", "claw")}
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if not ({b1, b2} & arm_bodies):
            continue
        other = m.geom(c.geom2 if b1 in arm_bodies else c.geom1).name
        if other.startswith("obj_") and other == f"obj_{target}":
            continue
        if c.dist < -0.002:
            hits.append(other or "table")
    return hits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()
    cfg = load_objects()
    rng = np.random.default_rng(args.seed)
    arm = Arm()
    ik = IK(arm)
    planner = GraspPlanner(ik, cfg)
    motion = Motion(ik, None, 8.0)
    base_sim = ArmSim()
    conv = SimToRobot(base_sim)
    stats, reasons, times, per_obj = Counter(), Counter(), [], Counter()
    for t in range(args.trials):
        basket, objs = random_scene(rng, cfg)
        target = objs[t % len(objs)]
        bk = Basket(cfg["basket"], basket["centre"], (np.cos(basket["angle"]), np.sin(basket["angle"])))
        neigh = [(rect_poly(o["centre"], (-o["close_dir"][1], o["close_dir"][0]), o["long"], o["short"]), o["height"])
                 for o in objs if o is not target]
        t0 = time.time()
        try:
            gr = planner.plan(target["cls"], target, neigh, bk)
            rel = plan_release_in_basket(planner, gr, bk, target["long"])
        except (GraspError, IKError) as e:
            times.append(time.time() - t0)
            stats["no plan"] += 1
            reasons[str(e).split("(")[-1].rstrip(")")[:60]] += 1
            per_obj[(target["cls"], "no plan")] += 1
            continue
        times.append(time.time() - t0)
        o_ = cfg["gripper"]["servo_open"]
        steps = [("open + over", gr["q_up"], o_, 0.2, 5), ("down", gr["q"], o_, 0.2, 2), ("close", gr["q"], gr["grip"], 0.2, 2),
                 ("lift", gr["q_up"], gr["grip"], 0.2, 5), ("over basket", rel["q_over"], gr["grip"], 0.2, 5),
                 ("into basket", rel["q_drop"], gr["grip"], 0.2, 2), ("release", rel["q_drop"], o_, 0.2, 2),
                 ("out", rel["q_over"], o_, 0.2, 2), ("rest", REST_Q, 90.0, 0.2, 5)]
        segs = motion.plan(REST_Q, 90.0, steps)
        sim = ArmSim(spec_edit=scene_edit(conv, cfg, basket, objs))
        hit = None
        for name, pts, _ in segs:
            for q, _ in pts[::3]:
                h = contacts(sim, q, target["cls"])
                if h:
                    hit = f"{name}: {h[0]}"
                    break
            if hit:
                break
        if hit:
            stats["collision in MuJoCo"] += 1
            reasons["MuJoCo " + hit.split(":")[0] + " vs " + hit.split(": ")[1].split("_")[0]] += 1
            per_obj[(target["cls"], "collision")] += 1
        else:
            stats["success"] += 1
            per_obj[(target["cls"], "ok")] += 1
        if args.view and t < 3:
            import mujoco.viewer

            with mujoco.viewer.launch_passive(sim.model, sim.data) as v:
                for name, pts, _ in segs:
                    for q, _ in pts[::2]:
                        sim.data.qpos[sim.arm_qadr] = q
                        mujoco.mj_forward(sim.model, sim.data)
                        v.sync()
                        time.sleep(0.01)
    n = args.trials
    print(f"\n{n} random scenes (put one object in the basket):")
    for k, v in stats.most_common():
        print(f"  {k:22s} {v:3d}  ({100 * v / n:.0f} %)")
    print("by object:")
    for cls in cfg["objects"]:
        ok, col, np_ = (per_obj[(cls, "ok")], per_obj[(cls, "collision")], per_obj[(cls, "no plan")])
        print(f"  {cls:15s} ok {ok:2d}  collision {col:2d}  no plan {np_:2d}")
    if reasons:
        print("why not:")
        for k, v in reasons.most_common(8):
            print(f"  {v:3d} × {k}")
    print(f"planning time: median {np.median(times):.1f} s, max {np.max(times):.1f} s (laptop)")


if __name__ == "__main__":
    main()
