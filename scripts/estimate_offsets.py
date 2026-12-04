"""Estimate each joint's zero offset from a record_motion.py dataset.

    .venv/bin/python scripts/estimate_offsets.py datasets/motion_20261203_182141
    .venv/bin/python scripts/estimate_offsets.py datasets/a datasets/b --joints shoulder elbow wrist_pitch
    .venv/bin/python scripts/estimate_offsets.py datasets/a --apply      # write the new centers

Why: every servo's "center" in config/servo_calibration.yaml was set by eye. A few degrees off
at the shoulder move the claw a centimeter at the tip. The camera saw where the claw really
was for each commanded pose; this finds the joint offsets δ (degrees, simulation convention)
such that the model with angles q + δ puts the claw on the ray the camera saw.

Residual per pose: distance (mm) from the model's claw tip to the camera ray through the
fingertips' midpoint (the camera gives a ray, not a depth, so heights are compared along it).
What the offsets absorb: center errors, but also the average gravity sag and backlash in those
poses (the MG996R play is 1-2°). They are reported with their uncertainty; joints the poses do
not constrain well are flagged. Apply: new center = old center − direction · δ.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai import ARM_JOINTS, ArmSim  # noqa: E402
from arm_ai.calibration import CALIBRATION_FILE, load_calibration  # noqa: E402
from arm_ai.sim import SimToRobot  # noqa: E402
from arm_ai.vision import load_vision_config  # noqa: E402
from arm_ai.vision.workspace import Workspace, _lm  # noqa: E402


def load_rows(folders):
    rows = []
    for f in folders:
        for r in csv.DictReader(open(Path(f) / "poses.csv")):
            if int(r.get("n_tips") or 0) > 0:
                r["_folder"] = str(f)
                rows.append(r)
    return rows


def write_centers(new_centers: dict) -> None:
    text = CALIBRATION_FILE.read_text()
    for name, new in new_centers.items():
        text, n = re.subn(rf"(^\s*{name}:\s*\{{[^}}]*?center:\s*)[-\d.]+", rf"\g<1>{new:g}", text, flags=re.M)
        if n != 1:
            sys.exit(f"could not update {name} in {CALIBRATION_FILE}")
    CALIBRATION_FILE.write_text(text)
    print(f"written to {CALIBRATION_FILE.name}. Record a few poses again to check.")


def fit_two_tips(args, rows):
    """Both fingertips, in pixels. The tips are a fixed distance s apart (the gripper servo is
    the same in every pose), so how far apart they LOOK gives their depth: this is what makes
    the joint offsets observable from an overhead camera. Unknowns: the joint offsets, s, and
    how far beyond the model's tcp the plasticine sits along the tool (t)."""
    import cv2

    from arm_ai.vision.gripper import detect_claw

    cfg = load_vision_config()
    ws = Workspace.load(cfg["workspace_file"], cfg["camera_file"])
    sim = ArmSim()
    to_robot = SimToRobot(sim)
    m = sim.model
    wrist_axis = m.joint("wrist_pitch").id
    idx = [ARM_JOINTS.index(j) for j in args.joints]
    data = []
    for r in rows:
        img = cv2.imread(str(Path(r["_folder"]) / r["image"]))
        claw = detect_claw(img, "blue", near=np.array([float(r["model_u"]), float(r["model_v"])]), near_px=300)
        if claw is None or len(claw.tips) < 2:
            continue
        q = np.array([float(r[f"q_{n}_deg"]) for n in ARM_JOINTS])
        data.append((r["name"], q, np.array(claw.tips)))
    if len(data) < len(idx) + 2:
        sys.exit(f"only {len(data)} poses with both tips visible")

    def model_tips(q, s, t):
        d = sim._kin(np.radians(q))
        T = d.site_xpos[sim.tcp_id]
        tool = d.xmat[sim.tool_body].reshape(3, 3) @ sim.tool_axis_local
        a = d.xaxis[wrist_axis]                       # opening direction ⟂ arm plane
        T = T + t / 1000.0 * tool
        P = to_robot.point(np.array([T + s / 2000.0 * a, T - s / 2000.0 * a]))
        return ws.robot_to_pixel(P)

    def residuals(p):
        dq, s, t = p[:len(idx)], p[len(idx)], p[len(idx) + 1]
        out = []
        for _name, q, obs in data:
            qq = q.copy()
            qq[idx] += dq
            pr = model_tips(qq, s, t)
            e1 = np.r_[pr[0] - obs[0], pr[1] - obs[1]]
            e2 = np.r_[pr[0] - obs[1], pr[1] - obs[0]]
            out.append(e1 if e1 @ e1 < e2 @ e2 else e2)
        return np.concatenate(out)

    p0 = np.r_[np.zeros(len(idx)), 70.0, 0.0]
    r0 = residuals(p0)
    p, r1 = _lm(residuals, p0, iters=150)
    J = np.empty((len(r1), len(p)))
    for j in range(len(p)):
        e = np.zeros_like(p)
        e[j] = 1e-4
        J[:, j] = (residuals(p + e) - r1) / 1e-4
    sigma2 = (r1 @ r1) / max(1, len(r1) - len(p))
    try:
        std = np.sqrt(np.diag(np.linalg.inv(J.T @ J)) * sigma2)
    except np.linalg.LinAlgError:
        std = np.full(len(p), np.inf)
    mmpp = ws.mm_per_px()
    e0 = np.linalg.norm(r0.reshape(-1, 2), axis=1)
    e1 = np.linalg.norm(r1.reshape(-1, 2), axis=1)
    print(f"{len(data)} poses, both fingertips. Tip error in the image: before {e0.mean():.1f} px "
          f"(~{e0.mean() * mmpp:.1f} mm), after {e1.mean():.2f} px (~{e1.mean() * mmpp:.1f} mm), max {e1.max():.2f} px")
    print(f"fingertip spacing s = {p[len(idx)]:.1f} ± {std[len(idx)]:.1f} mm, plasticine beyond the model tip "
          f"t = {p[len(idx) + 1]:+.1f} ± {std[len(idx) + 1]:.1f} mm")
    cal = load_calibration()
    print(f"{'joint':12s} {'offset':>8s} {'±':>6s}   center: now → new (servo degrees)")
    new_centers = {}
    for j, name in enumerate(args.joints):
        c = cal["joints"][name]
        new = c["center"] - c["direction"] * p[j]
        new_centers[name] = round(float(new), 1)
        flag = "  (poorly constrained)" if std[j] > 1.5 else ""
        print(f"{name:12s} {p[j]:+7.2f}° {std[j]:5.2f}°   {c['center']:g} → {new:.1f}{flag}")
    per = e1.reshape(-1, 2).mean(axis=1)
    print("per pose (px, after):", "  ".join(f"{n} {e:.2f}" for (n, _q, _o), e in zip(data, per)))
    if args.apply:
        bad = [n for j, n in enumerate(args.joints) if std[j] > 1.5]
        if bad:
            sys.exit(f"not applied: {bad} poorly constrained. Record more varied poses first.")
        write_centers(new_centers)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--joints", nargs="+", default=["base_yaw", "shoulder", "elbow", "wrist_pitch"],
                    help="joints whose offset is estimated (the rest stay 0)")
    ap.add_argument("--apply", action="store_true", help="write the new centers to servo_calibration.yaml")
    ap.add_argument("--rays-only", action="store_true",
                    help="old method: only the midpoint ray (no depth: poorly constrained)")
    args = ap.parse_args()

    rows = load_rows(args.datasets)
    if not args.rays_only:
        return fit_two_tips(args, rows)
    if len(rows) < len(args.joints) + 2:
        sys.exit(f"only {len(rows)} usable poses for {len(args.joints)} offsets: record more")
    cfg = load_vision_config()
    ws = Workspace.load(cfg["workspace_file"], cfg["camera_file"])
    sim = ArmSim()
    to_robot = SimToRobot(sim)
    C = ws.camera_position()
    Q = np.array([[float(r[f"q_{n}_deg"]) for n in ARM_JOINTS] for r in rows])
    rays = ws.rays(np.array([[float(r["tip_u"]), float(r["tip_v"])] for r in rows]))
    idx = [ARM_JOINTS.index(j) for j in args.joints]

    def residuals(d):
        out = []
        for q, ray in zip(Q, rays):
            qq = q.copy()
            qq[idx] += d
            P = to_robot.point(sim.fk(np.radians(qq)))
            v = P - C
            out.append(v - (v @ ray) * ray)         # perpendicular offset from the ray (mm)
        return np.concatenate(out)

    r0 = residuals(np.zeros(len(idx)))
    d, r1 = _lm(residuals, np.zeros(len(idx)), iters=100)
    # uncertainty: Gauss-Newton covariance scaled by the residual variance
    J = np.empty((len(r1), len(d)))
    for j in range(len(d)):
        e = np.zeros_like(d)
        e[j] = 1e-4
        J[:, j] = (residuals(d + e) - r1) / 1e-4
    dof = max(1, len(r1) - 2 * len(rows) // 3 - len(d))   # 3 comps per pose, ~2 independent
    sigma2 = (r1 @ r1) / dof
    try:
        std = np.sqrt(np.diag(np.linalg.inv(J.T @ J)) * sigma2)
    except np.linalg.LinAlgError:
        std = np.full(len(d), np.inf)

    def per_pose(r):
        return np.linalg.norm(r.reshape(-1, 3), axis=1)

    e0, e1 = per_pose(r0), per_pose(r1)
    print(f"{len(rows)} poses. Distance model tip ↔ camera ray: before {e0.mean():.1f} mm avg "
          f"({e0.max():.1f} max), after {e1.mean():.1f} mm avg ({e1.max():.1f} max)")
    cal = load_calibration()
    print(f"{'joint':12s} {'offset':>8s} {'±':>6s}   center: now → new (servo degrees)")
    new_centers = {}
    for j, name in enumerate(args.joints):
        c = cal["joints"][name]
        new = c["center"] - c["direction"] * d[j]
        new_centers[name] = round(float(new), 1)
        flag = "  (poorly constrained: more varied poses)" if std[j] > 1.5 else ""
        print(f"{name:12s} {d[j]:+7.2f}° {std[j]:5.2f}°   {c['center']:g} → {new:.1f}{flag}")
    print("per pose (mm, after):", "  ".join(f"{r['name']} {e:.1f}" for r, e in zip(rows, e1)))
    if args.apply:
        text = CALIBRATION_FILE.read_text()
        for name, new in new_centers.items():
            text, n = re.subn(rf"(^\s*{name}:\s*\{{[^}}]*?center:\s*)[-\d.]+", rf"\g<1>{new:g}", text, flags=re.M)
            if n != 1:
                sys.exit(f"could not update {name} in {CALIBRATION_FILE}")
        CALIBRATION_FILE.write_text(text)
        print(f"written to {CALIBRATION_FILE.name}. Record a few poses again to check.")


if __name__ == "__main__":
    main()
