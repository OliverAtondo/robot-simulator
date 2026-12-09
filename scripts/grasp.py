"""Grasp the dark object on the table: vision finds it, the arm model plans with BOTH fingers.

    .venv/bin/python scripts/grasp.py                 # plan only: where each fingertip would land
    .venv/bin/mjpython scripts/grasp.py --robot auto  # do it: open → over → down → close → lift
    .venv/bin/mjpython scripts/grasp.py --robot auto --pause 4   # wait 4 s at the bottom before closing

Rules (see the project memory):
  - vision only BEFORE (find the object: centre, outline, short side) and AFTER (photo to compare);
    it never looks at the claw;
  - the action uses only the arm model + calibration (servo_calibration.yaml, arm_geometry.yaml:
    TCP offset). No hand-made corrections;
  - the gripper is a PINCER, not a point: with the gripper open the two fingertips are
    --opening mm apart, centred on the TCP, along the closing direction. Both must land OUTSIDE
    the object's outline with --margin mm to spare, or nothing moves.
Frames: robot frame, mm (X forward from the base axis, Y = camera right / robot left, Z up).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_sequence import REST, board_health, channels_line, check, plan, run_segments  # noqa: E402
from pick_object import Planner  # noqa: E402

from arm_ai import ArmSim  # noqa: E402
from arm_ai.calibration import load_calibration  # noqa: E402
from arm_ai.hardware import servo_degrees_to_sim  # noqa: E402
from arm_ai.ik import reach_ik  # noqa: E402
from arm_ai.paths import ROOT  # noqa: E402
from arm_ai.safety import SafetyChecker  # noqa: E402
from arm_ai.sim import SimToRobot  # noqa: E402
from arm_ai.vision import load_vision_config  # noqa: E402
from arm_ai.vision.workspace import Workspace  # noqa: E402

BASE_EDGE_MM = 85.0          # base front edge in front of the rotation axis (user, tape measure)


def find_dark_object(img, ws, height, area=(140.0, 320.0, -70.0, 78.0), dark=None, exclude=None):
    """The object = what is NOT table inside the work area: a different colour (the red label) or
    much darker than the wood (the black body) — but not a shadow, which only darkens the wood and
    keeps its tint. Pieces of the same object are merged. → dict(centre, polygon (N,2) mm,
    short, long, close_dir, contour_px)."""
    import cv2

    # search where the arm can reach: a ring around the rotation axis (R min..max mm), within the base's turn
    r0, r1, th0, th1 = area
    th = np.radians(np.linspace(th0, th1, 60))
    ring = np.r_[np.c_[r1 * np.cos(th), r1 * np.sin(th)], np.c_[r0 * np.cos(th), r0 * np.sin(th)][::-1]]
    roi_px = ws.robot_to_pixel(np.c_[ring, np.zeros(len(ring))]).astype(np.int32)
    roi = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(roi, [roi_px], 255)
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    if exclude is not None:
        roi[exclude > 0] = 0                    # the arm itself (projected from the model), not an object
    inside = roi > 0
    L0, A0, B0 = (float(np.median(c[inside])) for c in (L, A, B))     # the table
    chroma = np.hypot(A - A0, B - B0)
    # a shadow keeps the wood's tint: its chroma scales with its lightness → compare the tint direction
    tint_a, tint_b = A0 - 128, B0 - 128
    k = np.clip(L / max(L0, 1), 0.2, 1.0)
    shadow_like = np.hypot(A - 128 - k * tint_a, B - 128 - k * tint_b) < 8
    thr_dark = (dark if dark is not None else 0.45 * L0)
    obj = ((chroma > 18) & ~shadow_like) | (L < thr_dark)
    m = (obj & inside).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))      # join label + body
    # cut thin appendages (keychain ring, strap): they are not where the fingers can hold the object
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [c for c in cs if 600 < cv2.contourArea(c) < 30000]

    def contrast(c):                             # a real object stands out from the wood, a stain does not
        blob = np.zeros(m.shape, np.uint8)
        cv2.drawContours(blob, [c], -1, 255, -1)
        sel = blob > 0
        return max((L0 - float(np.median(L[sel]))) / L0, float(np.median(chroma[sel])) / 40.0)

    cs = [c for c in cs if contrast(c) > 0.35]

    def size_mm(c):
        P = ws.pixel_to_robot(c.reshape(-1, 2).astype(float), h_obj=height)[:, :2]
        (_, _), (w, l), _ = cv2.minAreaRect(P.astype(np.float32))
        return min(w, l), max(w, l)

    # only things the gripper can hold: 10-40 mm across, at most 120 mm long (not the breadboard, the supply...)
    cs = [c for c in cs if 10 <= size_mm(c)[0] <= 40 and size_mm(c)[1] <= 120]
    if not cs:
        return None
    c = max(cs, key=contrast).reshape(-1, 2)       # the object stands out most (not a board edge or a stain)
    P = ws.pixel_to_robot(c.astype(float), h_obj=height)[:, :2]
    (cx, cy), (w, l), ang = cv2.minAreaRect(P.astype(np.float32))
    a = np.radians(ang)
    dw = np.array([np.cos(a), np.sin(a)])
    d = dw if w <= l else np.array([-dw[1], dw[0]])
    return {"centre": np.array([cx, cy]), "polygon": P, "short": float(min(w, l)), "long": float(max(w, l)),
            "close_dir": d, "contour_px": c}


def arm_mask(ws, sim, conv, q, shape, grow_px=30):
    """Pixels covered by the arm at pose q (model meshes projected), grown by grow_px."""
    import cv2
    import mujoco

    d = sim._kin(q)
    m = sim.model
    base = m.body("base_link").id
    mask = np.zeros(shape[:2], np.uint8)
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_bodyid[g] == base:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = (d.geom_xmat[g].reshape(3, 3) @ v.T).T + d.geom_xpos[g]
        px = ws.robot_to_pixel(conv.point(w)).astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(px), 255)
    return cv2.dilate(mask, np.ones((grow_px, grow_px), np.uint8))


def outside_distance(pt, poly):
    """+ mm outside the polygon, − inside."""
    import cv2

    return float(cv2.pointPolygonTest(poly.astype(np.float32).reshape(-1, 1, 2), (float(pt[0]), float(pt[1])), True)) * -1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", help="serial port or 'auto' (omit = plan only)")
    ap.add_argument("--image", help="plan from a saved photo instead of the camera (plan only)")
    ap.add_argument("--height", type=float, default=40.0, help="object height (mm), for the camera (tape: 40)")
    ap.add_argument("--z", type=float, default=24.0, help="model TCP height when closing (mm)")
    ap.add_argument("--lift", type=float, default=45.0, help="mm up after closing / for the approach")
    ap.add_argument("--opening", type=float, default=50.0, help="fingertip gap with the gripper open (mm; measured 50)")
    ap.add_argument("--margin", type=float, default=6.0, help="min clearance fingertip ↔ object edge (mm)")
    ap.add_argument("--pad-extra", type=float, default=5.0,
                    help="extra clearance for the LEFT finger (seen from behind): it carries the 1 cm pressure pad")
    ap.add_argument("--pause", type=float, default=0.5, help="seconds at the bottom before closing")
    ap.add_argument("--max-tilt", type=float, default=40.0)
    ap.add_argument("--max-speed", type=float, default=8.0, help="peak joint speed (model deg/s); the wrist servo "
                    "moves 1.4x that (its multiplier)")
    args = ap.parse_args()

    import cv2

    from arm_ai.vision.sources import open_source

    cfg = load_vision_config()
    ws = Workspace.load(cfg["workspace_file"], cfg["camera_file"])
    if not args.image:
        from arm_ai.vision.uvc import require_logitech

        require_logitech()
    if args.image:
        if args.robot:
            sys.exit("--image is for planning only (an old photo must not drive the real arm)")
        img = cv2.imread(args.image)
    else:
        src = open_source(cfg["source"])
        img, _ = src.snapshot()
        src.close()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(str(ROOT / "snapshots" / f"grasp_{stamp}_before.jpg"), img)
    excl = None
    if args.robot and not args.image:            # the arm may be in view: mask its own silhouette out
        from arm_ai.hardware import ServoBridge

        _b = ServoBridge(args.robot)
        _start = _b.firmware_positions
        _b.close()
        if _start:
            _cal = load_calibration()
            _sim = ArmSim()
            _q, _ = servo_degrees_to_sim(_start, _cal)
            excl = arm_mask(ws, _sim, SimToRobot(_sim), _q, img.shape)
    obj = find_dark_object(img, ws, args.height, exclude=excl)
    if obj is None:
        sys.exit("no dark object found in the work area")
    ctr, cd = obj["centre"], obj["close_dir"]
    side = "right" if ctr[1] > 0 else "left"
    print(f"VISION: object centre {ctr[0] / 10 - BASE_EDGE_MM / 10:.1f} cm forward of the base edge, "
          f"{abs(ctr[1]) / 10:.1f} cm to the camera {side}; {obj['short']:.0f} x {obj['long']:.0f} mm; "
          f"fingers close along {np.degrees(np.arctan2(cd[1], cd[0])):.0f}°")
    if obj["short"] > args.opening - 2 * args.margin:
        sys.exit(f"the object is {obj['short']:.0f} mm across: too wide for {args.opening:g} mm of opening "
                 f"with {args.margin:g} mm each side")

    cal = load_calibration()
    sim = ArmSim()
    saf = SafetyChecker(sim)
    saf.floor_geoms = [g for g in saf.floor_geoms if sim.model.geom_bodyid[g] != sim.model.body("claw").id]
    conv = SimToRobot(sim)
    P = Planner(sim, saf, conv, cal)
    g_cal = cal["gripper"]
    OPEN = g_cal["open"]
    GRIP = g_cal["open"] + g_cal["grip_fraction"] * (g_cal["closed"] - g_cal["open"])

    def pose_at(x, y, z, tol):
        Rt, tht = np.hypot(x, y), np.degrees(np.arctan2(y, x))
        for mt in (5, 10, 15, 20, 25, 30, 40):
            if mt > args.max_tilt:
                break
            Rc, thc, zc, ok = Rt, tht, z, True
            for _ in range(10):
                q, info = reach_ik(sim, saf, Rc / 1000, zc / 1000, cal=cal, max_tilt_deg=mt, margin_deg=8,
                                   max_torque_kgcm=9, tilt_step_deg=1)
                if q is None:
                    ok = False
                    break
                tip = conv.point(sim.fk(q))
                q[0] = np.radians(thc) - np.arctan2(tip[1], tip[0])
                q = P.align_roll(q, cd)
                t = conv.point(sim.fk(q))
                Rc += Rt - np.hypot(*t[:2])
                thc += tht - np.degrees(np.arctan2(t[1], t[0]))
                zc += z - t[2]                 # rolling swings the off-axis TCP up / down too
            if ok and np.linalg.norm(t - [x, y, z]) < tol:
                # the load AFTER the wrist roll (rolling shifts the claw's weight): must stay under the limit
                if saf.is_safe(q) and np.abs(saf.last_torque).max() / 9.81 * 100 <= 0.97 * 9.0:
                    return q, t, info["tilt_deg"]
        raise RuntimeError(f"no pose for X {x:.0f} Y {y:.0f} Z {z:.0f}")

    # which fingertip is the LEFT one (pressure pad): closing_dir turns rigidly with the claw, so its sign
    # relative to "the claw's left" is the one it has at the zero pose (base 0, roll 0: claw's left = robot +Y)
    s_left = 1.0 if P.closing_dir(np.zeros(5))[1] > 0 else -1.0
    half = args.opening / 2

    def fingertips(q, t):
        ld = s_left * P.closing_dir(q)                   # unit vector toward the claw's LEFT finger
        return t[:2] + half * ld, t[:2] - half * ld, ld

    try:
        aim = ctr.copy()
        for _ in range(3):                               # centre the object in the FREE gap between the fingers
            q_g, t_g, tilt = pose_at(aim[0], aim[1], args.z, 3)
            tl, tr, ld = fingertips(q_g, t_g)
            cl, cr = outside_distance(tl, obj["polygon"]), outside_distance(tr, obj["polygon"])
            shift = ((cr - args.margin) - (cl - args.margin - args.pad_extra)) / 2   # + = move toward the left finger
            if abs(shift) < 1.0:
                break
            aim = aim + shift * ld
        q_o, _, _ = pose_at(aim[0], aim[1], args.z + args.lift, 15)
    except RuntimeError as e:
        sys.exit(f"ARM: {e}")
    tl, tr, ld = fingertips(q_g, t_g)
    cl, cr = outside_distance(tl, obj["polygon"]), outside_distance(tr, obj["polygon"])
    tips, clear = [tl, tr], [cl, cr]
    print(f"ARM (model only): TCP {t_g[0] / 10 - BASE_EDGE_MM / 10:.1f} cm forward, {t_g[1] / 10:+.1f} cm sideways, "
          f"{t_g[2]:.0f} mm up (object centre shifted {np.linalg.norm(aim - ctr):.1f} mm to centre it in the free gap); "
          f"claw tilt {tilt:+.0f}°, wrist roll {np.degrees(q_g[4]):+.0f}°")
    for name, tp, c, need in (("LEFT finger (pad)", tl, cl, args.margin + args.pad_extra), ("RIGHT finger", tr, cr, args.margin)):
        print(f"  {name:18s}: {tp[0] / 10 - BASE_EDGE_MM / 10:.1f} cm forward, {tp[1] / 10:+.1f} cm sideways → "
              f"{'INSIDE the object' if c < 0 else f'{c:.0f} mm clear (needs {need:g})'}")
    if cl < args.margin + args.pad_extra or cr < args.margin:
        sys.exit("NOT moving: a fingertip would land too close to the object (see above)")
    vis = img.copy()
    cv2.drawContours(vis, [obj["contour_px"].reshape(-1, 1, 2)], -1, (0, 255, 0), 2)
    for t in tips:
        cv2.circle(vis, tuple(np.round(ws.robot_to_pixel([[t[0], t[1], 0]])[0]).astype(int)), 8, (0, 0, 255), 3)
    cv2.imwrite(str(ROOT / "snapshots" / f"grasp_{stamp}_plan.jpg"), vis)
    steps = [("open + over", q_o, OPEN, 0.5), ("down", q_g, OPEN, args.pause), ("close", q_g, GRIP, 0.8),
             ("lift", q_o, GRIP, 0.5)]
    for n, q, g, _ in steps:
        print(f"  {n:12s} servos {np.round(channels_line(q, g, cal)[:6], 1)}")
    if not args.robot:
        print(f"plan only (snapshots/grasp_{stamp}_plan.jpg: object outline green, fingertips red)")
        return

    from arm_ai.hardware import ServoBridge

    b = ServoBridge(args.robot)
    start = b.firmware_positions
    rep = b.command("?")
    errs0, ok = board_health(rep)
    if not start or not ok:
        b.close()
        sys.exit("board position unknown or PCA not answering: not moving")
    b.command("U")                                     # pressure latch off before a new grasp
    q0, _ = servo_degrees_to_sim(start, cal)
    segs = plan(q0, start[cal["gripper"]["channel"]], [(n, tuple(np.degrees(q)), g, p) for n, q, g, p in steps], args.max_speed, cal)
    okp, _ = check(segs, saf, 9.0, cal)
    if not okp:
        b.close()
        sys.exit("path rejected by MuJoCo: nothing sent")
    spd = float(rep.split(" SPD ")[1].split()[0]) if " SPD " in rep else None
    b.command(f"S {2 * args.max_speed * 1.4:.0f}")
    try:
        run_segments(segs, b, sim, cal)
    finally:
        time.sleep(0.5)
        r = b.command("?")
        print("end:", r[:80], "| pressure", r.split(" PRES ")[1].split()[0] if " PRES " in r else "?")
        if spd:
            b.command(f"S {spd:.0f}")
        b.close()
    src = open_source(cfg["source"])
    after, _ = src.snapshot()
    src.close()
    cv2.imwrite(str(ROOT / "snapshots" / f"grasp_{stamp}_after.jpg"), after)
    print(f"photos: snapshots/grasp_{stamp}_before.jpg / _after.jpg")


if __name__ == "__main__":
    main()
