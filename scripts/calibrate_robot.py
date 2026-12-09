"""Calibrate the CAMERA and the ARM together with one ArUco marker stuck on the claw.

Steps (the lens itself is already calibrated: config/camera.yaml, calibrate_intrinsics.py):

    .venv/bin/python scripts/calibrate_robot.py marker                       # 1. PDF: print, cut, stick
    .venv/bin/python scripts/calibrate_robot.py see                          # 2. live: is it seen?
    .venv/bin/mjpython scripts/calibrate_robot.py record                     # 3a. dry run: grid + servos
    .venv/bin/mjpython scripts/calibrate_robot.py record --robot auto        # 3b. the arm visits the grid
    .venv/bin/python scripts/calibrate_robot.py fit datasets/robotcal_XXX    # 4. adjustments (writes nothing)
    .venv/bin/python scripts/calibrate_robot.py fit datasets/robotcal_XXX --apply   # 5. write them
    .venv/bin/mjpython scripts/calibrate_robot.py record --robot auto --quick       # 6. check: record
    .venv/bin/python scripts/calibrate_robot.py fit datasets/robotcal_YYY            #    again; "BEFORE" = now
    .venv/bin/python scripts/calibrate_robot.py selftest                     # the math, on fake data

What happens
  record: the arm goes (slowly, every move checked in MuJoCo first) to a grid of claw positions
          over the table (X forward, Y left, two heights), each with a different wrist roll and
          tilt. At each one it waits until the servos arrived and settled, then the camera takes
          several photos and finds the 4 corners of the claw marker (sub-pixel). Saved: commanded
          servo degrees + corners + photo, in datasets/robotcal_<date>/.
  fit:    one least-squares fit ("hand-eye calibration") of
            - the camera pose in the robot frame (6 numbers)        → config/workspace.yaml
            - the zero error of shoulder, elbow, wrist_pitch (deg)  → centers in servo_calibration.yaml
            - where the marker sits on the claw (6 numbers, so it does not need to be measured)
          so that the model, with the corrected angles, puts the marker's corners exactly where
          the camera saw them. It prints the error per pose BEFORE (current files) and AFTER,
          in pixels and in mm at the marker, and the uncertainty of each number.
  NOT fitted, on purpose:
    - base_yaw zero: turning the whole arm is identical to turning the camera around the base
      axis, the camera cannot tell them apart. The robot frame's +X stays "where the arm points
      with the base servo at its center", by definition.
    - wrist_roll zero: a marker on the claw turns WITH the roll, so its zero is mixed with how
      the marker was stuck. (The roll direction was already checked with the camera.)
    Use --joints to change the list (base_yaw / wrist_roll get a soft prior if you add them).

Frames and units: robot frame = origin on the base_yaw axis at table level, +X forward, +Y left,
+Z up, mm. Joint offsets in degrees, simulation convention: real angle = model angle + δ, so the
new servo center = old center − direction · δ.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_sequence import REST, board_health, channels_line, check, plan, run_segments  # noqa: E402

from arm_ai import ARM_JOINTS, ArmSim  # noqa: E402
from arm_ai.calibration import CALIBRATION_FILE, load_calibration  # noqa: E402
from arm_ai.hardware import servo_degrees_to_sim  # noqa: E402
from arm_ai.paths import ROOT  # noqa: E402
from arm_ai.vision import load_vision_config  # noqa: E402
from arm_ai.vision.workspace import Workspace  # noqa: E402

DEFAULT_JOINTS = ("shoulder", "elbow", "wrist_pitch")
PIXEL_SIGMA = 0.5            # px, corner noise used to weight the fit
PRIOR_DEG = {"base_yaw": 3.0, "wrist_roll": 5.0}    # soft priors (gauge / marker-mixed joints)
PRIOR_OTHER_DEG = 20.0
GRIP_DEG = 90.0              # gripper half open during the record (limits 70-115)


# ------------------------------------------------------------------------------ marker
def marker_spec(cfg, size_mm=None):
    g = cfg["markers"]["gripper"]
    return cfg["markers"]["dictionary"], int(g["id"]), float(size_mm or g["size_mm"])


def make_detector(dictionary: str):
    import cv2

    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 4
    return cv2.aruco.ArucoDetector(d, p)


def find_marker(img, det, mid: int):
    corners, ids, _ = det.detectMarkers(img)
    if ids is None:
        return None
    for c, i in zip(corners, ids.ravel()):
        if int(i) == mid:
            return c.reshape(4, 2).astype(float)
    return None


def local_corners(size: float) -> np.ndarray:
    """OpenCV ArUco corner order (top-left, top-right, bottom-right, bottom-left), marker frame
    x right, y up (printed), z out of the paper. Same order SOLVEPNP_IPPE_SQUARE wants."""
    s = size / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)


def rod(v) -> np.ndarray:
    import cv2

    return cv2.Rodrigues(np.asarray(v, float).reshape(3))[0]


def unrod(R) -> np.ndarray:
    import cv2

    return cv2.Rodrigues(np.asarray(R, float))[0].ravel()


# ------------------------------------------------------------------------------ arm model
class ArmModel:
    """The claw body's pose in the robot frame (mm) for joint angles q (rad)."""

    def __init__(self):
        from arm_ai.sim import SimToRobot

        self.sim = ArmSim(calibration=True, geometry=True)
        self.conv = SimToRobot(self.sim)
        X, Y = self.conv.X, self.conv.Y
        self.Rw = np.array([[X[0], X[1], 0.0], [Y[0], Y[1], 0.0], [0.0, 0.0, 1.0]])
        self.claw = self.sim.model.body("claw").id

    def claw_pose(self, q):
        d = self.sim._kin(np.asarray(q, float))
        R = self.Rw @ d.xmat[self.claw].reshape(3, 3)
        return R, self.conv.point(d.xpos[self.claw].copy())


class Problem:
    """Parameter vector: [cam rvec 3, cam tvec 3 (mm), marker rvec 3, marker t 3 (mm, claw frame),
    joint offsets (deg) for `joints`]. Fixed parts are kept out of the vector."""

    def __init__(self, model, K, dist, size, qs, corners, joints, fix_camera, cam0, marker0, prior=True):
        self.model, self.K, self.dist = model, K, dist
        self.local = local_corners(size)
        self.qs, self.uv = [np.asarray(q, float) for q in qs], [np.asarray(c, float) for c in corners]
        self.joints = list(joints)
        self.jidx = [ARM_JOINTS.index(j) for j in self.joints]
        self.fix_camera, self.cam0, self.prior = fix_camera, np.asarray(cam0, float), prior
        self.x0 = np.r_[[] if fix_camera else self.cam0, marker0, np.zeros(len(self.joints))]

    def unpack(self, x):
        i = 0
        if self.fix_camera:
            cam = self.cam0
        else:
            cam, i = x[:6], 6
        return cam, x[i:i + 3], x[i + 3:i + 6], x[i + 6:]

    def project(self, x, k):
        import cv2

        cam, mr, mt, dl = self.unpack(x)
        q = self.qs[k].copy()
        q[self.jidx] += np.radians(dl)
        Rc, pc = self.model.claw_pose(q)
        P = (Rc @ (rod(mr) @ self.local.T + mt[:, None])).T + pc
        uv, _ = cv2.projectPoints(P, cam[:3], cam[3:], self.K, self.dist)
        depth = (rod(cam[:3]) @ P.mean(0) + cam[3:])[2]
        return uv.reshape(4, 2), depth

    def residuals(self, x, keep=None):
        keep = range(len(self.qs)) if keep is None else keep
        r = [((self.project(x, k)[0] - self.uv[k]) / PIXEL_SIGMA).ravel() for k in keep]
        if self.prior:
            dl = self.unpack(x)[3]
            r.append(np.array([d / PRIOR_DEG.get(j, PRIOR_OTHER_DEG) for d, j in zip(dl, self.joints)]))
        return np.concatenate(r)

    def per_pose(self, x):
        """(pixel error, mm error at the marker) per pose: mean corner distance."""
        out = []
        for k in range(len(self.qs)):
            uv, depth = self.project(x, k)
            px = float(np.linalg.norm(uv - self.uv[k], axis=1).mean())
            out.append((px, px * depth / self.K[0, 0]))
        return out


def jacobian(fun, x, eps=1e-6):
    r = fun(x)
    J = np.empty((len(r), len(x)))
    for j in range(len(x)):
        dx = np.zeros_like(x)
        dx[j] = eps * max(1.0, abs(x[j]))
        J[:, j] = (fun(x + dx) - r) / dx[j]
    return J


def lm(fun, x0, iters=100):
    from arm_ai.vision.workspace import _lm

    return _lm(fun, x0, iters=iters)


def init_marker(model, K, dist, ws_rvec, ws_tvec, size, qs, corners):
    """Marker pose on the claw from each photo (PnP + the current camera pose), averaged."""
    import cv2

    Rcr, tcr = rod(ws_rvec), np.asarray(ws_tvec, float).reshape(3)
    Rs, ts = [], []
    for q, c in zip(qs, corners):
        ok, rv, tv = cv2.solvePnP(local_corners(size), np.asarray(c, float), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        R_rm = Rcr.T @ rod(rv)
        p_rm = Rcr.T @ (tv.ravel() - tcr)
        Rc, pc = model.claw_pose(q)
        Rs.append(Rc.T @ R_rm)
        ts.append(Rc.T @ (p_rm - pc))
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return np.r_[unrod(R), np.median(ts, axis=0)]


def solve(model, K, dist, size, qs, corners, joints, fix_camera, ws_rvec, ws_tvec, verbose=True):
    """Returns dict with x, problem, before/after per-pose errors, sigmas, kept poses."""
    cam0 = np.r_[np.asarray(ws_rvec, float).ravel(), np.asarray(ws_tvec, float).ravel()]
    m0 = init_marker(model, K, dist, ws_rvec, ws_tvec, size, qs, corners)
    # BEFORE: current camera + current servo centers; only the marker's place is fitted
    before_p = Problem(model, K, dist, size, qs, corners, [], True, cam0, m0, prior=False)
    xb, _ = lm(before_p.residuals, before_p.x0)
    before = before_p.per_pose(xb)
    # AFTER: everything; poses that disagree badly (marker misdetected, servo stuck) are dropped
    P = Problem(model, K, dist, size, qs, corners, joints, fix_camera, cam0, xb, prior=True)
    keep = list(range(len(qs)))
    x = P.x0
    for _ in range(3):
        x, _ = lm(lambda v: P.residuals(v, keep), x)
        err = np.array([e[0] for e in P.per_pose(x)])
        lim = max(3.0 * np.median(err[keep]), 2.0)
        new_keep = [k for k in range(len(qs)) if err[k] <= lim]
        if new_keep == keep or len(new_keep) < max(8, len(x) // 2):
            break
        keep = new_keep
    r = P.residuals(x, keep)
    J = jacobian(lambda v: P.residuals(v, keep), x)
    dof = max(len(r) - len(x), 1)
    s2 = float(r @ r) / dof
    try:
        cov = np.linalg.inv(J.T @ J) * s2
        sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        sig = np.full(len(x), np.nan)
    return {"x": x, "P": P, "before": before, "after": P.per_pose(x), "sigma": sig, "keep": keep,
            "rms_px": float(np.sqrt(np.mean([P.per_pose(x)[k][0] ** 2 for k in keep])))}


def tcp_shift(P, x, ws):
    """Per pose: the claw tip (TCP) where the fit says it really was (corrected angles, new camera)
    vs where the current files put it (model angles, old camera), compared in the image and
    converted to mm at the tip — what a pick aimed with the old files would miss by."""
    import cv2

    cam, _, _, dl = P.unpack(x)
    sim, conv = P.model.sim, P.model.conv
    out = []
    for q in P.qs:
        qt = q.copy()
        qt[P.jidx] += np.radians(dl)
        p_old, p_new = conv.point(sim.fk(q)), conv.point(sim.fk(qt))
        uv_old = ws.robot_to_pixel([p_old])[0]
        uv_new = cv2.projectPoints(p_new.reshape(1, 3), cam[:3], cam[3:], ws.K, ws.dist)[0].reshape(2)
        depth = (rod(cam[:3]) @ p_new + cam[3:])[2]
        out.append(float(np.linalg.norm(uv_new - uv_old) * depth / ws.K[0, 0]))
    return out


def report(res, ws, names, joints, cal, fix_camera):
    P, x, sig = res["P"], res["x"], res["sigma"]
    cam, mr, mt, dl = P.unpack(x)
    tcp = tcp_shift(P, x, ws)
    print("\nper pose: marker corners vs the photo (mm at the marker), and TCP SHIFT = how far the claw tip")
    print("really was from where the CURRENT files think (seen from the camera, mm) — the pick error:")
    print(f"  {'pose':28s} {'BEFORE':>16s} {'AFTER':>16s} {'TCP shift':>10s}")
    for k, n in enumerate(names):
        b, a = res["before"][k], res["after"][k]
        flag = "" if k in res["keep"] else "   ← left out (does not agree)"
        print(f"  {n:28s} {b[0]:6.1f} px {b[1]:5.1f} mm {a[0]:6.1f} px {a[1]:5.1f} mm {tcp[k]:7.1f} mm{flag}")
    kb = [res["before"][k][1] for k in res["keep"]]
    ka = [res["after"][k][1] for k in res["keep"]]
    kt = [tcp[k] for k in res["keep"]]
    print(f"  {'average':28s} {'':9s}{np.mean(kb):5.1f} mm {'':9s}{np.mean(ka):5.1f} mm {np.mean(kt):7.1f} mm"
          f"   (worst TCP shift {max(kt):.1f} mm)")
    s_dl = sig[-len(joints):] if joints else []
    print("\njoint zero errors (real angle = model angle + δ):")
    new_centers = {}
    for j, d, s in zip(joints, dl, s_dl):
        c = cal["joints"][j]
        new = c["center"] - c["direction"] * d
        new_centers[j] = round(float(new), 1)
        weak = "   ← not well constrained: add poses" if s > 1.5 else ""
        print(f"  {j:12s} δ {d:+6.2f}° ± {s:4.2f}°   servo center {c['center']:g} → {new:.1f}{weak}")
    if not fix_camera:
        C_old = ws.camera_position()
        Rn = rod(cam[:3])
        C_new = -Rn.T @ cam[3:]
        ang = np.degrees(np.arccos(np.clip((np.trace(Rn @ ws.R.T) - 1) / 2, -1, 1)))
        print(f"\ncamera: moved {np.linalg.norm(C_new - C_old):.1f} mm and turned {ang:.2f}° vs config/workspace.yaml"
              f"\n  position X {C_old[0]:.1f} Y {C_old[1]:.1f} Z {C_old[2]:.1f} → X {C_new[0]:.1f} Y {C_new[1]:.1f} "
              f"Z {C_new[2]:.1f} mm (± {sig[3:6].max():.1f} mm in camera axes)")
    print(f"\nmarker on the claw: {np.linalg.norm(mt):.0f} mm from the claw body origin "
          f"(fitted, no need to measure it). Fit RMS {res['rms_px']:.2f} px over {len(res['keep'])} poses.")
    return new_centers, cam


# ------------------------------------------------------------------------------ commands
def cmd_marker(cfg, args):
    import cv2

    from arm_ai.vision.pdf import PAPERS_MM, PdfPage

    dictionary, mid, size = marker_spec(cfg, args.marker_mm)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    W, H = PAPERS_MM[args.paper]
    page = PdfPage(W, H)
    x, y = 15.0, 15.0
    sizes = [size] + [s for s in (30.0, 25.0, 20.0) if abs(s - size) > 0.5]
    for s in sizes:
        quiet = max(4.0, s / 6)                    # white border: at least one marker cell
        cell = s + 2 * quiet
        img = cv2.aruco.generateImageMarker(d, mid, 600)
        page.rect(x, y, cell, cell, 0.2)           # cut on this line
        page.image(img, x + quiet, y + quiet, s, s)
        page.line(x + cell / 2, y + 1.0, x + cell / 2, y + quiet - 1.0, 0.4)
        page.text(x, y + cell + 4.5, f"GARRA id {mid}: {s:g} mm", 8)
        x += cell + 12
    page.text(15, y + 60, "Imprime al 100 %. Usa el MAS GRANDE que quepa plano en la garra (con su borde blanco).", 9)
    page.text(15, y + 66, "Mide el cuadro negro con regla y usa ese numero en --marker-mm (o en vision.yaml).", 9)
    page.ruler(15, H - 14, 100)
    out = Path(args.out or ROOT / "print" / f"claw_marker_{args.paper}.pdf")
    page.save(out)
    print(f"{out}\nPrint at 100 %. Stick the BIGGEST one that fits FLAT on a face of the claw that the camera\n"
          "sees from above when the claw points down (e.g. the side of the gripper servo), with its white\n"
          "border. It must not move or bend. Exact place / angle do not matter (the fit finds them).\n"
          f"MEASURE the black square and set markers.gripper.size_mm in config/vision.yaml (now {size:g}).")


def cmd_see(cfg, args):
    import cv2

    from arm_ai.vision import fit_for_screen
    from arm_ai.vision.sources import open_source

    dictionary, mid, size = marker_spec(cfg, args.marker_mm)
    det = make_detector(dictionary)
    ws = Workspace.load(cfg["workspace_file"], cfg["camera_file"])
    src = open_source(args.source or cfg["source"])
    print(f"Looking for marker id {mid} ({size:g} mm). Q quits.")
    try:
        while True:
            img, _ = src.snapshot()
            c = find_marker(img, det, mid)
            view = img.copy()
            msg = "marker NOT seen"
            if c is not None:
                ok, rv, tv = cv2.solvePnP(local_corners(size), c, ws.K, ws.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                p = ws.R.T @ (tv.ravel() - np.asarray(ws.tvec, float))
                side = float(np.linalg.norm(c[0] - c[1]))
                cv2.polylines(view, [c.astype(np.int32)], True, (0, 255, 0), 3)
                cv2.circle(view, tuple(c[0].astype(int)), 8, (0, 0, 255), -1)
                msg = (f"marker seen: {side:.0f} px side, at X {p[0]:.0f} Y {p[1]:.0f} Z {p[2]:.0f} mm "
                       f"({'OK' if side >= 35 else 'small: bigger marker = better'})")
            cv2.putText(view, msg, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
            cv2.putText(view, msg, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            shown, _ = fit_for_screen(view)
            cv2.imshow("calibrate_robot see", shown)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                break
    finally:
        src.close()
        cv2.destroyAllWindows()


def grid_poses(sim, safety, conv, cal, xs, ys, zs, rolls, tilts, max_torque=7.0):
    """Claw positions on a grid (serpentine order), each with its own roll / extra wrist tilt."""
    from arm_ai.ik import min_torque_ik

    def servo_ok(q):
        degs = channels_line(q, GRIP_DEG, cal)
        return all(cal["joints"][j]["min"] + 5 <= degs[cal["joints"][j]["channel"]] <= cal["joints"][j]["max"] - 5
                   for j in ARM_JOINTS)

    poses, k = [], 0
    for zi, z in enumerate(zs):
        for xi, x in enumerate(xs):
            for y in (ys if (xi + zi) % 2 == 0 else ys[::-1]):
                R, th = float(np.hypot(x, y)), float(np.arctan2(y, x))
                q = None
                for tilt, margin in ((30, 12), (45, 10)):
                    q, _ = min_torque_ik(sim, safety, z / 1000, r=R / 1000, r_tol=0.004, max_tilt_deg=tilt,
                                         margin_deg=margin, cal=cal)
                    if q is not None:
                        break
                if q is None:
                    print(f"  skip X {x:.0f} Y {y:.0f} Z {z:.0f}: out of gentle reach")
                    continue
                tip = conv.point(sim.fk(q))
                q[0] = th - np.arctan2(tip[1], tip[0])
                for roll, tilt in ((rolls[k % len(rolls)], tilts[k % len(tilts)]), (rolls[k % len(rolls)], 0), (0, 0)):
                    qq = q.copy()
                    qq[4] = np.radians(roll)
                    qq[3] += np.radians(tilt)
                    if (servo_ok(qq) and safety.is_safe(qq)
                            and np.abs(safety.last_torque).max() / 9.81 * 100 <= 0.95 * max_torque):
                        break
                else:
                    print(f"  skip X {x:.0f} Y {y:.0f} Z {z:.0f}: no safe roll / tilt")
                    continue
                poses.append({"name": f"g{len(poses):02d} X{x:.0f} Y{y:+.0f} Z{z:.0f} r{roll:+.0f}",
                              "q_deg": np.degrees(qq).round(2).tolist()})
                k += 1
    return poses


def cmd_record(cfg, args):
    from arm_ai.safety import SafetyChecker
    from arm_ai.sim import SimToRobot

    cal = load_calibration()
    sim = ArmSim()
    safety = SafetyChecker(sim)
    conv = SimToRobot(sim)
    if args.quick:
        xs, ys, zs = [165.0, 205.0], [-60.0, 0.0, 60.0], [70.0]
    else:
        xs, ys, zs = args.x, args.y, args.z
    print(f"grid: X {xs}  Y {ys}  Z {zs} mm (claw tip), rolls {args.rolls}°, extra wrist tilts {args.tilts}°")
    poses = grid_poses(sim, safety, conv, cal, xs, ys, zs, args.rolls, args.tilts, args.max_torque)
    if len(poses) < 6:
        sys.exit("fewer than 6 reachable poses: change --x / --y / --z")
    steps = [("rest", REST, GRIP_DEG, 0.5)] + [(p["name"], tuple(p["q_deg"]), GRIP_DEG, 0.0) for p in poses]
    steps.append(("rest", REST, GRIP_DEG, 0.5))
    for p in poses:
        tip = conv.point(sim.fk(np.radians(p["q_deg"])))
        servo = channels_line(np.radians(p["q_deg"]), GRIP_DEG, cal)
        print(f"  {p['name']:26s} servo {[round(v, 1) for v in servo]} → tip X {tip[0]:.0f} Y {tip[1]:.0f} Z {tip[2]:.0f}")

    robot, start = None, None
    if args.robot:
        from arm_ai.hardware import ServoBridge

        robot = ServoBridge(args.robot)
        start = robot.firmware_positions
        rep = robot.command("?")
        errs0, pca_ok = board_health(rep)
        if not start or not pca_ok:
            robot.close()
            sys.exit("board position unknown or PCA not answering: not moving")
    if start is None:
        start = channels_line(np.radians(REST), GRIP_DEG, cal)
    q0, _ = servo_degrees_to_sim(start, cal)
    segs = plan(q0, start[cal["gripper"]["channel"]], steps, args.max_speed, cal)
    print(f"Checking the whole path in MuJoCo (peak {args.max_speed}°/s):")
    ok, _ = check(segs, safety, args.max_torque, cal)
    if not ok:
        if robot:
            robot.close()
        sys.exit("path rejected: nothing was sent")
    if robot is None:
        print(f"Dry run OK: {len(poses)} poses, about {len(poses) * 12 / 60:.0f} min. "
              "Add --robot auto to move the real arm.")
        return

    import cv2

    from arm_ai.vision.sources import open_source

    dictionary, mid, size = marker_spec(cfg, args.marker_mm)
    det = make_detector(dictionary)
    ws = Workspace.load(cfg["workspace_file"], cfg["camera_file"])
    src = open_source(args.source or cfg["source"])
    out = Path(args.out) if args.out else ROOT / "datasets" / time.strftime("robotcal_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    names = {p["name"] for p in poses}
    rows = []

    def wait_arrived(timeout=6.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            r = robot.command("?").split()
            if "POS" in r and "TGT" in r:
                i, t = r.index("POS"), r.index("TGT")
                pos, tgt = np.array(r[i + 1:i + 7], float), np.array(r[t + 1:t + 7], float)
                if np.abs(pos - tgt).max() < 0.2:
                    return pos.tolist()
            time.sleep(0.1)
        return None

    def capture(name, q, g):
        if name not in names:
            return
        pos = wait_arrived()
        time.sleep(args.settle)
        found, first = [], None
        for _ in range(args.frames):
            img, _ = src.snapshot()
            first = img if first is None else first
            c = find_marker(img, det, mid)
            if c is not None:
                found.append(c)
        k = len(rows)
        fname = f"pose_{k:03d}.jpg"
        cv2.imwrite(str(out / fname), first, [cv2.IMWRITE_JPEG_QUALITY, 95])
        servo = channels_line(q, g, cal)
        row = {"name": name, "servo_deg": [round(v, 2) for v in servo], "firmware_pos": pos, "image": fname,
               "n_seen": len(found), "n_frames": args.frames}
        if len(found) >= max(1, args.frames // 2):
            C = np.array(found)
            row["corners"] = C.mean(0).round(3).tolist()
            row["corners_std_px"] = round(float(C.std(0).max()), 3)
            print(f"  {name}: marker seen {len(found)}/{args.frames}, corner jitter {row['corners_std_px']:.2f} px")
        else:
            print(f"  {name}: marker NOT seen ({len(found)}/{args.frames}) — this pose is skipped in the fit")
        rows.append(row)

    fw = None
    rep = robot.command("?")
    if " SPD " in rep:
        fw = float(rep.split(" SPD ")[1].split()[0])
        robot.command(f"S {min(600.0, 2 * args.max_speed):.0f}")
    try:
        run_segments(segs, robot, sim, cal, None, after_step=capture)
        print("Done.")
    except KeyboardInterrupt:
        print("Stopped: the arm holds the last pose sent.")
    finally:
        time.sleep(0.5)
        if fw is not None:
            robot.command(f"S {fw:.0f}")
        errs1, pca_ok = board_health(robot.command("?"))
        if errs1 is not None and (not pca_ok or errs1 > errs0):
            print(f"WARNING: {errs1 - errs0} I2C errors during the run: the arm may not have followed.")
        robot.close()
        src.close()
        info = {"date": time.strftime("%Y-%m-%d %H:%M:%S"),
                "marker": {"dictionary": dictionary, "id": mid, "size_mm": size},
                "calibration": cal, "camera_file": cfg["camera_file"], "workspace_file": cfg["workspace_file"],
                "settle_s": args.settle, "poses": rows}
        (out / "robotcal.json").write_text(json.dumps(info, indent=1))
        n_ok = sum("corners" in r for r in rows)
        print(f"dataset: {out.relative_to(ROOT)} ({n_ok}/{len(rows)} poses with the marker)\n"
              f"next: .venv/bin/python scripts/calibrate_robot.py fit {out.relative_to(ROOT)}")


def load_dataset(folder):
    info = json.loads((Path(folder) / "robotcal.json").read_text())
    rows = [r for r in info["poses"] if "corners" in r]
    cal = info["calibration"]
    qs = [servo_degrees_to_sim(r["servo_deg"], cal)[0] for r in rows]
    return info, rows, cal, qs


def cmd_fit(cfg, args):
    info, rows, cal_rec, qs = load_dataset(args.dataset)
    if len(rows) < 8:
        sys.exit(f"only {len(rows)} poses with the marker: need at least 8")
    size = float(args.marker_mm or info["marker"]["size_mm"])
    ws = Workspace.load(info["workspace_file"], info["camera_file"])
    model = ArmModel()
    joints = args.joints
    print(f"{len(rows)} poses, marker {size:g} mm, fitting: {'' if args.fix_camera else 'camera pose + '}"
          f"{', '.join(joints) or 'no joints'} + marker place")
    res = solve(model, ws.K, ws.dist, size, qs, [r["corners"] for r in rows], joints, args.fix_camera,
                ws.rvec, ws.tvec)
    new_centers, cam = report(res, ws, [r["name"] for r in rows], joints, cal_rec, args.fix_camera)
    if not args.apply:
        print("\nNothing written. Add --apply to save these adjustments (a backup is kept).")
        return
    cal_now = load_calibration()
    changed = [j for j in ARM_JOINTS if abs(cal_now["joints"][j]["center"] - cal_rec["joints"][j]["center"]) > 0.05]
    if changed:
        sys.exit(f"servo centers changed since this dataset was recorded ({changed}): record again, then fit")
    bdir = ROOT / "config" / "backups" / time.strftime("%Y%m%d_%H%M%S")
    bdir.mkdir(parents=True, exist_ok=True)
    geo_file = ROOT / "config" / "arm_geometry.yaml"
    for f in (CALIBRATION_FILE, Path(info["workspace_file"]), geo_file):
        f = f if f.is_absolute() else ROOT / f
        shutil.copy2(f, bdir / f.name)
    text = CALIBRATION_FILE.read_text()
    stamp = time.strftime("%Y-%m-%d")
    for j, c in new_centers.items():
        pat = re.compile(rf"^(\s*{j}:\s*\{{[^}}]*?center:\s*)(-?[\d.]+)(.*)$", re.M)
        text, n = pat.subn(lambda m: f"{m.group(1)}{c:g}{m.group(3)}  [center {m.group(2)} → {c:g}: calibrate_robot.py {stamp}]", text)
        if n != 1:
            sys.exit(f"could not find the {j} line in {CALIBRATION_FILE}")
    CALIBRATION_FILE.write_text(text)
    if not args.fix_camera:
        new_ws = Workspace(ws.K, ws.dist, cam[:3].copy(), cam[3:].copy(), ws.image_size, ws.markers, res["rms_px"],
                           {**(ws.meta or {}), "method": "calibrate_robot.py (ArUco on the claw, hand-eye fit)",
                            "dataset": str(args.dataset)})
        wf = Path(info["workspace_file"])
        new_ws.save(wf if wf.is_absolute() else ROOT / wf)
    geo = geo_file.read_text()
    geo2 = re.sub(r"^(reach_correction_mm:\s*)[-\d.]+", r"\g<1>0.0", geo, flags=re.M)
    if geo2 != geo:
        geo_file.write_text(geo2)
        print("arm_geometry.yaml: reach_correction_mm → 0 (it was a hand fix for the old calibration)")
    print(f"written: {CALIBRATION_FILE.relative_to(ROOT)}"
          f"{'' if args.fix_camera else ', ' + str(info['workspace_file'])}; backup in {bdir.relative_to(ROOT)}\n"
          "check it: record --robot auto --quick, then fit that dataset: its BEFORE column is the new error.")


def cmd_selftest(cfg, args):
    """Fake photos from known errors (camera moved, joints off) + noise: does the fit find them?"""
    import cv2

    from arm_ai.safety import SafetyChecker
    from arm_ai.sim import SimToRobot

    rng = np.random.default_rng(1)
    cal = load_calibration()
    ws = Workspace.load(cfg["workspace_file"], cfg["camera_file"])
    model = ArmModel()
    sim = ArmSim()
    poses = grid_poses(sim, SafetyChecker(sim), SimToRobot(sim), cal, [150.0, 185.0, 215.0],
                       [-90.0, -45.0, 0.0, 45.0, 90.0], [40.0, 100.0], [-40.0, 0.0, 40.0], [0.0, -12.0, 12.0])
    qs = [servo_degrees_to_sim(channels_line(np.radians(p["q_deg"]), GRIP_DEG, cal), cal)[0] for p in poses]
    true_d = {"shoulder": 2.5, "elbow": -3.0, "wrist_pitch": -8.0}
    cam_true = np.r_[unrod(rod([0.01, -0.015, 0.02]) @ ws.R), np.asarray(ws.tvec, float) + [8.0, -12.0, 15.0]]
    mk_true = np.r_[0.2, -0.1, 0.3, 5.0, 25.0, 30.0]
    size = 30.0
    Pt = Problem(model, ws.K, ws.dist, size, qs, [np.zeros((4, 2))] * len(qs), list(true_d), False, cam_true, mk_true[:6],
                 prior=False)
    xt = np.r_[cam_true, mk_true, list(true_d.values())]
    corners = [Pt.project(xt, k)[0] + rng.normal(0, 0.3, (4, 2)) for k in range(len(qs))]
    res = solve(model, ws.K, ws.dist, size, qs, corners, list(DEFAULT_JOINTS), False, ws.rvec, ws.tvec)
    report(res, ws, [p["name"] for p in poses], list(DEFAULT_JOINTS), cal, False)
    dl = res["P"].unpack(res["x"])[3]
    print(f"\nselftest: {len(qs)} fake poses, corner noise 0.3 px")
    for j, d, s in zip(DEFAULT_JOINTS, dl, res["sigma"][-3:]):
        print(f"  {j:12s} true {true_d[j]:+.2f}°  found {d:+.2f}° ± {s:.2f}°")
    Rn = rod(res["x"][:3])
    C_true, C_new = -rod(cam_true[:3]).T @ cam_true[3:], -Rn.T @ res["x"][3:6]
    print(f"  camera position error {np.linalg.norm(C_true - C_new):.2f} mm; "
          f"average error before {np.mean([b[1] for b in res['before']]):.1f} mm → after "
          f"{np.mean([a[1] for a in res['after']]):.2f} mm")
    ok = all(abs(d - true_d[j]) < max(0.5, 3 * s) for j, d, s in zip(DEFAULT_JOINTS, dl, res["sigma"][-3:]))
    print("selftest", "PASSED" if ok else "FAILED")
    _ = cv2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("marker", help="printable PDF of the claw marker")
    m.add_argument("--paper", default="letter")
    m.add_argument("--out")
    m.add_argument("--marker-mm", type=float)
    s = sub.add_parser("see", help="live view: is the claw marker seen?")
    s.add_argument("--source")
    s.add_argument("--marker-mm", type=float)
    r = sub.add_parser("record", help="the arm visits a grid; photos of the claw marker")
    r.add_argument("--robot", help="serial port or 'auto' (omit = dry run)")
    r.add_argument("--source")
    r.add_argument("--marker-mm", type=float, help="black square side as printed (default config/vision.yaml)")
    r.add_argument("--x", type=float, nargs="+", default=[150.0, 185.0, 215.0], help="grid X (mm)")
    r.add_argument("--y", type=float, nargs="+", default=[-90.0, -45.0, 0.0, 45.0, 90.0], help="grid Y (mm)")
    r.add_argument("--z", type=float, nargs="+", default=[40.0, 100.0], help="claw tip heights (mm)")
    r.add_argument("--rolls", type=float, nargs="+", default=[-40.0, 0.0, 40.0], help="wrist rolls, cycled (deg)")
    r.add_argument("--tilts", type=float, nargs="+", default=[0.0, -12.0, 12.0], help="extra wrist tilts, cycled")
    r.add_argument("--quick", action="store_true", help="6 poses: to check a calibration")
    r.add_argument("--settle", type=float, default=1.5, help="seconds still before the photos")
    r.add_argument("--frames", type=int, default=5, help="photos per pose (corners averaged)")
    r.add_argument("--max-speed", type=float, default=12.0)
    r.add_argument("--max-torque", type=float, default=7.0)
    r.add_argument("--out")
    f = sub.add_parser("fit", help="compute (and with --apply write) the adjustments")
    f.add_argument("dataset")
    f.add_argument("--joints", nargs="*", default=list(DEFAULT_JOINTS), choices=ARM_JOINTS)
    f.add_argument("--fix-camera", action="store_true", help="keep config/workspace.yaml, fit only the joints")
    f.add_argument("--marker-mm", type=float, help="override the size saved with the dataset")
    f.add_argument("--apply", action="store_true")
    sub.add_parser("selftest", help="check the fit on fake data (no camera, no arm)")
    args = ap.parse_args()
    cfg = load_vision_config()
    {"marker": cmd_marker, "see": cmd_see, "record": cmd_record, "fit": cmd_fit, "selftest": cmd_selftest}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
