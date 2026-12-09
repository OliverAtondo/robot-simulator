"""Workspace calibration: camera pose in the ROBOT frame + pixel → mm on the table.

    .venv/bin/python scripts/calibrate_workspace.py markers --paper letter  # 1. printable markers
    .venv/bin/python scripts/calibrate_workspace.py survey                  # 2. once (markers taped)
    .venv/bin/python scripts/calibrate_workspace.py locate                  # 3. on every start
    .venv/bin/python scripts/calibrate_workspace.py plates                  # NO printer: a plate + the base
    .venv/bin/python scripts/calibrate_workspace.py board --guess UL VL UR VR  # ChArUco flat on the table + base

Needs config/camera.yaml (calibrate_intrinsics.py) first. Writes config/workspace.yaml.

  survey: the BASE marker (taped at markers.base.center_mm, printed top edge facing +X) fixes
          the robot frame; the camera then measures where the TABLE markers are (no tape
          measure) and the camera pose, in one least-squares fit. Redo it if you move markers.
  locate: finds the camera again from whatever surveyed markers it sees and reports how far it
          moved since the last time (a bumped tripod is corrected, not silently wrong).
Keep the arm and your hands off the markers while it runs (a few seconds).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.paths import ROOT  # noqa: E402
from arm_ai.vision import fit_for_screen, load_vision_config  # noqa: E402
from arm_ai.vision.charuco import load_camera_yaml  # noqa: E402
from arm_ai.vision.pdf import PAPERS_MM, PdfPage  # noqa: E402
from arm_ai.vision.workspace import (GridOverlay, MarkerLayout, Workspace, detect_markers, locate,  # noqa: E402
                                     survey)


def cmd_markers(cfg, args):
    import cv2

    L = MarkerLayout.from_cfg(cfg)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, L.dictionary))
    W, H = PAPERS_MM[args.paper]
    page = PdfPage(W, H)
    items = [(L.base_id, L.base_size, "BASE")] + [(i, L.table_size, "MESA") for i in L.table_ids]
    if L.gripper_id is not None:
        items.append((L.gripper_id, L.gripper_size, "GARRA"))
    quiet = 8.0                                     # white border ArUco needs around it
    x, y, row_h = 10.0, 12.0, 0.0
    for mid, size, role in items:
        cell = size + 2 * quiet
        if x + cell > W - 10:
            x, y, row_h = 10.0, y + row_h + 14, 0.0
        img = cv2.aruco.generateImageMarker(d, int(mid), 600)
        page.rect(x, y, cell, cell, 0.2)            # cut line
        page.image(img, x + quiet, y + quiet, size, size)
        page.line(x + cell / 2, y + 1.5, x + cell / 2, y + quiet - 1.5, 0.4)   # "this edge = top"
        page.text(x, y + cell + 4.5, f"{role} id {mid}, {size:g} mm. el lado de la rayita = ARRIBA", 7)
        if role == "BASE":
            cx, cy = L.base_center
            page.text(x, y + cell + 8.5, f"centro en X={cx:g}, Y={cy:g} mm del eje; arriba hacia +X (frente)", 7)
        x += cell + 8
        row_h = max(row_h, cell)
    page.ruler(10, H - 14, 100)
    out = Path(args.out or ROOT / "print" / f"markers_{args.paper}.pdf")
    page.save(out)
    bx, by = L.base_center
    print(f"{out}\nPrint at 100 %. MEASURE each black square and fix the size_mm values in config/vision.yaml.\n"
          f"BASE id {L.base_id}: tape it FLAT on the table with its center at X={bx:g}, Y={by:g} mm from the\n"
          f"  base_yaw axis ({abs(by):g} mm to the robot's {'right' if by < 0 else 'left'}), its top edge "
          f"(the side with the tick) pointing FORWARD (+X), square with the arm's forward direction.\n"
          f"TABLE ids {L.table_ids}: flat, spread near the corners of what the camera sees, away from where the\n"
          "  arm and objects go. Their positions are measured by `survey`, no ruler needed.\n"
          f"GRIPPER id {L.gripper_id}: for part 3 (on the claw).")


def grab(src, n: int, pause: float, detector) -> tuple[list[dict], np.ndarray]:
    frames, img = [], None
    for k in range(n):
        img, _ = src.snapshot()
        frames.append(detect_markers(img, detector))
        print(f"  frame {k + 1}/{n}: markers {sorted(frames[-1])}")
        time.sleep(pause)
    return frames, img


def report(ws: Workspace, L: MarkerLayout):
    C = ws.camera_position()
    tilt = np.degrees(np.arccos(abs(ws.R[2, 2])))
    print(f"camera at X {C[0]:.1f}  Y {C[1]:.1f}  Z {C[2]:.1f} mm (height above the table), tilt {tilt:.1f}° "
          f"from straight down; {ws.mm_per_px():.2f} mm/px near X=150")
    print(f"reprojection RMS {ws.rms_px:.3f} px")
    for mid, m in sorted(ws.markers.items()):
        print(f"  id {mid:3d} {m['role']:5s} center ({m['center_mm'][0]:7.1f}, {m['center_mm'][1]:7.1f}) mm  "
              f"yaw {m['yaw_deg']:6.1f}°" + (f"  reproj {m['reproj_px']:.2f} px" if 'reproj_px' in m else ""))


def show(ws: Workspace, img, L: MarkerLayout, title: str, save_to: Path, view: bool):
    import cv2

    out = img.copy()
    GridOverlay(ws).draw(out)
    for mid, P in ws.marker_points(L).items():
        uv = ws.robot_to_pixel(P)
        cv2.polylines(out, [np.round(uv).astype(np.int32)], True, (255, 0, 255), 2)
        cv2.putText(out, str(mid), tuple(np.round(uv[0]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)
    cv2.imwrite(str(save_to), out)
    print(f"check image: {save_to.relative_to(ROOT) if save_to.is_relative_to(ROOT) else save_to}"
          " (magenta = where the markers SHOULD be; they must sit exactly on the printed ones)")
    if view:
        cv2.imshow(title, fit_for_screen(out)[0])
        print("any key closes the window")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def cmd_survey(cfg, args):
    from arm_ai.vision.sources import open_source

    L = MarkerLayout.from_cfg(cfg)
    K, dist, size = load_camera_yaml(cfg["camera_file"])
    src = open_source(args.source or cfg["source"])
    try:
        frames, img = grab(src, args.frames, 0.2, L.detector())
    finally:
        src.close()
    if (img.shape[1], img.shape[0]) != tuple(size):
        sys.exit(f"image is {img.shape[1]}x{img.shape[0]} but the lens was calibrated at {size[0]}x{size[1]}")
    missing = [i for i in L.table_ids if not any(i in f for f in frames)]
    if missing:
        print(f"WARNING: table markers not seen: {missing} (they will not be used)")
    ws = survey(frames, K, dist, size, L)
    ws.meta = {"source": src.name, "frames": args.frames}
    report(ws, L)
    if ws.rms_px > 1.0:
        print("WARNING: RMS > 1 px: a marker is not flat, its size_mm is wrong, or the lens calibration is off.")
    out = Path(cfg["workspace_file"])
    ws.save(out)
    print(f"saved {out.relative_to(ROOT)}")
    show(ws, img, L, "survey", ROOT / "snapshots" / "workspace_survey.jpg", not args.no_view)


def cmd_locate(cfg, args):
    from arm_ai.vision.sources import open_source

    L = MarkerLayout.from_cfg(cfg)
    if not Path(cfg["workspace_file"]).exists():
        sys.exit("no config/workspace.yaml yet: run `calibrate_workspace.py survey` first")
    ws = Workspace.load(cfg["workspace_file"], cfg["camera_file"])
    src = open_source(args.source or cfg["source"])
    try:
        frames, img = grab(src, args.frames, 0.1, L.detector())
    finally:
        src.close()
    from arm_ai.vision.workspace import _average_detections

    found = _average_detections(frames)
    info = locate(found, ws, L, min_markers=args.min_markers)
    print(f"markers used {info['markers']}   RMS {info['rms_px']:.3f} px   camera moved {info['moved_mm']:.1f} mm, "
          f"rotated {info['rotated_deg']:.2f}° since the saved pose")
    bad = {k: round(v, 2) for k, v in info["per_marker_px"].items() if v > 2.0}
    if bad:
        print(f"WARNING: markers off by > 2 px: {bad}. Was one moved? Then run `survey` again.")
    if info["moved_mm"] > args.max_move:
        print(f"NOTE: the camera moved more than {args.max_move} mm: the new pose is used from now on.")
    if info["rms_px"] > 2.0 and not args.force:
        sys.exit("RMS > 2 px: not saved (use --force to save anyway, or run `survey`).")
    ws.meta.update({"located": time.strftime("%Y-%m-%d %H:%M:%S"), "moved_mm": round(info["moved_mm"], 2)})
    ws.save(cfg["workspace_file"])
    print(f"saved {Path(cfg['workspace_file']).relative_to(ROOT)}")
    report(ws, L)
    if args.view:
        show(ws, img, L, "locate", ROOT / "snapshots" / "workspace_locate.jpg", True)


def cmd_plates(cfg, args):
    """No printed markers: the plate at several spots + two clicks on the base's top corners."""
    import cv2

    from arm_ai.vision.plates import detect_plate, fit_rim_plane, robot_frame
    from arm_ai.vision.sources import open_source

    pc = dict(cfg.get("plates_calibration") or {})
    for k, v in (("plate_rim_height_mm", args.plate_height), ("plate_diameter_mm", args.plate_diameter),
                 ("base_square_mm", args.base_size)):
        if v is not None:
            pc[k] = v
    missing = [k for k in ("plate_rim_height_mm",) if pc.get(k) is None]
    if missing:
        sys.exit("Falta medir (en mm) la altura del borde del plato sobre la mesa: ponla en "
                 "config/vision.yaml (plates_calibration.plate_rim_height_mm) o usa --plate-height.")
    R = pc["plate_diameter_mm"] / 2
    K, dist, size = load_camera_yaml(cfg["camera_file"])
    src = open_source(args.source or cfg["source"])
    views, front, last_img = [], None, None
    msg, msg_t = "", 0.0
    print("PASO 1: pon el plato en un lugar y presiona ESPACIO. Repite en 5-6 lugares repartidos\n"
          "  (centro, cerca de cada esquina de la imagen). Si el plato está JUSTO ENFRENTE del brazo,\n"
          "  presiona F en vez de ESPACIO. ENTER = siguiente paso, Q = salir.")
    try:
        while True:
            frame = src.read()
            sc = frame.shape[1] / size[0]
            view = frame.copy()
            for i, v in enumerate(views):
                c = tuple(np.round(v.center * sc).astype(int))
                cv2.circle(view, c, int(v.radius_px * sc), (0, 200, 0) if i != front else (0, 0, 255), 2)
                cv2.putText(view, str(i + 1) + (" frente" if i == front else ""), c, cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 0), 2)
            n = len(views)
            lines = [f"lugares: {n}/{pc.get('min_spots', 5)}   ESPACIO guardar  F = este está enfrente  "
                     "ENTER seguir  Q salir"]
            if time.time() - msg_t < 3:
                lines.append(msg)
            for i, t in enumerate(lines):
                cv2.putText(view, t, (15, 35 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
                cv2.putText(view, t, (15, 35 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow("plates", fit_for_screen(view)[0])
            k = cv2.waitKey(1) & 0xFF
            if k in (ord(" "), ord("f")):
                img, _ = src.snapshot()
                v = detect_plate(img)
                if v is None:
                    msg = "no encuentro el plato: que se vea completo y sin nada encima"
                elif any(np.linalg.norm(v.center - u.center) < 1.5 * v.radius_px for u in views):
                    msg = "muy cerca de un lugar anterior: muévelo más lejos"
                else:
                    views.append(v)
                    last_img = img
                    if k == ord("f"):
                        front = len(views) - 1
                    msg = f"lugar {len(views)} guardado (borde ajustado a {v.rms_px:.2f} px)"
                msg_t = time.time()
                print(" ", msg)
            elif k in (10, 13):
                if len(views) >= pc.get("min_spots", 5):
                    break
                msg, msg_t = f"faltan lugares: {len(views)}/{pc.get('min_spots', 5)}", time.time()
            elif k == ord("q"):
                return
        # ---- step 2: base corners
        img, _ = src.snapshot()
    finally:
        src.close()
    clicks = []
    disp, s = fit_for_screen(img)
    names = ["IZQUIERDA", "DERECHA"]
    print("PASO 2: haz clic en las dos esquinas de la base blanca del robot que TOCAN LA MESA, del lado\n"
          "  que mira hacia los platos (las esquinas de más afuera): primero la izquierda, luego la derecha.\n"
          "  La lupa de la esquina ayuda; el clic se ajusta solo a la esquina exacta.")
    cur = [None]

    def on_mouse(event, x, y, flags, param):
        cur[0] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
            clicks.append(np.array([x, y], float) / s)

    cv2.namedWindow("base")
    cv2.setMouseCallback("base", on_mouse)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    while len(clicks) < 2:
        show = disp.copy()
        for c in clicks:
            cv2.drawMarker(show, tuple(np.round(c * s).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        t = f"clic: esquina {names[len(clicks)]} de la base, donde toca la mesa (lado de los platos)"
        cv2.putText(show, t, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(show, t, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if cur[0] is not None:                        # 4x magnifier next to the cursor
            u, v = int(cur[0][0] / s), int(cur[0][1] / s)
            patch = img[max(v - 30, 0):v + 30, max(u - 30, 0):u + 30]
            if patch.size:
                z = cv2.resize(patch, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
                cv2.drawMarker(z, (z.shape[1] // 2, z.shape[0] // 2), (0, 0, 255), cv2.MARKER_CROSS, 20, 1)
                h0 = min(z.shape[0], show.shape[0] - 10)
                w0 = min(z.shape[1], show.shape[1] - 10)
                show[10:10 + h0, show.shape[1] - 10 - w0:show.shape[1] - 10] = z[:h0, :w0]
        cv2.imshow("base", show)
        if cv2.waitKey(20) & 0xFF == ord("q"):
            return
    cv2.destroyAllWindows()
    refined = []
    for c in clicks:                                   # snap to the real corner (sub-pixel)
        p = cv2.cornerSubPix(gray, np.array([[c]], np.float32), (6, 6), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))[0, 0]
        refined.append(p if np.linalg.norm(p - c) < 6 else c)
    # ---- solve
    plane = fit_rim_plane(K, dist, views, R)
    ws, info = robot_frame(K, dist, plane, pc["plate_rim_height_mm"], refined[0], refined[1],
                           pc["base_square_mm"], size)
    ws.meta = {"method": "plates", "plate": pc, "spots": len(views), "rim_fit_mm": round(plane.rms_mm, 3),
               "rim_fit_per_spot_mm": [round(float(e), 3) for e in plane.per_plate_mm],
               "base_edge_measured_mm": round(info["base_edge_mm"], 1), "source": src.name}
    C = ws.camera_position()
    print(f"\nRESULTADO\n  cámara a {C[2]:.0f} mm sobre la mesa, inclinada {np.degrees(np.arccos(abs(ws.R[2, 2]))):.1f}°; "
          f"{ws.mm_per_px():.2f} mm por píxel")
    print(f"  qué tan redondos quedan los bordes del plato: {plane.rms_mm:.2f} mm (bien: < 0.5)")
    print("  por lugar: " + "  ".join(f"{i + 1}: {e:.2f}" for i, e in enumerate(plane.per_plate_mm)) + " mm")
    print(f"  el lado de la base mide {info['base_edge_mm']:.1f} mm (debe dar {pc['base_square_mm']:g})")
    for i, p in enumerate(info["plates_robot_mm"]):
        tag = "  ← enfrente" if i == front else ""
        print(f"  plato {i + 1}: X {p[0]:7.1f}  Y {p[1]:7.1f} mm{tag}")
    if abs(info["base_edge_mm"] - pc["base_square_mm"]) > 3:
        print("  AVISO: el lado de la base no da su medida: revisa los clics (esquinas que tocan la mesa).")
    if plane.rms_mm > 0.5:
        print("  AVISO: los bordes no quedan redondos: ¿la cámara se movió o el diámetro no es correcto?")
    if front is not None:
        p = info["plates_robot_mm"][front]
        ang = np.degrees(np.arctan2(p[1], p[0]))
        print(f"  el plato 'enfrente' quedó a {ang:+.1f}° del frente según la base"
              + ("  (AVISO: más de 3°: la base o el plato no están alineados)" if abs(ang) > 3 else ""))
    out = Path(cfg["workspace_file"])
    ws.save(out)
    print(f"guardado {out.relative_to(ROOT)}. Revisa con: .venv/bin/python scripts/live_grid.py")
    check = last_img.copy()
    GridOverlay(ws).draw(check)
    for v in views:
        for e in v.edge[::4]:
            cv2.circle(check, tuple(np.round(e).astype(int)), 2, (0, 0, 255), -1)
    for c in refined:
        cv2.drawMarker(check, tuple(np.round(c).astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.imwrite(str(ROOT / "snapshots" / "workspace_plates.jpg"), check)


def find_base_front_corners(img, guess_left, guess_right, band=25):
    """Bottom (table-level) edge of the square base's front face, and its two ends.
    White base on a white table: uses the strongest vertical / horizontal intensity edges
    near the guesses (pixels). Returns (left_px, right_px) as seen in the image."""
    import cv2

    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 1.2)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=5)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=5)
    (xl, yl), (xr, yr) = guess_left, guess_right
    xs = np.arange(int(xl) + 15, int(xr) - 15, 3)
    ys = []
    for x in xs:
        y0 = int(round(yl + (yr - yl) * (x - xl) / (xr - xl)))
        ys.append(y0 - band + np.argmax(np.abs(gy[y0 - band:y0 + band, x])))
    a, b = np.polyfit(xs, ys, 1)
    edges = []
    for x0 in (xl, xr):
        y0 = int(round(a * x0 + b))
        rows = range(max(y0 - 30, 0), y0 - 2, 2)
        edges.append(float(np.median([int(x0) - 15 + np.argmax(np.abs(gx[y, int(x0) - 15:int(x0) + 15])) for y in rows])))
    return np.array([edges[0], a * edges[0] + b]), np.array([edges[1], a * edges[1] + b])


def cmd_base(cfg, args):
    """No markers, camera straight down at a known height: the robot frame from the base's
    two front corners where it touches the table (found automatically near --guess)."""
    import cv2

    from arm_ai.vision.sources import open_source

    K, dist, size = load_camera_yaml(cfg["camera_file"])
    src = open_source(args.source or cfg["source"])
    try:
        img, _ = src.snapshot()
    finally:
        src.close()
    gl, gr = np.array(args.guess[:2], float), np.array(args.guess[2:], float)
    left, right = find_base_front_corners(img, gl, gr) if not args.exact else (gl, gr)
    # camera straight down at the given height: "table" frame T, origin under the camera,
    # x_T = image up, y_T = image left, z_T up
    R_ct = np.array([[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]])
    t_ct = -R_ct @ np.array([0, 0, args.camera_height])
    nadir = Workspace(K, dist, cv2.Rodrigues(R_ct)[0].ravel(), t_ct, size)
    PL, PR = nadir.pixel_to_robot(left[0], left[1], 0.0), nadir.pixel_to_robot(right[0], right[1], 0.0)
    e = PR - PL
    Y = e / np.linalg.norm(e)                  # sign fixed below
    Z = np.array([0.0, 0, 1])
    X = np.cross(Y, Z)
    mid = (PL + PR) / 2
    away = nadir.pixel_to_robot(size[0] / 2, size[1] / 2, 0.0) - mid      # the work area is in front
    if away @ X < 0:
        X, Y = -X, -Y
    O = mid - (args.base_size / 2) * X
    R_tr = np.c_[X, Y, Z]                       # robot axes in the T frame
    R_cr = R_ct @ R_tr
    t_cr = R_ct @ O + t_ct
    ws = Workspace(K, dist, cv2.Rodrigues(R_cr)[0].ravel(), t_cr, size)
    ws.meta = {"method": "base corners + camera straight down", "camera_height_mm": args.camera_height,
               "base_corners_px": [left.round(1).tolist(), right.round(1).tolist()],
               "base_edge_mm": round(float(np.linalg.norm(e)), 1)}
    ws.rms_px = float("nan")
    ws.save(cfg["workspace_file"])
    print(f"base front corners (px): {left.round(1)} {right.round(1)} → edge {np.linalg.norm(e):.1f} mm "
          f"(should be {args.base_size:g})")
    print(f"base center at pixel {ws.robot_to_pixel([[0, 0, 0]])[0].round(0)}, +X (forward) toward "
          f"{ws.robot_to_pixel([[100, 0, 0]])[0].round(0)}; {ws.mm_per_px():.3f} mm/px")
    print(f"saved {Path(cfg['workspace_file']).relative_to(ROOT)}")
    out = img.copy()
    GridOverlay(ws).draw(out)
    for c in (left, right):
        cv2.drawMarker(out, tuple(np.round(c).astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.imwrite(str(ROOT / "snapshots" / "workspace_base.jpg"), out)


def cmd_board(cfg, args):
    """ChArUco board lying FLAT on the table (gives the camera's real height and tilt, nothing
    assumed) + the base's two front corners (give the robot's origin and forward direction)."""
    import cv2

    from arm_ai.vision.charuco import BoardDetector, BoardSpec
    from arm_ai.vision.sources import open_source

    K, dist, size = load_camera_yaml(cfg["camera_file"])
    spec = BoardSpec.from_cfg(cfg, args.square_mm)
    det = BoardDetector(spec)
    src = open_source(args.source or cfg["source"])
    try:
        shots = [src.snapshot()[0] for _ in range(3)]
    finally:
        src.close()
    img = shots[0]
    views = [v for v in (det.detect(s, min_corners=20) for s in shots) if v is not None]
    if not views:
        sys.exit("the ChArUco board is not seen (needs >= 20 corners): flat, whole, well lit")
    v = max(views, key=lambda w: w.n)
    obj = spec.board().getChessboardCorners()[v.ids].astype(np.float64)
    ok, rv, tv = cv2.solvePnP(obj, v.corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
    board_rms = float(np.sqrt(((proj.reshape(-1, 2) - v.corners) ** 2).sum(1).mean()))
    R_cb, t_cb = cv2.Rodrigues(rv)[0], tv.ravel()
    # board frame: z points away from the camera (into the table). T = table frame, z UP, table at z = 0
    R_bT = np.diag([1.0, -1.0, -1.0])
    R_cT = R_cb @ R_bT
    t_cT = R_cb @ (R_bT @ np.array([0, 0, -args.board_thickness])) + t_cb    # board top is thickness above the table
    tableT = Workspace(K, dist, cv2.Rodrigues(R_cT)[0].ravel(), t_cT, size)
    gl, gr = np.array(args.guess[:2], float), np.array(args.guess[2:], float)
    left, right = find_base_front_corners(img, gl, gr) if not args.exact else (gl, gr)
    PL, PR = tableT.pixel_to_robot(left[0], left[1], 0.0), tableT.pixel_to_robot(right[0], right[1], 0.0)
    e = PR - PL
    Y = e / np.linalg.norm(e)
    Z = np.array([0.0, 0, 1])
    X = np.cross(Y, Z)
    mid = (PL + PR) / 2
    board_c = tableT.pixel_to_robot(*v.center(), args.board_thickness)
    if (board_c - mid) @ X < 0:                       # the board lies in front of the robot
        X, Y = -X, -Y
    O = mid - (args.base_size / 2) * X
    R_Tr = np.c_[X, Y, Z]
    R_cr = R_cT @ R_Tr
    t_cr = R_cT @ O + t_cT
    ws = Workspace(K, dist, cv2.Rodrigues(R_cr)[0].ravel(), t_cr, size)
    C = ws.camera_position()
    ws.meta = {"method": "ChArUco board flat on the table + base front corners",
               "board_rms_px": round(board_rms, 3), "board_corners": int(v.n), "board_thickness_mm": args.board_thickness,
               "base_corners_px": [left.round(1).tolist(), right.round(1).tolist()],
               "base_edge_mm": round(float(np.linalg.norm(e)), 1)}
    ws.rms_px = board_rms
    if not args.dry_run:
        ws.save(cfg["workspace_file"])
    tilt = float(np.degrees(np.arccos(abs(ws.R[2, 2]))))
    print(f"board: {v.n} corners, fit {board_rms:.2f} px")
    print(f"camera: {C[2]:.1f} mm above the table, tilted {tilt:.1f}° from straight down, above robot "
          f"X {C[0]:.0f} Y {C[1]:.0f} mm")
    print(f"base front corners (px): {left.round(1)} {right.round(1)} → edge {np.linalg.norm(e):.1f} mm "
          f"(should be {args.base_size:g}: the difference is the error of this calibration)")
    print(f"base center at pixel {ws.robot_to_pixel([[0, 0, 0]])[0].round(0)}, +X (forward) toward "
          f"{ws.robot_to_pixel([[100, 0, 0]])[0].round(0)}; {ws.mm_per_px():.3f} mm/px")
    print("DRY RUN: nothing saved" if args.dry_run else f"saved {Path(cfg['workspace_file']).relative_to(ROOT)}")
    out = img.copy()
    GridOverlay(ws).draw(out)
    for c in (left, right):
        cv2.drawMarker(out, tuple(np.round(c).astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.imwrite(str(ROOT / "snapshots" / "workspace_board.jpg"), out)


def _fit_table(views, obj_all, K, dist):
    """One table plane + each board's place on it, from several board photos (reprojection LM)."""
    import cv2

    from arm_ai.vision.workspace import _lm

    poses = []
    for v in views:
        ok, rv, tv = cv2.solvePnP(obj_all[v.ids], v.corners, K, dist)
        poses.append((cv2.Rodrigues(rv)[0], tv.ravel()))
    R1, t1 = poses[0]
    R_bT = np.diag([1.0, -1.0, -1.0])                 # board frame (z into the table) → table frame (z up)
    R_cT0, t_cT0 = R1 @ R_bT, t1

    def inplane(R_cT, t_cT, R, t):                    # board pose in the table frame → (x, y, yaw)
        Rtb = R_cT.T @ R
        p = R_cT.T @ (t - t_cT)
        return np.array([p[0], p[1], np.arctan2(Rtb[1, 0], Rtb[0, 0])])

    x0 = [cv2.Rodrigues(R_cT0)[0].ravel(), t_cT0]
    for R, t in poses[1:]:
        x0.append(inplane(R_cT0, t_cT0, R, t))
    x0 = np.concatenate(x0)

    def residuals(x):
        R_cT, t_cT = cv2.Rodrigues(x[:3])[0], x[3:6]
        r = []
        for i, v in enumerate(views):
            if i == 0:
                px, py, yaw = 0.0, 0.0, 0.0
            else:
                px, py, yaw = x[6 + 3 * (i - 1): 9 + 3 * (i - 1)]
            Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            P = (Rz @ (R_bT @ obj_all[v.ids].T)).T + [px, py, 0.0]          # board corners on the table plane
            uv, _ = cv2.projectPoints(P, x[:3], t_cT, K, dist)
            r.append((uv.reshape(-1, 2) - v.corners).ravel())
        return np.concatenate(r)

    x, r = _lm(residuals, x0, iters=100)
    rms = float(np.sqrt(np.mean(r.reshape(-1, 2) ** 2) * 2))
    per = []
    rr = r.reshape(-1, 2)
    k = 0
    for v in views:
        n = len(v.ids)
        per.append(float(np.sqrt(np.mean(np.sum(rr[k:k + n] ** 2, axis=1)))))
        k += n
    return {"x": x, "rms": rms, "per_view": np.array(per), "poses": poses}


def cmd_table(cfg, args):
    """The TABLE PLANE from the ChArUco board in several places (one photo per place, taken
    automatically when the board is still). Each photo gives a reliable distance; together they
    give the real tilt (one photo alone gets the tilt wrong by several degrees). The robot's
    origin / forward direction keep the pixels they had in the current workspace.yaml."""
    import cv2

    from arm_ai.vision.charuco import BoardDetector, BoardSpec
    from arm_ai.vision.sources import open_source
    from arm_ai.vision.workspace import _lm

    from arm_ai.vision.uvc import require_logitech

    require_logitech()
    K, dist, size = load_camera_yaml(cfg["camera_file"])
    spec = BoardSpec.from_cfg(cfg, args.square_mm)
    det = BoardDetector(spec)
    obj_all = spec.board().getChessboardCorners().astype(np.float64)
    old = Workspace.load(cfg["workspace_file"], cfg["camera_file"])
    src = open_source(args.source or cfg["source"])
    views, centers, still, last_c = [], [], 0.0, None
    shots_dir = ROOT / "snapshots" / time.strftime("table_%Y%m%d_%H%M%S")
    print(f"Move the board FLAT to {args.views} different places on the table (spread: near, far, left, right).\n"
          "Leave it still ~2 s in each place: the photo is taken by itself. Q = finish early.")
    try:
        while len(views) < args.views:
            img, _ = src.snapshot()
            last_img = img
            v = det.detect(img, min_corners=20)
            view = img.copy()
            msg = f"photos {len(views)}/{args.views}: "
            if v is None:
                msg += "board NOT seen"
                still, last_c = 0.0, None
            else:
                c = v.center()
                moving = last_c is not None and np.linalg.norm(c - last_c) > 3
                still = 0.0 if (last_c is None or moving) else still + 1
                last_c = c
                new_place = all(np.linalg.norm(c - cc) > args.min_move_px for cc in centers)
                for p in v.corners:
                    cv2.circle(view, tuple(np.round(p).astype(int)), 3, (0, 255, 0), -1)
                if not new_place:
                    msg += "move it to a NEW place"
                elif still >= 3:
                    views.append(v)
                    shots_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(shots_dir / f"place_{len(views)}.jpg"), img)
                    centers.append(c)
                    still = 0.0
                    msg += "PHOTO taken"
                    print(f"  photo {len(views)}: {v.n} corners at pixel {c.round(0)}")
                else:
                    msg += "hold still..."
            for cc in centers:
                cv2.drawMarker(view, tuple(np.round(cc).astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 40, 3)
            cv2.putText(view, msg, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
            cv2.putText(view, msg, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            shown, _ = fit_for_screen(view)
            cv2.imshow("table calibration", shown)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        src.close()
        cv2.destroyAllWindows()
    if len(views) < 3:
        sys.exit(f"only {len(views)} photos: need at least 3 places")

    views_all = list(views)
    while True:
        res = _fit_table(views, obj_all, K, dist)
        per = res["per_view"]
        worst = int(np.argmax(per))
        if res["rms"] <= 2.0 or len(views) <= 3:
            break
        print(f"  place {next(i for i, w in enumerate(views_all) if w is views[worst]) + 1} does not agree ({per[worst]:.1f} px; board bent or moved?): left out")
        views = [v for i, v in enumerate(views) if i != worst]
        centers = [c for i, c in enumerate(centers) if i != worst]
    if res["rms"] > 2.0:
        sys.exit(f"the places do not agree (fit {res['rms']:.1f} px): NOT saved. Is the board flat (not bent)? Try again.")
    x, rms, poses = res["x"], res["rms"], res["poses"]
    R_bT = np.diag([1.0, -1.0, -1.0])
    R_cT, t_cT = cv2.Rodrigues(x[:3])[0], x[3:6]
    tableT = Workspace(K, dist, x[:3].copy(), t_cT.copy(), size)
    Z = np.array([0.0, 0, 1])
    if args.base_guess:
        # robot frame from the base: its front edge (two corners at table level), the rotation axis
        # args.axis_from_edge mm behind the edge's midpoint, forward = perpendicular, toward the boards
        gl, gr = np.array(args.base_guess[:2], float), np.array(args.base_guess[2:], float)
        left, right = find_base_front_corners(last_img, gl, gr) if not args.exact else (gl, gr)
        PL, PR = tableT.pixel_to_robot(left[0], left[1], 0.0), tableT.pixel_to_robot(right[0], right[1], 0.0)
        Yd = (PR - PL) / np.linalg.norm(PR - PL)
        X = np.cross(Yd, Z)
        mid = (PL + PR) / 2
        boards = np.mean([tableT.pixel_to_robot(*c, 0.0) for c in centers], axis=0)
        if (boards - mid) @ X < 0:
            X = -X
        O = mid - args.axis_from_edge * X
        print(f"base front corners px {left.round(1)} {right.round(1)}: edge {np.linalg.norm(PR - PL):.1f} mm long; "
              f"axis {args.axis_from_edge:g} mm behind its middle")
    else:
        # the robot keeps the pixels it had: origin and a point 100 mm forward
        o_px = old.robot_to_pixel([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
        O = tableT.pixel_to_robot(o_px[0][0], o_px[0][1], 0.0)
        Xp = tableT.pixel_to_robot(o_px[1][0], o_px[1][1], 0.0)
        X = (Xp - O) / np.linalg.norm(Xp - O)
    Y = np.cross(Z, X)
    R_Tr = np.c_[X, Y, Z]
    R_cr = R_cT @ R_Tr
    t_cr = R_cT @ O + t_cT
    ws = Workspace(K, dist, cv2.Rodrigues(R_cr)[0].ravel(), t_cr, size, old.markers, rms,
                   {**(old.meta or {}), "method": f"table plane from the ChArUco board at {len(views)} places "
                                                  "(robot origin / forward kept from the previous calibration)",
                    "table_views": len(views)})
    single = [float(np.degrees(np.arccos(abs(R[2, 2])))) for R, _ in poses]
    print(f"\nfit over {len(views)} places: {rms:.2f} px; camera {ws.camera_position()[2]:.1f} mm above the table, "
          f"tilt {np.degrees(np.arccos(abs(ws.R[2, 2]))):.2f}° (single photos said {', '.join(f'{s:.1f}' for s in single)}°)")
    if args.dry_run:
        print("DRY RUN: nothing saved")
        return
    bk = ROOT / "config" / "backups" / time.strftime("workspace_before_table_%Y%m%d_%H%M%S.yaml")
    bk.parent.mkdir(parents=True, exist_ok=True)
    bk.write_text(Path(cfg["workspace_file"]).read_text())
    ws.save(cfg["workspace_file"])
    print(f"saved {Path(cfg['workspace_file']).relative_to(ROOT)} (backup {bk.relative_to(ROOT)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("markers", help="printable markers PDF")
    m.add_argument("--paper", default="letter", choices=["letter", "a4", "tabloid", "a3"])
    m.add_argument("--out")
    s = sub.add_parser("survey", help="measure camera pose + table markers (once)")
    s.add_argument("--frames", type=int, default=10)
    s.add_argument("--no-view", action="store_true")
    lo = sub.add_parser("locate", help="re-find the camera pose (every start)")
    lo.add_argument("--frames", type=int, default=5)
    lo.add_argument("--min-markers", type=int, default=2)
    lo.add_argument("--max-move", type=float, default=2.0, help="mm: report a bump above this")
    lo.add_argument("--force", action="store_true")
    lo.add_argument("--view", action="store_true")
    pl = sub.add_parser("plates", help="NO printer: plate at several spots + base corners")
    pl.add_argument("--plate-height", type=float, help="plate top edge height above the table (mm)")
    pl.add_argument("--plate-diameter", type=float)
    pl.add_argument("--base-size", type=float)
    bs = sub.add_parser("base", help="camera straight down at a known height + the base's front corners")
    bs.add_argument("--camera-height", type=float, required=True, help="lens height above the table (mm)")
    bs.add_argument("--guess", type=float, nargs=4, required=True, metavar=("UL", "VL", "UR", "VR"),
                    help="approximate pixels of the base's front corners touching the table (left, right)")
    bs.add_argument("--exact", action="store_true", help="use --guess as is (no edge search)")
    bs.add_argument("--base-size", type=float, default=100.0)
    bd = sub.add_parser("board", help="ChArUco board flat on the table + the base's front corners (best)")
    bd.add_argument("--guess", type=float, nargs=4, required=True, metavar=("UL", "VL", "UR", "VR"),
                    help="approximate pixels of the base's front corners touching the table (left, right)")
    bd.add_argument("--exact", action="store_true", help="use --guess as is (no edge search)")
    bd.add_argument("--base-size", type=float, default=100.0)
    bd.add_argument("--square-mm", type=float, help="measured ChArUco square (default config/vision.yaml)")
    bd.add_argument("--board-thickness", type=float, default=0.0, help="board top above the table (mm)")
    bd.add_argument("--dry-run", action="store_true", help="compute and show, do not save")
    tb = sub.add_parser("table", help="table plane from the board at several places (auto photos)")
    tb.add_argument("--views", type=int, default=5)
    tb.add_argument("--min-move-px", type=float, default=150.0, help="min distance between places (px)")
    tb.add_argument("--square-mm", type=float)
    tb.add_argument("--dry-run", action="store_true")
    tb.add_argument("--base-guess", type=float, nargs=4, metavar=("UL", "VL", "UR", "VR"),
                    help="approx. pixels of the base's FRONT corners at table level: robot frame from the base")
    tb.add_argument("--axis-from-edge", type=float, default=85.0, help="rotation axis behind the front edge (mm)")
    tb.add_argument("--exact", action="store_true", help="use --base-guess as is (no edge search)")
    for p in (s, lo, pl, bs, bd, tb):
        p.add_argument("--source", help="armcam | http://IP:8080 | camera index (default: config/vision.yaml)")
    args = ap.parse_args()
    cfg = load_vision_config()
    {"markers": cmd_markers, "survey": cmd_survey, "locate": cmd_locate, "plates": cmd_plates, "base": cmd_base,
     "board": cmd_board, "table": cmd_table}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
