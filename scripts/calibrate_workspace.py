"""Workspace calibration: camera pose in the ROBOT frame + pixel → mm on the table.

    .venv/bin/python scripts/calibrate_workspace.py markers --paper letter  # 1. printable markers
    .venv/bin/python scripts/calibrate_workspace.py survey                  # 2. once (markers taped)
    .venv/bin/python scripts/calibrate_workspace.py locate                  # 3. on every start
    .venv/bin/python scripts/calibrate_workspace.py plates                  # NO printer: a plate + the base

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
    for p in (s, lo, pl):
        p.add_argument("--source", help="armcam | http://IP:8080 | camera index (default: config/vision.yaml)")
    args = ap.parse_args()
    cfg = load_vision_config()
    {"markers": cmd_markers, "survey": cmd_survey, "locate": cmd_locate, "plates": cmd_plates}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
