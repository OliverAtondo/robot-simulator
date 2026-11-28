"""Camera setup for the iPhone (Continuity Camera) and the table markers.

    python scripts/vision_tool.py list          # camera indices (find the iPhone)
    python scripts/vision_tool.py markers       # printable PNGs: ArUco markers + checkerboard
    python scripts/vision_tool.py intrinsics    # calibrate the lens with the checkerboard
    python scripts/vision_tool.py check         # live view: markers, table grid, balls in cm

Order: list → set camera.index in config/pick_place.yaml → markers (print at 100%,
measure the printed square and set markers.size) → intrinsics → tape the markers on the
table at markers.positions → check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2  # noqa: E402

from arm_ai.paths import ROOT  # noqa: E402
from arm_ai.vision import load_task_config, open_camera, read_frame  # noqa: E402
from arm_ai.vision.detectors import make_detector  # noqa: E402
from arm_ai.vision.geometry import CameraModel, MarkerLocalizer  # noqa: E402
from arm_ai.vision.perception import detections_to_table  # noqa: E402

OUT = ROOT / "print"
BOARD = (9, 6)          # inner corners of the checkerboard
SQUARE_MM = 25.0


def cmd_list(cfg, args):
    print("Trying camera indices 0-5 (the iPhone usually is the highest one)...")
    for i in range(6):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, f = cap.read()
            print(f"  {i}: {'%dx%d' % (f.shape[1], f.shape[0]) if ok else 'opens, no frame'}")
            if ok and args.save:
                cv2.imwrite(str(OUT / f"camera_{i}.jpg"), f)
        cap.release()
    print("Set camera.index in config/pick_place.yaml. (--save writes a snapshot of each to print/)")


def cmd_markers(cfg, args):
    OUT.mkdir(exist_ok=True)
    dpi = 300
    mm = dpi / 25.4
    m = cfg["markers"]
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, m.get("dictionary", "DICT_4X4_50")))
    side = int(round(m["size"] * 1000 * mm))
    for mid in m["positions"]:
        img = cv2.aruco.generateImageMarker(d, int(mid), side)
        pad = int(10 * mm)
        page = np.full((side + 2 * pad + int(12 * mm), side + 2 * pad), 255, np.uint8)
        page[pad:pad + side, pad:pad + side] = img
        cv2.putText(page, f"id {mid}  {m['size'] * 1000:.0f} mm  ^ TOP faces away from robot (+X)",
                    (pad, side + pad + int(8 * mm)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
        cv2.imwrite(str(OUT / f"marker_{mid}.png"), page)
    sq = int(SQUARE_MM * mm)
    cols, rows = BOARD[0] + 1, BOARD[1] + 1
    board = np.full((rows * sq + 2 * sq, cols * sq + 2 * sq), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                board[sq + r * sq: sq + (r + 1) * sq, sq + c * sq: sq + (c + 1) * sq] = 0
    cv2.imwrite(str(OUT / "checkerboard.png"), board)
    print(f"Written to {OUT}/ at {dpi} dpi. Print at 100% (no 'fit to page'), then MEASURE:\n"
          f"  marker black square → markers.size in config/pick_place.yaml\n"
          f"  checkerboard square → --square-mm when running `intrinsics` (nominal {SQUARE_MM} mm)")


def cmd_intrinsics(cfg, args):
    c = cfg["camera"]
    cap = open_camera(c["index"], c["width"], c["height"])
    objp = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2) * args.square_mm / 1000
    obj, img, size = [], [], None
    print("Show the checkerboard (glued to something flat) at different angles and distances,\n"
          "covering the whole image. SPACE = capture, ENTER = calibrate (≥ 12 captures), Q = quit")
    while True:
        frame = read_frame(cap, flush=0)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, BOARD, cv2.CALIB_CB_FAST_CHECK)
        view = frame.copy()
        if ok:
            cv2.drawChessboardCorners(view, BOARD, corners, ok)
        cv2.putText(view, f"captures: {len(obj)}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv2.imshow("intrinsics", _fit(view))
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" ") and ok:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            obj.append(objp)
            img.append(corners)
        elif k in (13, 10) and len(obj) >= 12:
            break
        elif k == ord("q"):
            return
    cv2.destroyAllWindows()
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    out = ROOT / c["intrinsics"]
    CameraModel(K, dist).save_intrinsics(out, size, rms)
    print(f"RMS reprojection error {rms:.2f} px (good: < 0.6). Saved {out.relative_to(ROOT)}")


def cmd_check(cfg, args):
    c = cfg["camera"]
    cap = open_camera(c["index"], c["width"], c["height"])
    intr = ROOT / c["intrinsics"]
    cam = CameraModel.from_file(intr) if intr.exists() else CameraModel.approximate(c["width"], c["height"])
    loc = MarkerLocalizer(cfg)
    det = make_detector(cfg)
    print("Q = quit, S = save snapshot to print/")
    while True:
        frame = read_frame(cap, flush=0)
        ok, rms, found = loc.locate(frame, cam)
        view = frame.copy()
        for mid, corners in found.items():
            cv2.polylines(view, [corners.astype(int)], True, (0, 255, 0), 3)
            cv2.putText(view, str(mid), tuple(corners[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        if cam.located:
            _draw_table(view, cam, cfg)
            obs = detections_to_table(det(frame), cam, cfg)
            for b in obs.balls:
                uv = cam.project([[b[0], b[1], cfg["ball"]["diameter"] / 2]])[0].astype(int)
                cv2.circle(view, tuple(uv), 12, (0, 0, 255), 3)
                cv2.putText(view, f"{b[0] * 100:.1f},{b[1] * 100:.1f}cm", (uv[0] + 15, uv[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            cv2.putText(view, f"markers {len(found)}  reproj {rms:.2f}px  cam at "
                        f"{np.round(cam.position() * 100, 1)} cm", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        (255, 255, 0), 3)
        else:
            cv2.putText(view, "markers not found", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.imshow("check", _fit(view))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s"):
            OUT.mkdir(exist_ok=True)
            cv2.imwrite(str(OUT / "check.jpg"), view)


def _draw_table(view, cam, cfg):
    """5 cm grid in the table frame, base axis origin, pick area and plates."""
    for x in np.arange(0.0, 0.36, 0.05):
        p = cam.project([[x, -0.25, 0], [x, 0.25, 0]]).astype(int)
        cv2.line(view, tuple(p[0]), tuple(p[1]), (90, 90, 90), 1)
    for y in np.arange(-0.25, 0.26, 0.05):
        p = cam.project([[0, y, 0], [0.35, y, 0]]).astype(int)
        cv2.line(view, tuple(p[0]), tuple(p[1]), (90, 90, 90), 1)
    o = cam.project([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]]).astype(int)
    cv2.arrowedLine(view, tuple(o[0]), tuple(o[1]), (0, 0, 255), 3)   # +X red
    cv2.arrowedLine(view, tuple(o[0]), tuple(o[2]), (0, 255, 0), 3)   # +Y green
    a = cfg["pick_area"]
    box = cam.project([[a["x"][0], a["y"][0], 0], [a["x"][1], a["y"][0], 0],
                       [a["x"][1], a["y"][1], 0], [a["x"][0], a["y"][1], 0]]).astype(int)
    cv2.polylines(view, [box], True, (0, 200, 255), 2)
    r = cfg["plates"]["diameter"] / 2
    for name, xy in cfg["plates"]["positions"].items():
        t = np.linspace(0, 2 * np.pi, 40)
        ring = cam.project(np.c_[xy[0] + r * np.cos(t), xy[1] + r * np.sin(t), np.zeros_like(t)]).astype(int)
        cv2.polylines(view, [ring], True, (255, 0, 255), 2)


def _fit(img, max_w=1400):
    s = min(1.0, max_w / img.shape[1])
    return cv2.resize(img, None, fx=s, fy=s) if s < 1 else img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["list", "markers", "intrinsics", "check"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--square-mm", type=float, default=SQUARE_MM, help="measured checkerboard square")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    cfg = load_task_config(args.config)
    OUT.mkdir(exist_ok=True)
    {"list": cmd_list, "markers": cmd_markers, "intrinsics": cmd_intrinsics, "check": cmd_check}[args.command](cfg, args)


if __name__ == "__main__":
    main()
