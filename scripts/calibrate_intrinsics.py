"""Lens calibration (intrinsics) with a ChArUco board → config/camera.yaml.

    .venv/bin/python scripts/calibrate_intrinsics.py board --paper letter   # 1. printable PDF
    .venv/bin/python scripts/calibrate_intrinsics.py live                   # 2. guided capture + calibration
    .venv/bin/python scripts/calibrate_intrinsics.py live --auto            #    hands-free: shoots when still
    .venv/bin/python scripts/calibrate_intrinsics.py images snapshots/x     #    or from saved images
    .venv/bin/python scripts/calibrate_intrinsics.py live --screen --auto   # NO printer: board on the
                                                                            # MacBook screen, move the laptop

Why: K (fx, fy, cx, cy) and the distortion turn pixels into rays. Every millimeter the tools
report later depends on them. iOS reports its own K, but without distortion and with a focus
model: the board measures the real lens, as it is focused NOW.

Rules the live mode enforces (and why):
  - the camera keeps the SAME focus as when it looks at the table (ArmCam: Bloquear first):
    refocusing changes fx and the calibration would not apply to the table;
  - sharp images only (a blurred corner is a wrong corner);
  - varied views: the whole image covered (distortion lives at the edges) and the board
    tilted 30-45° in several shots (without tilt fx and the distance cannot be separated);
  - 20-30 views; RMS reprojection error < 0.5 px is good.
Keys (live): SPACE capture, A auto on/off, BACKSPACE drop last, ENTER calibrate, Q quit.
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
from arm_ai.vision.charuco import (BoardDetector, BoardSpec, CaptureSet, board_pdf, calibrate,  # noqa: E402
                                   compare_with_ios, save_camera_yaml)

MIN_VIEWS = 15


def rough_K(ios: dict | None, width: int = 1920, height: int = 1080):
    """(K, width it applies to): the iOS matrix if there is one, else a typical phone/webcam
    field of view. Only used to measure how tilted each view is."""
    if ios and ios.get("available") and "K" in ios:
        return np.array(ios["K"], float), int(ios["image_size"][0])
    f = 0.75 * width
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]]), width


def cmd_board(cfg, args):
    spec = BoardSpec.from_cfg(cfg)
    out = Path(args.out or ROOT / "print" / f"charuco_{args.paper}.pdf")
    board_pdf(spec, out, args.paper)
    w, h = spec.size_mm
    print(f"{out}  ({spec.squares_x}x{spec.squares_y} cuadros de {spec.square_mm:g} mm = {w:g} x {h:g} mm)\n"
          "Imprime al 100 % (Tamaño real, sin 'ajustar a la página'). Mide la regla de 100 mm y un cuadro:\n"
          "si el cuadro no mide exactamente lo indicado, usa --square-mm <medido> al calibrar.\n"
          "Pégalo plano sobre algo rígido (cartón grueso, vidrio): un tablero doblado arruina la calibración.")


def finish(cfg, args, spec, views, source_name, ios, meta):
    if len(views) < MIN_VIEWS:
        print(f"Only {len(views)} usable views (need {MIN_VIEWS}). Nothing saved.")
        return
    cal = calibrate(spec, views)
    K = cal.K
    print(f"\nviews used {cal.used} (dropped {cal.dropped} outliers)   RMS {cal.rms:.3f} px")
    print(f"fx {K[0, 0]:.1f} ± {cal.std['fx']:.1f}   fy {K[1, 1]:.1f} ± {cal.std['fy']:.1f}   "
          f"cx {K[0, 2]:.1f} ± {cal.std['cx']:.1f}   cy {K[1, 2]:.1f} ± {cal.std['cy']:.1f}   (px)")
    print("dist k1 k2 p1 p2 k3:", np.round(cal.dist, 5).tolist())
    worst = np.argsort(cal.per_view_rms)[::-1][:3]
    print("worst views (px):", ", ".join(f"#{i} {cal.per_view_rms[i]:.2f}" for i in worst))
    if cal.rms > 0.5:
        print(f"WARNING: RMS {cal.rms:.2f} px > 0.5. Usual causes: board not flat, blurred shots, "
              f"wrong --square-mm, or focus changed between shots. Consider recapturing.")
    if cal.std["fx"] > 0.005 * K[0, 0]:
        print(f"WARNING: fx is poorly determined (± {cal.std['fx']:.0f} px = ± {100 * cal.std['fx'] / K[0, 0]:.1f} %). "
              "Add views with the board tilted 25-40° in different directions.")
    cmp = compare_with_ios(cal, ios)
    if cmp:
        print(f"vs iOS: fx {cmp['fx_diff_pct']:+.2f} %  fy {cmp['fy_diff_pct']:+.2f} %  "
              f"cx {cmp['cx_diff_px']:+.1f} px  cy {cmp['cy_diff_px']:+.1f} px  "
              "(a few % / px is normal: iOS gives a factory estimate with no distortion)")
        if abs(cmp["fx_diff_pct"]) > 5:
            print("WARNING: fx differs > 5 % from iOS: check --square-mm (print scale) and that focus was locked.")
    out = Path(cfg["camera_file"])
    save_camera_yaml(out, cal, spec, source_name, cmp, meta)
    print(f"saved {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    if cfg.get("_workspace_exists"):
        print("The lens calibration changed: run calibrate_workspace.py survey again.")


def cmd_images(cfg, args):
    import cv2

    spec = BoardSpec.from_cfg(cfg, args.square_mm)
    if args.squares:                              # e.g. views of the screen board (9x6)
        sx, sy = (int(n) for n in args.squares.lower().split("x"))
        spec = BoardSpec(sx, sy, spec.square_mm, spec.square_mm * spec.marker_mm / BoardSpec.from_cfg(cfg).square_mm
                         if args.square_mm else spec.marker_mm, spec.dictionary)
    det = BoardDetector(spec, *rough_K(None))
    cs = CaptureSet(min_sharpness=args.min_sharpness)
    files = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for p in files:
        v = det.detect(cv2.imread(str(p)))
        why = cs.check(v)
        print(f"  {p.name}: {'ok' if why is None else why}" + (f"  ({v.n} corners, sharp {v.sharpness:.2f})" if v else ""))
        if why is None:
            cs.add(v)
    missing = cs.ready(MIN_VIEWS)
    if missing and not args.force:
        sys.exit(f"Not calibrating: {missing} (use --force to calibrate anyway)")
    finish(cfg, args, spec, cs.views, f"images {args.folder}", None, {"folder": str(args.folder)})


# Physical width (mm) of the active area of built-in displays: model identifier → mm.
SCREEN_WIDTH_MM = {"Mac14,2": 290.2, "Mac15,12": 290.2, "Mac16,12": 290.2,      # 13.6" Air 2560 px @ 224 ppi
                   "Mac14,15": 326.6, "Mac15,13": 326.6, "Mac16,13": 326.6}     # 15.3" Air 2880 px @ 224 ppi


class ScreenBoard:
    """The ChArUco board drawn full screen on this computer, at a known physical size.

    A screen is perfectly flat and lights itself, so it is a good target when there is no
    printer. The board fills the window, whose width is the whole physical screen width,
    so one image pixel = screen_width_mm / window_width mm whatever the macOS scaling is."""

    NAME = "board (Q quits)"

    def __init__(self, cfg_spec: BoardSpec, width_mm: float, squares: tuple[int, int] = (9, 6)):
        import cv2

        cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(self.NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        w = h = 0
        for _ in range(60):                       # wait for the fullscreen animation
            cv2.imshow(self.NAME, np.full((400, 600), 255, np.uint8))
            cv2.waitKey(50)
            _x, _y, w, h = cv2.getWindowImageRect(self.NAME)
            if w > 900:
                break
        self.w, self.h = w, h
        # Fewer, bigger squares than the printed board: a laptop screen is small and the camera
        # is ~70 cm away, so the marker cells must stay >= ~5 px in the image.
        sx, sy = squares
        sq = int(min(0.97 * w / sx, 0.80 * h / sy))
        mm_per_px = width_mm / w
        ratio = cfg_spec.marker_mm / cfg_spec.square_mm
        self.spec = BoardSpec(sx, sy, sq * mm_per_px, ratio * sq * mm_per_px, cfg_spec.dictionary)
        board = self.spec.board().generateImage((sx * sq, sy * sq), marginSize=0)
        self.canvas = np.full((h, w), 255, np.uint8)
        self.x0, self.y0 = (w - sx * sq) // 2, int(0.02 * h)
        self.canvas[self.y0:self.y0 + sy * sq, self.x0:self.x0 + sx * sq] = board
        self.text_y = self.y0 + sy * sq

    def show(self, lines):
        import cv2

        img = cv2.cvtColor(self.canvas, cv2.COLOR_GRAY2BGR)
        fs = max(0.6, self.h / 1100)
        for i, t in enumerate(lines):
            cv2.putText(img, t, (self.x0, self.text_y + int((i + 1) * 34 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (0, 0, 0), 2, cv2.LINE_AA)
        cv2.imshow(self.NAME, img)


def cmd_live(cfg, args):
    import cv2

    from arm_ai.vision.sources import open_source

    spec = BoardSpec.from_cfg(cfg, args.square_mm)
    screen = None
    if args.screen:
        import subprocess

        model = subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True).stdout.strip()
        width = args.screen_width_mm or SCREEN_WIDTH_MM.get(model)
        if not width:
            sys.exit(f"unknown screen width for {model}: pass --screen-width-mm (measure the lit area)")
        sx, sy = (int(n) for n in args.screen_squares.lower().split("x"))
        screen = ScreenBoard(BoardSpec.from_cfg(cfg), width, (sx, sy))
        spec = screen.spec
        if args.square_mm:                       # measured with a ruler on the screen: trust it
            spec = BoardSpec(spec.squares_x, spec.squares_y, args.square_mm,
                             args.square_mm * spec.marker_mm / spec.square_mm, spec.dictionary)
        print(f"board on screen: square {spec.square_mm:.2f} mm, board {spec.size_mm[0]:.1f} x "
              f"{spec.size_mm[1]:.1f} mm. CHECK one square with a ruler; if it differs, quit (Q) and run "
              f"again with --square-mm <measured>. Screen brightness to the max.")
    cs = CaptureSet(min_sharpness=args.min_sharpness)
    src = open_source(args.source or cfg["source"])
    print(f"source: {src.name}")
    if src.can_lock:
        if src.lock_state() != "locked":
            # Focus must stay where the table is. The camera points at the table, so locking now
            # (with the board lying on it, or nothing) freezes the right focus.
            print("La cámara NO estaba bloqueada: la bloqueo ahora (enfocada en la mesa).")
            time.sleep(1.0)                      # let autofocus settle on the table
            src.lock()
        print(f"camera: {src.lock_state()}")
    else:
        print("NOTE: a webcam usually refocuses by itself; if yours has autofocus, the calibration "
              "is only valid while the focus does not change.")
    ios = src.ios_intrinsics()
    det = BoardDetector(spec, *rough_K(ios))
    keep = Path(args.save_images or ROOT / "snapshots" / time.strftime("intrinsics_%Y%m%d_%H%M%S"))
    keep.mkdir(parents=True, exist_ok=True)
    auto = args.auto
    still_since, last_center = None, None
    msg, msg_t = "", 0.0
    meta = {"lens_position": None, "lock": None}
    print(__doc__.split("Keys (live): ")[1])
    try:
        while True:
            frame = src.read()
            v = det.detect(frame, min_corners=6)
            view = frame.copy()
            if v is not None:
                for c in v.corners:
                    cv2.circle(view, tuple(np.round(c).astype(int)), 3, (0, 255, 0), -1)
            sx = frame.shape[1] / (cs.views[0].image_size[0] if cs.views else 1920)
            for u in cs.views:                       # coverage so far (small blue dots)
                for c in u.corners[::3]:
                    cv2.circle(view, tuple(np.round(c * sx).astype(int)), 2, (255, 120, 0), -1)
            # stillness for auto mode (preview frames)
            now = time.time()
            if v is not None and v.n >= cs.min_corners:
                c = v.center()
                if last_center is not None and np.linalg.norm(c - last_center) < 2.0:
                    still_since = still_since or now
                else:
                    still_since = None
                last_center = c
            else:
                still_since, last_center = None, None
            want = False
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                want = True
            elif auto and still_since and now - still_since > 0.8:
                want, still_since = True, None
            if want:
                img, m = src.snapshot()
                fv = det.detect(img)
                why = cs.check(fv)
                if why is None and src.can_lock and m.get("x-lock", "locked") != "locked":
                    why = "la cámara se desbloqueó (toca Bloquear en la app)"
                if why is None:
                    cs.add(fv)
                    cv2.imwrite(str(keep / f"view_{len(cs.views):03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
                    meta = {"lens_position": m.get("x-lens-position"), "lock": m.get("x-lock")}
                    msg = f"OK #{len(cs.views)} ({fv.n} esquinas, nitidez {fv.sharpness:.2f}, inclinación {cs.tilt_of(fv):.0f}°)"
                else:
                    msg = f"rechazada: {why}"
                msg_t = now
                print(" ", msg)
            elif key == ord("a"):
                auto = not auto
            elif key == 8 and cs.views:              # backspace
                cs.views.pop()
                msg, msg_t = f"quitada, quedan {len(cs.views)}", now
            elif key in (10, 13):
                missing = None if args.force else cs.ready(MIN_VIEWS)
                if missing is None:
                    break
                msg, msg_t = missing, now
            elif key == ord("q"):
                print("quit, nothing saved")
                return
            size = cs.views[0].image_size if cs.views else (frame.shape[1], frame.shape[0])
            lines = [f"fotos {len(cs.views)} (inclinadas {cs.n_tilted()}/{cs.tilted_needed(MIN_VIEWS)})  |  "
                     f"{'AUTO' if auto else 'manual'} (A)  |  nitidez min {cs.sharpness_limit():.2f}"
                     + (f"  ahora {v.sharpness:.2f}, inclinación {cs.tilt_of(v):.0f}°" if v else ""),
                     cs.advice(size)]
            if now - msg_t < 2.5:
                lines.append(msg)
            if screen is not None:               # the screen IS the target: status under the board
                seen = f"la camara ve {v.n} esquinas" if v else "la camara NO ve el tablero"
                screen.show([seen + "   |   " + lines[0]] + lines[1:]
                            + ["ESPACIO foto  A auto  BORRAR quita  ENTER calibra  Q sale"])
            else:
                for i, t in enumerate(lines):
                    cv2.putText(view, t, (20, 40 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
                    cv2.putText(view, t, (20, 40 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                cv2.imshow("calibrate_intrinsics", fit_for_screen(view)[0])
        cv2.destroyAllWindows()
    finally:
        src.close()
    meta["images"] = str(keep.relative_to(ROOT) if keep.is_relative_to(ROOT) else keep)
    finish(cfg, args, spec, cs.views, src.name, ios, meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("board", help="write the printable ChArUco PDF")
    b.add_argument("--paper", default="letter", choices=["letter", "a4", "tabloid", "a3"])
    b.add_argument("--out")
    for name in ("live", "images"):
        p = sub.add_parser(name)
        if name == "images":
            p.add_argument("folder")
            p.add_argument("--squares", help="board squares if not the printed one, e.g. 9x6 (screen board)")
        else:
            p.add_argument("--source", help="armcam | http://IP:8080 | camera index (default: config/vision.yaml)")
            p.add_argument("--auto", action="store_true", help="capture automatically when the board is still")
            p.add_argument("--save-images", help="where accepted views are kept (default snapshots/intrinsics_<date>)")
            p.add_argument("--screen", action="store_true",
                           help="no printer: show the board full screen on this computer and move the computer")
            p.add_argument("--screen-width-mm", type=float, help="width of the lit screen area (unknown models)")
            p.add_argument("--screen-squares", default="9x6", help="board squares on screen (default 9x6)")
        p.add_argument("--square-mm", type=float, help="square size MEASURED on your print (mm)")
        p.add_argument("--min-sharpness", type=float, default=0.15)
        p.add_argument("--force", action="store_true", help="calibrate even without enough tilted views")
    args = ap.parse_args()
    cfg = load_vision_config()
    cfg["_workspace_exists"] = Path(cfg["workspace_file"]).exists()
    if args.cmd == "live" and not getattr(args, "screen", False) and str(getattr(args, "source", None) or cfg["source"]).isdigit():
        from arm_ai.vision.uvc import require_logitech

        require_logitech()
    {"board": cmd_board, "live": cmd_live, "images": cmd_images}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
