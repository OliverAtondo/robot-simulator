"""Live video with the virtual table grid (1 cm thin, 5 cm thick) to check the calibration by eye.

    .venv/bin/python scripts/live_grid.py                 # grid on the table (z = 0)
    .venv/bin/python scripts/live_grid.py --height 40     # grid 40 mm above the table (object tops)
    .venv/bin/python scripts/live_grid.py --track         # re-locate the camera every 2 s

How to check: lay a ruler on the table: its cm marks must follow the thin lines; the thick
lines are every 5 cm, labels every 10 cm in the ROBOT frame (X forward, Y left, mm).
Mouse: the readout shows the point under the cursor; CLICK prints it with pixel_to_robot()
(at z = 0 and at z = --height). Keys: G grid on/off, + / - grid height ±5 mm, S save, Q quit.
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
from arm_ai.vision.workspace import GridOverlay, MarkerLayout, Workspace, detect_markers, locate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="armcam | http://IP:8080 | camera index (default: config/vision.yaml)")
    ap.add_argument("--height", type=float, default=0.0, help="grid height above the table (mm)")
    ap.add_argument("--track", action="store_true", help="re-locate the camera from the markers every 2 s")
    ap.add_argument("--nadir", type=float, metavar="HEIGHT_MM",
                    help="APPROXIMATE grid before the workspace calibration: camera assumed straight down at "
                         "this height, image up = +X, origin = the point under the camera (not the arm)")
    args = ap.parse_args()

    import cv2

    from arm_ai.vision.sources import open_source

    cfg = load_vision_config()
    if args.nadir:
        import cv2

        from arm_ai.vision.charuco import load_camera_yaml

        K, dist, size = load_camera_yaml(cfg["camera_file"])
        R = np.array([[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]])     # x_img = -Y, y_img = -X, z = down
        ws = Workspace(K, dist, cv2.Rodrigues(R)[0].ravel(), -R @ np.array([0, 0, args.nadir]), size)
        print(f"APPROXIMATE grid: origin = point under the camera, camera assumed straight down at {args.nadir:g} mm")
    else:
        ws = Workspace.load(cfg["workspace_file"], cfg["camera_file"])
    L = MarkerLayout.from_cfg(cfg)
    det = L.detector()
    src = open_source(args.source or cfg["source"])
    z = args.height
    grid = GridOverlay(ws, z=z)
    show_grid = True
    mouse = {"uv": None, "click": None}
    disp_scale = [1.0]
    frame_scale = [1.0]

    def on_mouse(event, x, y, flags, param):
        # window pixel → calibrated (full resolution) pixel
        uv = np.array([x, y], float) / disp_scale[0] / frame_scale[0]
        mouse["uv"] = uv
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse["click"] = uv

    cv2.namedWindow("live_grid")
    cv2.setMouseCallback("live_grid", on_mouse)
    last_track, track_msg = 0.0, ""
    try:
        while True:
            frame = src.read()
            frame_scale[0] = frame.shape[1] / ws.image_size[0]      # e.g. 1280 stream vs 1920 calib
            if args.track and time.time() - last_track > 2.0:
                last_track = time.time()
                try:
                    img, _ = src.snapshot()
                    info = locate(detect_markers(img, det), ws, L, min_markers=2)
                    grid = GridOverlay(ws, z=z)
                    track_msg = f"tracking: RMS {info['rms_px']:.2f}px, moved {info['moved_mm']:.1f}mm"
                except Exception as e:
                    track_msg = f"tracking: {e}"
            view = frame.copy()
            if show_grid:
                grid.draw(view, frame_scale[0])
            lines = [f"grid z = {z:g} mm  ({ws.mm_per_px():.2f} mm/px)"]
            if mouse["uv"] is not None:
                p = ws.pixel_to_robot(mouse["uv"][0], mouse["uv"][1], z)
                lines.append(f"cursor: X {p[0]:.1f}  Y {p[1]:.1f} mm (z={z:g})")
            if track_msg:
                lines.append(track_msg)
            for i, t in enumerate(lines):
                cv2.putText(view, t, (15, 35 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
                cv2.putText(view, t, (15, 35 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            if mouse["click"] is not None:
                u, v = mouse["click"]
                p0, ph = ws.pixel_to_robot(u, v, 0.0), ws.pixel_to_robot(u, v, z)
                print(f"pixel ({u:.1f}, {v:.1f}) → table z=0: ({p0[0]:.1f}, {p0[1]:.1f}) mm"
                      + (f" | z={z:g}: ({ph[0]:.1f}, {ph[1]:.1f}) mm" if z else ""))
                mouse["click"] = None
            shown, disp_scale[0] = fit_for_screen(view)
            cv2.imshow("live_grid", shown)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("g"):
                show_grid = not show_grid
            if k in (ord("+"), ord("=")) or k == ord("-"):
                z += 5 if k != ord("-") else -5
                grid = GridOverlay(ws, z=z)
            if k == ord("s"):
                out = ROOT / "snapshots" / time.strftime("grid_%Y%m%d_%H%M%S.jpg")
                out.parent.mkdir(exist_ok=True)
                cv2.imwrite(str(out), view)
                print("saved", out.relative_to(ROOT))
    finally:
        src.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
