"""Check the ArmCam iPhone app from the computer: every endpoint, one snapshot, stream FPS.

    python scripts/armcam_check.py --url http://192.168.1.50:8080
    python scripts/armcam_check.py --url http://192.168.1.50:8080 --lock    # lock, then check
    python scripts/armcam_check.py --url http://192.168.1.50:8080 --view    # live window (q quits)

The IP is shown on the phone's screen. Phone and computer must be on the same Wi-Fi.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.vision.armcam import ArmCamClient  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="http://<phone IP>:8080")
    ap.add_argument("--lock", action="store_true", help="POST /lock before checking")
    ap.add_argument("--unlock", action="store_true", help="POST /unlock before checking")
    ap.add_argument("--fps", type=int, help="POST /fps?value=N before checking")
    ap.add_argument("--seconds", type=float, default=5.0, help="how long to read the stream")
    ap.add_argument("--out", default="snapshots/armcam_check.jpg")
    ap.add_argument("--view", action="store_true", help="show the stream in a window")
    args = ap.parse_args()

    import cv2

    cam = ArmCamClient(args.url)
    if args.lock:
        print("lock   ->", cam.lock().get("lock"))
    if args.unlock:
        print("unlock ->", cam.unlock().get("lock"))
    if args.fps:
        print("fps    ->", cam.set_fps(args.fps).get("fps"))

    st = cam.status()
    print("status:", st)
    k = cam.intrinsics()
    if k.get("available"):
        print(f"iOS intrinsics: fx {k['fx']:.1f}  fy {k['fy']:.1f}  cx {k['cx']:.1f}  cy {k['cy']:.1f}  "
              f"for {k['image_size']} (lens position {k['lens_position']:.3f}, focus locked {k['focus_locked']})")
    else:
        print("iOS intrinsics: not available", k.get("error", ""))

    t0 = time.perf_counter()
    img, meta = cam.snapshot()
    dt = (time.perf_counter() - t0) * 1000
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    print(f"snapshot: {img.shape[1]}x{img.shape[0]}, {meta['jpeg_bytes'] / 1e3:.0f} kB in {dt:.0f} ms, "
          f"lock {meta.get('x-lock')}, lens {meta.get('x-lens')} @ {meta.get('x-lens-position')} → {out}")
    lag = (time.time_ns() - int(meta.get("x-capture-unix-ns", 0))) / 1e6
    print(f"          capture → received ≈ {lag:.0f} ms (needs both clocks in sync, NTP: rough)")

    n, t0, gaps, last = 0, time.perf_counter(), [], None
    size = None
    for frame, ts in cam.stream(fps=30 if args.view else 15):
        n += 1
        size = frame.shape
        if last is not None:
            gaps.append((ts - last) / 1e6)
        last = ts
        if args.view:
            cv2.imshow("ArmCam (q quits)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        elif time.perf_counter() - t0 > args.seconds:
            break
    el = time.perf_counter() - t0
    gap = f", frame gap {sum(gaps) / len(gaps):.0f} ms avg / {max(gaps):.0f} max" if gaps else ""
    print(f"stream: {n} frames in {el:.1f} s = {n / el:.1f} fps, {size[1]}x{size[0]}{gap}" if size else "stream: no frames")
    if args.view:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
