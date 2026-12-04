"""Save camera snapshots, by hand or in bursts (iPhone ArmCam app or webcam).

    .venv/bin/python scripts/capture.py                          # window: SPACE saves, Q quits
    .venv/bin/python scripts/capture.py --burst 20 --interval 1  # 20 snapshots, one per second
    .venv/bin/python scripts/capture.py --source 0               # webcam index 0
    .venv/bin/python scripts/capture.py --source http://192.168.1.214:8080

Every image is saved at full resolution (ArmCam: /snapshot = 1920x1080 of the NEXT frame)
with a .json next to it holding its metadata (timestamps, lens position, lock state).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai.paths import ROOT  # noqa: E402
from arm_ai.vision import fit_for_screen, load_vision_config  # noqa: E402
from arm_ai.vision.sources import open_source  # noqa: E402


def save(src, out: Path, k: int) -> Path:
    import cv2

    img, meta = src.snapshot()
    meta["saved_unix_ns"] = time.time_ns()
    p = out / f"img_{k:04d}.jpg"
    cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
    p.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="armcam | http://IP:8080 | camera index (default: config/vision.yaml)")
    ap.add_argument("--out", help="folder (default snapshots/capture_<date>)")
    ap.add_argument("--burst", type=int, default=0, help="take N snapshots automatically")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between burst snapshots")
    ap.add_argument("--no-view", action="store_true", help="no window (burst only)")
    args = ap.parse_args()

    cfg = load_vision_config()
    out = Path(args.out) if args.out else ROOT / "snapshots" / time.strftime("capture_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    src = open_source(args.source or cfg["source"])
    print(f"source: {src.name} → {out}")
    k = 0
    try:
        if args.burst and args.no_view:
            for k in range(args.burst):
                t0 = time.time()
                print(" ", save(src, out, k).name)
                time.sleep(max(0.0, args.interval - (time.time() - t0)))
            return
        import cv2

        next_burst = time.time() if args.burst else None
        while True:
            frame = src.read()
            view, _ = fit_for_screen(frame)
            cv2.putText(view, f"{k} guardadas | ESPACIO guarda, Q sale", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 255, 0), 2)
            cv2.imshow("capture", view)
            key = cv2.waitKey(1) & 0xFF
            burst_due = next_burst is not None and time.time() >= next_burst and k < args.burst
            if key == ord(" ") or burst_due:
                print(" ", save(src, out, k).name)
                k += 1
                if next_burst is not None:
                    next_burst += args.interval
                    if k >= args.burst:
                        break
            elif key == ord("q"):
                break
        cv2.destroyAllWindows()
    finally:
        src.close()
    print(f"{len(list(out.glob('*.jpg')))} images in {out}")


if __name__ == "__main__":
    main()
