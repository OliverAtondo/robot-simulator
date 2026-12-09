"""Take many training photos with the Logitech C920 (laptop), for YOLO / the cut-and-paste set.

    .venv/bin/python scripts/take_photos.py encendedor              # 25 photos of the lighter alone
    .venv/bin/python scripts/take_photos.py plumon --count 60
    .venv/bin/python scripts/take_photos.py mesa --count 20          # empty table (with / without the basket)
    .venv/bin/python scripts/take_photos.py mezcla --count 30        # the 4 objects together (the "exam")

Classes: cinta_metrica, encendedor, plumon, cinta_adhesiva, canasta, mesa, mezcla.
Photos go to DART/training/raw/<clase>/ (full 1920x1080, locked focus / exposure = the calibrated ones).

How it works: move the object, take your hand away. When the picture stays STILL for --still s and
it differs from the last saved photo, a photo is saved (you hear a beep). So: move, let go, wait for
the beep, move again. Keys in the preview window: SPACE = save now, Q / Esc = stop.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CLASSES = ["cinta_metrica", "encendedor", "plumon", "cinta_adhesiva", "canasta", "mesa", "mezcla"]


def small(img):
    return cv2.GaussianBlur(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (320, 180)), (5, 5), 0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clase", choices=CLASSES)
    ap.add_argument("--count", type=int, default=25, help="stop after this many new photos")
    ap.add_argument("--still", type=float, default=0.8, help="seconds the scene must stay still")
    ap.add_argument("--min-change", type=float, default=3.0, help="mean pixel change vs the last saved photo")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    from arm_ai.vision.sources import open_source
    from arm_ai.vision.uvc import require_logitech

    require_logitech()                                      # never the laptop's own camera
    cfg = yaml.safe_load((ROOT / "config" / "vision.yaml").read_text())
    src = open_source(cfg["source"])
    if getattr(src, "uvc", None) is not None:
        src.uvc.restore()                                   # the calibrated focus / exposure / white balance
        time.sleep(1.0)
    out = ROOT / "DART" / "training" / "raw" / args.clase
    out.mkdir(parents=True, exist_ok=True)
    n0 = len(list(out.glob("*.jpg")))
    print(f"saving to {out} (already {n0}). Move it, take your hand away, wait for the beep. "
          f"SPACE = save now, Q = stop.")
    saved, last_saved, prev, still_since = 0, None, None, None
    win = f"fotos {args.clase}"
    try:
        while saved < args.count:
            img = src.read()
            s = small(img)
            now = time.time()
            moving = prev is None or np.abs(s - prev).mean() > 1.2
            prev = s
            still_since = None if moving else (still_since or now)
            new = last_saved is None or np.abs(s - last_saved).mean() > args.min_change
            key = -1
            if not args.no_window:
                vis = cv2.resize(img, (960, 540))
                state = "MOVIENDO" if moving else ("LISTA" if new else "igual a la anterior: mueve el objeto")
                col = (0, 0, 255) if moving else ((0, 200, 0) if new else (0, 200, 255))
                cv2.putText(vis, f"{args.clase}: {saved}/{args.count}  {state}", (15, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
                cv2.imshow(win, vis)
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), 27):
                    break
            else:
                time.sleep(0.03)
            auto = still_since is not None and now - still_since >= args.still and new
            if auto or key == ord(" "):
                saved += 1
                f = out / f"{args.clase}_{time.strftime('%Y%m%d_%H%M%S')}_{n0 + saved:04d}.jpg"
                cv2.imwrite(str(f), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                last_saved = s
                print(f"\a  {saved}/{args.count}  {f.name}")
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        cv2.destroyAllWindows()
    print(f"{saved} new photos ({n0 + saved} in total) in {out}")


if __name__ == "__main__":
    main()
