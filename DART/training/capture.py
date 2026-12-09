#!/usr/bin/env python3
"""Capture training photos from the fixed overhead camera, ONE CLASS PER SESSION (auto-labelling).

    python3 training/capture.py encendedor --every 1.5        # only the lighter on the table
    python3 training/capture.py canasta --every 1.5           # only the basket
    python3 training/capture.py mezcla --every 2              # several objects (label these by hand)

Put ONLY that object on the table (plus the basket for "dentro de la canasta" shots if you want),
then keep moving it: every rotation (0-360°), every way it can rest (flat, on its side, standing if
it stands), all over the reachable area, inside / half inside the basket, near the other objects'
places, with the room lights on / off / the lamp. A photo is saved every --every seconds when
the scene changed (no near-duplicates). Ctrl+C to stop. Photos go to training/raw/<class>/.
The camera settings are the locked ones (same focus as the calibration).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dart.camera import Camera  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clase")
    ap.add_argument("--every", type=float, default=1.5)
    ap.add_argument("--camera", default="/dev/video0")
    ap.add_argument("--min-change", type=float, default=4.0, help="mean pixel change to keep a new photo")
    args = ap.parse_args()
    out = HERE / "raw" / args.clase
    out.mkdir(parents=True, exist_ok=True)
    cam = Camera(args.camera)
    last, n = None, len(list(out.glob("*.jpg")))
    print(f"saving to {out} (already {n}). Move the object between shots. Ctrl+C to stop.")
    try:
        while True:
            img = cam.snapshot()
            small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (320, 180)).astype(np.float32)
            if last is None or np.abs(small - last).mean() > args.min_change:
                n += 1
                cv2.imwrite(str(out / f"{args.clase}_{time.strftime('%Y%m%d_%H%M%S')}_{n:04d}.jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                last = small
                print(f"  {n} photos", end="\r")
            time.sleep(args.every)
    except KeyboardInterrupt:
        print(f"\n{n} photos in {out}")
    finally:
        cam.close()


if __name__ == "__main__":
    main()
