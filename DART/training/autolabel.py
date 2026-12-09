#!/usr/bin/env python3
"""Turn single-class sessions (training/raw/<class>/) into a YOLO-OBB dataset (training/dataset/).

    python3 training/autolabel.py                 # all sessions, 85 % train / 15 % val
    python3 training/autolabel.py --review        # also writes training/review/ with the boxes drawn

Each photo of a session holds ONE object of a known class: the contrast detector (the same as
the arm's fallback) finds it and its rotated box becomes the label. Photos where it finds zero or
more than one candidate are skipped (listed at the end): label those by hand, or retake.
The basket ("canasta") is too big for the object filter: its session uses the largest blob.
"mezcla" sessions are not auto-labelled: label them in Label Studio / CVAT / Roboflow (OBB) and
drop the .txt files next to the images in training/dataset/.
YOLO-OBB label line: class x1 y1 x2 y2 x3 y3 x4 y4  (corners, normalised 0-1).
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dart.detector import Detector, load_objects  # noqa: E402
from dart.workspace import Workspace  # noqa: E402


def basket_box(img):
    """Largest clearly-not-table region (the basket), as a rotated rect in pixels."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L0, A0, B0 = (float(np.median(lab[..., i])) for i in range(3))
    diff = np.hypot(np.hypot(lab[..., 1] - A0, lab[..., 2] - B0), 0.5 * (lab[..., 0] - L0))
    m = (diff > 14).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    return cv2.minAreaRect(c) if cv2.contourArea(c) > 20000 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--review", action="store_true")
    args = ap.parse_args()
    cfg = load_objects()
    classes = cfg["classes"]
    det = Detector(Workspace())
    det.backend = "classic"                       # always the contrast detector here
    ds = HERE / "dataset"
    for split in ("train", "val"):
        (ds / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds / "labels" / split).mkdir(parents=True, exist_ok=True)
    if args.review:
        (HERE / "review").mkdir(exist_ok=True)
    skipped, done = [], 0
    random.seed(0)
    for cls_dir in sorted((HERE / "raw").glob("*")):
        if not cls_dir.is_dir() or cls_dir.name not in classes:
            continue
        cid = classes.index(cls_dir.name)
        for f in sorted(cls_dir.glob("*.jpg")):
            img = cv2.imread(str(f))
            h, w = img.shape[:2]
            if cls_dir.name == "canasta":
                rect = basket_box(img)
                rects = [] if rect is None else [rect]
            else:
                found = det.detect(img)                 # sorted by contrast, strongest first
                if len(found) > 1 and found[0]["conf"] >= 1.3 * found[1]["conf"]:
                    found = found[:1]                     # one clearly stands out: that is the object
                rects = [cv2.minAreaRect(d["poly_px"].astype(np.float32)) for d in found]
            if len(rects) != 1:
                skipped.append(f"{f.name} ({len(rects)} candidates)")
                continue
            box = cv2.boxPoints(rects[0]) / [w, h]
            split = "val" if random.random() < args.val else "train"
            shutil.copy2(f, ds / "images" / split / f.name)
            (ds / "labels" / split / (f.stem + ".txt")).write_text(
                f"{cid} " + " ".join(f"{v:.6f}" for v in np.clip(box, 0, 1).ravel()) + "\n")
            if args.review:
                vis = img.copy()
                cv2.polylines(vis, [(box * [w, h]).astype(np.int32)], True, (0, 255, 0), 3)
                cv2.imwrite(str(HERE / "review" / f.name), cv2.resize(vis, None, fx=0.5, fy=0.5))
            done += 1
    (HERE / "data.yaml").write_text(yaml.safe_dump({"path": str(ds), "train": "images/train", "val": "images/val",
                                                    "names": {i: n for i, n in enumerate(classes)}}, sort_keys=False))
    print(f"{done} labelled photos → {ds}")
    if skipped:
        print(f"{len(skipped)} skipped (label by hand or retake):")
        for s in skipped[:30]:
            print("  ", s)


if __name__ == "__main__":
    main()
