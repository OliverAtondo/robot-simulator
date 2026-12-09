#!/usr/bin/env python3
"""Cut-and-paste training set (laptop): real object cut-outs pasted on the real empty table.

    python3 training/synth.py crops                # 1. cut the objects out of training/raw/<class>/
    python3 training/synth.py make --n 2000        # 2. paste them → training/synth/ + training/data.yaml
    python3 training/train.py                      # 3. train YOLO-OBB on it

1. crops: the empty table is the per-pixel MEDIAN of all the photos (the objects move, the table
   does not). Every single-object photo is compared with it; the object is the region that changed.
   Kept only when its size, measured in mm on the table, fits the class (an object held in the hand
   is closer to the camera, so it looks too big → dropped) and it does not touch the image border
   or a hand. Cut-outs go to training/crops/<class>/*.png (with transparency); crops_review.jpg
   shows them all: delete any bad .png before step 2.
2. make: each image = the empty table (brightness / colour jitter) + the basket (most of the time)
   + 1-4 of the objects, any rotation, anywhere in the arm's area, some inside the basket. The
   label (rotated box) comes from the pasted pixels, so it is exact. 90 % train / 10 % val.
The fixed overhead camera makes this realistic: same table, same scale, same light direction.
Check on real photos: the 'mezcla' session is the exam (never used for training).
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
from dart.detector import load_objects  # noqa: E402
from dart.workspace import Workspace  # noqa: E402

RAW, CROPS, OUT = HERE / "raw", HERE / "crops", HERE / "synth"
# footprint seen from above (mm, long / short side), loose: shadows, keychain, perspective of tall objects
SIZE_MM = {"cinta_metrica": ((30, 85), (15, 65)), "encendedor": ((60, 110), (14, 42)),
           "plumon": ((12, 175), (10, 34)), "cinta_adhesiva": ((40, 82), (12, 78)),
           "canasta": ((145, 215), (92, 155))}
OUT_SIZE = (1280, 720)
RED = {"encendedor": 0.08, "cinta_metrica": 0.03}        # min fraction of clearly red pixels


def background(files, n=60):
    random.seed(1)
    pick = random.sample(files, min(n, len(files)))
    stack = np.stack([cv2.imread(str(f)) for f in pick])
    return np.median(stack, axis=0).astype(np.uint8)


def sessions(files, gap_s=300):
    """Split photos into sessions: a gap of more than gap_s between two photos starts a new one
    (light and the things on the table change between sessions). Name: <class>_YYYYmmdd_HHMMSS_n.jpg"""
    import datetime as dt

    def ts(f):
        p = f.stem.split("_")
        return dt.datetime.strptime(p[-3] + p[-2], "%Y%m%d%H%M%S").timestamp()
    out, last = [], None
    for f in sorted(files, key=ts):
        if last is None or ts(f) - last > gap_s:
            out.append([])
        out[-1].append(f)
        last = ts(f)
    return [s for s in out if len(s) >= 5]           # too few photos: no reliable empty table


def basket_silhouette(ws, cx, cy, ang, b, shape):
    """Image mask of the basket (a box long x short x height mm) standing at (cx, cy) mm, angle ang (rad)."""
    u, v = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
    c = np.array([cx, cy])
    pts = [np.r_[c + a * b["long"] / 2 * u + s * b["short"] / 2 * v, z]
           for a in (-1, 1) for s in (-1, 1) for z in (0.0, float(b["height"]))]
    P = ws.robot_to_pixel(pts).astype(np.int32)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [cv2.convexHull(P)], 1)
    return m


def fit_basket(ws, mask, b):
    """(IoU, x, y, angle) of the basket whose projected box best overlaps the change mask, or None."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 500:
        return None
    r = cv2.minAreaRect(np.c_[xs, ys].astype(np.float32))
    x0, y0 = ws.pixel_to_robot([r[0]])[0][:2]
    small = cv2.resize(mask, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)

    def iou(x, y, a):
        s = cv2.resize(basket_silhouette(ws, x, y, a, b, mask.shape), None, fx=0.25, fy=0.25,
                       interpolation=cv2.INTER_NEAREST)
        return np.logical_and(s, small).sum() / max(1, np.logical_or(s, small).sum())
    best = max((iou(x0, y0, a), x0, y0, a) for a in np.radians(np.arange(0, 180, 5)))
    for step_xy, step_a in ((10, np.radians(3)), (4, np.radians(1)), (1.5, np.radians(0.4))):
        improved = True
        while improved:
            improved = False
            _, x, y, a = best
            for dx, dy, da in ((step_xy, 0, 0), (-step_xy, 0, 0), (0, step_xy, 0), (0, -step_xy, 0),
                               (0, 0, step_a), (0, 0, -step_a)):
                cand = (iou(x + dx, y + dy, a + da), x + dx, y + dy, a + da)
                if cand[0] > best[0] + 1e-4:
                    best, improved = cand, True
    return best


def basket_outline(ws, x, y, a, b):
    """Pixel points every ~4 px along the projected outline of the basket box."""
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    c = np.array([x, y])
    pts = [np.r_[c + s1 * b["long"] / 2 * u + s2 * b["short"] / 2 * v, z]
           for s1 in (-1, 1) for s2 in (-1, 1) for z in (0.0, float(b["height"]))]
    H = cv2.convexHull(ws.robot_to_pixel(pts).astype(np.float32)).reshape(-1, 2)
    out = []
    for p, q in zip(H, np.roll(H, -1, 0)):
        n = int(np.linalg.norm(q - p) / 4) + 1
        out.append(p + np.outer(np.linspace(0, 1, n, endpoint=False), q - p))
    return np.vstack(out)


def refine_basket_edges(ws, img, bg, b, x0, y0, a0):
    """(cost, x, y, angle): the box outline lying on edges that are new (not in the empty table).
    cost = mean distance (px, capped 12) from the outline to such an edge: < ~7 is a good fit."""
    gray = lambda im: cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    old = cv2.dilate(cv2.Canny(gray(bg), 30, 90), np.ones((7, 7), np.uint8))
    new = (cv2.Canny(gray(img), 30, 90) > 0) & (old == 0)
    D = cv2.distanceTransform((~new).astype(np.uint8), cv2.DIST_L2, 3)

    def cost(x, y, a):
        P = basket_outline(ws, x, y, a, b).astype(int)
        if (P < 0).any() or (P[:, 0] >= D.shape[1]).any() or (P[:, 1] >= D.shape[0]).any():
            return 99.0
        return float(np.mean(np.minimum(D[P[:, 1], P[:, 0]], 12)))
    best = min((cost(x0 + dx, y0 + dy, a0 + da), x0 + dx, y0 + dy, a0 + da)
               for da in np.radians(np.arange(-20, 21, 4)) for dx in (-20, 0, 20) for dy in (-20, 0, 20))
    for sxy, sa in ((6, np.radians(2)), (2, np.radians(0.7)), (0.7, np.radians(0.25))):
        improved = True
        while improved:
            improved = False
            _, x, y, a = best
            for dx, dy, da in ((sxy, 0, 0), (-sxy, 0, 0), (0, sxy, 0), (0, -sxy, 0), (0, 0, sa), (0, 0, -sa)):
                c = (cost(x + dx, y + dy, a + da), x + dx, y + dy, a + da)
                if c[0] < best[0] - 1e-3:
                    best, improved = c, True
    return best


def size_mm(ws, rect):
    P = ws.pixel_to_robot(cv2.boxPoints(rect))[:, :2]
    a, b = np.linalg.norm(P[1] - P[0]), np.linalg.norm(P[2] - P[1])
    return max(a, b), min(a, b)


def cmd_crops(args):
    ws = Workspace()
    files = sorted(RAW.glob("*/*.jpg"))
    print(f"empty table (for pasting) = median of {min(60, len(files))} of {len(files)} photos ...")
    cv2.imwrite(str(HERE / "empty_table.jpg"), background(files))
    # where to look: the arm's area on the table
    h0, w0 = cv2.imread(str(files[0])).shape[:2]
    ring = [[R * np.cos(a), R * np.sin(a), 0] for R in (110, 370) for a in np.radians(np.linspace(-88, 88, 45))]
    P = ws.robot_to_pixel(ring)
    reach = np.zeros((h0, w0), np.uint8)
    cv2.fillPoly(reach, [np.vstack([P[:45], P[45:][::-1]]).astype(np.int32)], 1)
    basket_cfg = load_objects()["basket"]
    if CROPS.exists():
        shutil.rmtree(CROPS)
    thumbs, kept, dropped = [], {}, {}
    for cls, ((l0, l1), (s0, s1)) in SIZE_MM.items():
        (CROPS / cls).mkdir(parents=True, exist_ok=True)
        for session in sessions(sorted((RAW / cls).glob("*.jpg"))):
          # this session's own empty table: same light, same things lying still at the side
          bg = background(session, 40)
          bg_lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
          bgf = bg.astype(np.float32) + 1
          bg_hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV).astype(np.int16)
          for f in session:
              img = cv2.imread(str(f))
              lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
              d = np.linalg.norm(lab - bg_lab, axis=2)
              # table in shadow OR in more light: same hue as the empty table, only darker / brighter
              fi = img.astype(np.float32) + 1
              si, sb = fi.sum(2, keepdims=True), bgf.sum(2, keepdims=True)
              dchrom = np.abs(fi / si - bgf / sb).max(2)
              bright = (si / sb)[:, :, 0]
              table_like = (dchrom < args.hue_tol) & (bright > 0.35) & (bright < 1.8)
              m = (((d > args.threshold) & ~table_like) & (reach > 0)).astype(np.uint8)
              if cls == "canasta":                        # wood on wood: weaker change, then fit the known box
                  hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
                  dh = np.abs(hsv[:, :, 0] - bg_hsv[:, :, 0])
                  shadow = ((np.minimum(dh, 180 - dh) <= 3) & (hsv[:, :, 2] < bg_hsv[:, :, 2] - 8)
                            & (hsv[:, :, 1] >= bg_hsv[:, :, 1] - 10))
                  m = (((d > 12) & ~shadow) & (reach > 0)).astype(np.uint8)
                  m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                  m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
                  n_, li_, st_, _ = cv2.connectedComponentsWithStats(m)
                  fit = None
                  if n_ >= 2:
                      k = 1 + int(np.argmax(st_[1:, 4]))
                      fit = fit_basket(ws, (li_ == k).astype(np.uint8), basket_cfg)
                  if fit is not None:                     # colour gives the rough pose, the rim edges the exact one
                      fit = refine_basket_edges(ws, img, bg, basket_cfg, fit[1], fit[2], fit[3])
                  if fit is None or fit[0] > args.basket_cost:
                      dropped[cls] = dropped.get(cls, 0) + 1
                      continue
                  m = basket_silhouette(ws, fit[1], fit[2], fit[3], basket_cfg, m.shape)
              # the object's core: clearly not table (strong colour change, or dark like the black parts)
              # (a shadow keeps the table's hue, only darker / more saturated; objects are red, black or white)
              hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
              dh = np.abs(hsv[:, :, 0] - bg_hsv[:, :, 0])
              table_hue = (np.minimum(dh, 180 - dh) <= 4) & (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 45)
              core_all = ((d > args.threshold) & ~table_hue).astype(np.uint8)
              m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
              m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
              n, lab_img, st, _ = cv2.connectedComponentsWithStats(m)
              best = None
              for i in range(1, n):
                  x, y, w, h, area = st[i]
                  if area < 300:
                      continue
                  if x <= 4 or y <= 4 or x + w >= img.shape[1] - 4 or y + h >= img.shape[0] - 4:
                      continue                                    # touches the border (an arm, the edge)
                  cnt = cv2.findContours((lab_img == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                  L, S = size_mm(ws, cv2.minAreaRect(max(cnt, key=cv2.contourArea)))
                  if not (l0 <= L <= l1 and s0 <= S <= s1):
                      continue
                  if cls in RED and np.mean(lab[lab_img == i][:, 1] > 128 + 18) < RED[cls]:
                      continue                                    # must be (partly) red
                  # a big region right next to it = a hand holding / touching it
                  near = cv2.dilate((lab_img == i).astype(np.uint8), np.ones((31, 31), np.uint8))
                  others = [j for j in np.unique(lab_img[near > 0]) if j not in (0, i) and st[j][4] > 3 * area]
                  if others:
                      continue
                  if best is None or area > best[1]:
                      best = (i, area, L, S)
              if best is None:
                  dropped[cls] = dropped.get(cls, 0) + 1
                  continue
              i, _, L, S = best
              x, y, w, h, _ = st[i]
              pad = 8
              x0, y0 = max(0, x - pad), max(0, y - pad)
              x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
              alpha = (lab_img[y0:y1, x0:x1] == i).astype(np.uint8) * 255
              if cls == "canasta":
                  core = alpha.copy()
              else:
                  core = core_all[y0:y1, x0:x1] * (alpha > 0)
                  core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                  core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) * 255
                  if core.sum() < 255 * 200:
                      dropped[cls] = dropped.get(cls, 0) + 1
                      continue
              alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
              rgba = np.dstack([img[y0:y1, x0:x1], alpha])
              out = CROPS / cls / f"{f.stem}.png"
              cv2.imwrite(str(out), rgba)
              cv2.imwrite(str(CROPS / cls / f"{f.stem}_core.png"), core)
              kept[cls] = kept.get(cls, 0) + 1
              t = img[y0:y1, x0:x1].copy()
              t[alpha < 128] = (t[alpha < 128] * 0.35).astype(np.uint8)
              ys, xs = np.nonzero(core)
              box = cv2.boxPoints(cv2.minAreaRect(np.c_[xs, ys].astype(np.float32)))
              cv2.polylines(t, [box.astype(np.int32)], True, (0, 255, 0), 2)
              s = 150 / max(t.shape[:2])
              t = cv2.resize(t, None, fx=s, fy=s)
              tile = np.zeros((160, 160, 3), np.uint8)
              tile[:t.shape[0], :t.shape[1]] = t
              cv2.putText(tile, f"{len(thumbs)} {cls[:8]}", (2, 156), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
              thumbs.append(tile)
    for cls in SIZE_MM:
        print(f"  {cls:15s} cut out {kept.get(cls, 0):3d}   dropped {dropped.get(cls, 0):3d} (in the hand / not found)")
    if thumbs:
        while len(thumbs) % 10:
            thumbs.append(np.zeros_like(thumbs[0]))
        sheet = np.vstack([np.hstack(thumbs[i:i + 10]) for i in range(0, len(thumbs), 10)])
        cv2.imwrite(str(HERE / "crops_review.jpg"), sheet)
        print(f"review: {HERE / 'crops_review.jpg'}  (delete bad ones in {CROPS})")


# ---------------------------------------------------------------------------------- make
def rotate_rgba(rgba, ang, scale):
    h, w = rgba.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, scale)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c) + 2, int(h * c + w * s) + 2
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    out = [cv2.warpAffine(np.ascontiguousarray(rgba[:, :, i:i + 4]), M, (nw, nh), flags=cv2.INTER_LINEAR,
                          borderValue=(0, 0, 0, 0)) for i in range(0, rgba.shape[2], 4)]
    return np.dstack(out)


def paste(canvas, rgba, cx, cy, gain=1.0):
    """Alpha-blend (B G R alpha core) centred at (cx, cy); returns the full-canvas CORE mask (bool) or None."""
    h, w = rgba.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    if x0 < 0 or y0 < 0 or x0 + w > canvas.shape[1] or y0 + h > canvas.shape[0]:
        return None
    a = rgba[:, :, 3:4].astype(np.float32) / 255
    roi = canvas[y0:y0 + h, x0:x0 + w].astype(np.float32)
    canvas[y0:y0 + h, x0:x0 + w] = (roi * (1 - a) + np.clip(rgba[:, :, :3] * gain, 0, 255) * a).astype(np.uint8)
    mask = np.zeros(canvas.shape[:2], bool)
    mask[y0:y0 + h, x0:x0 + w] = rgba[:, :, 4] > 127
    return mask


def obb(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 30:
        return None
    return cv2.boxPoints(cv2.minAreaRect(np.c_[xs, ys].astype(np.float32)))


def jitter(img, rng):
    f = img.astype(np.float32) * rng.uniform(0.75, 1.2) * rng.uniform(0.94, 1.06, 3)
    g = rng.uniform(0.85, 1.15)
    f = 255 * (np.clip(f, 0, 255) / 255) ** g
    return np.clip(f + rng.normal(0, 2.0, f.shape), 0, 255).astype(np.uint8)


def cmd_make(args):
    cfg = load_objects()
    classes = cfg["classes"]
    ws = Workspace()
    bg = cv2.imread(str(HERE / "empty_table.jpg"))
    if bg is None:
        sys.exit("run `synth.py crops` first")
    bgs = [bg] + [cv2.imread(str(f)) for f in sorted((RAW / "mesa").glob("*.jpg"))]
    crops = {}
    for c in SIZE_MM:
        crops[c] = []
        for p in sorted((CROPS / c).glob("*.png")):
            if p.stem.endswith("_core"):
                continue
            rgba = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            core = cv2.imread(str(p.with_name(p.stem + "_core.png")), cv2.IMREAD_GRAYSCALE)
            if core is None:
                continue
            crops[c].append(np.dstack([rgba, core]))           # 5 channels: B G R alpha core
    print({c: len(v) for c, v in crops.items()}, "cut-outs")
    objs = [c for c in classes if c != "canasta" and crops.get(c)]
    if not objs:
        sys.exit("no cut-outs: run `synth.py crops`")
    if OUT.exists():
        shutil.rmtree(OUT)
    for s in ("train", "val"):
        (OUT / "images" / s).mkdir(parents=True)
        (OUT / "labels" / s).mkdir(parents=True)
    rng = np.random.default_rng(args.seed)

    def spot():
        R, th = rng.uniform(130, 340), np.radians(rng.uniform(-80, 80))
        return ws.robot_to_pixel([[R * np.cos(th), R * np.sin(th), 0]])[0]

    H, W = bg.shape[:2]
    stats = {c: 0 for c in classes}
    for k in range(args.n):
        img = jitter(bgs[0] if rng.random() < 0.7 else bgs[rng.integers(len(bgs))], rng).copy()
        occ = np.zeros((H, W), bool)
        labels = []
        basket_rect = None
        if crops.get("canasta") and rng.random() < 0.7:
            for _ in range(20):
                r = rotate_rgba(crops["canasta"][rng.integers(len(crops["canasta"]))], rng.uniform(0, 360), rng.uniform(0.96, 1.04))
                cx, cy = spot()
                m = paste(img, r, cx, cy)
                if m is not None:
                    occ |= m
                    labels.append((classes.index("canasta"), obb(m)))
                    basket_rect = cv2.minAreaRect(np.c_[np.nonzero(m)[1], np.nonzero(m)[0]].astype(np.float32))
                    stats["canasta"] += 1
                    break
        chosen = [c for c in objs if rng.random() < 0.75] or [objs[rng.integers(len(objs))]]
        for c in chosen:
            for _ in range(30):
                r = rotate_rgba(crops[c][rng.integers(len(crops[c]))], rng.uniform(0, 360), rng.uniform(0.96, 1.04))
                inside = basket_rect is not None and rng.random() < 0.3
                if inside:
                    (bx, by), (bw, bh), ba = basket_rect
                    u, v = rng.uniform(-0.25, 0.25, 2)
                    t = np.radians(ba)
                    cx = bx + u * bw * np.cos(t) - v * bh * np.sin(t)
                    cy = by + u * bw * np.sin(t) + v * bh * np.cos(t)
                else:
                    cx, cy = spot()
                h, w = r.shape[:2]
                x0, y0 = int(cx - w / 2), int(cy - h / 2)
                if x0 < 0 or y0 < 0 or x0 + w > W or y0 + h > H:
                    continue
                sub = occ[y0:y0 + h, x0:x0 + w] & (r[:, :, 3] > 127)
                if not inside and sub.any():
                    continue                                       # no overlaps on the table
                m = paste(img, r, cx, cy, gain=rng.uniform(0.75, 0.9) if inside else 1.0)
                if m is None:
                    continue
                # anything pasted earlier under it loses those pixels (only the basket can be under)
                occ |= m
                box = obb(m)
                if box is not None:
                    labels.append((classes.index(c), box))
                    stats[c] += 1
                break
        split = "val" if rng.random() < 0.1 else "train"
        name = f"synth_{k:05d}"
        cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), cv2.resize(img, OUT_SIZE, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        (OUT / "labels" / split / f"{name}.txt").write_text("".join(
            f"{cid} " + " ".join(f"{v:.6f}" for v in np.clip(b / [W, H], 0, 1).ravel()) + "\n" for cid, b in labels))
        if k < 12:
            vis = img.copy()
            for cid, b in labels:
                cv2.polylines(vis, [b.astype(np.int32)], True, (0, 255, 0), 3)
                cv2.putText(vis, classes[cid], tuple(b[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            (HERE / "synth_review").mkdir(exist_ok=True)
            cv2.imwrite(str(HERE / "synth_review" / f"{name}.jpg"), cv2.resize(vis, (960, 540)))
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{args.n}", flush=True)
    (HERE / "data.yaml").write_text(yaml.safe_dump({"path": str(OUT), "train": "images/train", "val": "images/val",
                                                    "names": {i: n for i, n in enumerate(classes)}}, sort_keys=False))
    print(f"{args.n} images → {OUT}; objects pasted: {stats}; examples in {HERE / 'synth_review'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crops")
    c.add_argument("--threshold", type=float, default=22.0, help="Lab colour distance from the empty table")
    c.add_argument("--basket-cost", type=float, default=7.0, help="max mean px from the basket outline to an edge")
    c.add_argument("--hue-tol", type=float, default=0.03, help="max chromaticity change still counted as table")
    m = sub.add_parser("make")
    m.add_argument("--n", type=int, default=2000)
    m.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"crops": cmd_crops, "make": cmd_make}[args.cmd](args)


if __name__ == "__main__":
    main()
