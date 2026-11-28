"""Collect images for training YOLO, pre-labeled with the classic white-ball detector.

    python scripts/collect_dataset.py                 # iPhone camera (config/pick_place.yaml)
    python scripts/collect_dataset.py --auto 2        # also save a frame every 2 s
    python scripts/collect_dataset.py --from-sim 300  # synthetic images from MuJoCo (pre-training)

Keys: SPACE save frame, A toggle auto-save, Q quit.

Output (YOLO format): datasets/balls/images/{train,val}/*.jpg + labels/{train,val}/*.txt
and datasets/balls/data.yaml with classes [ball, plate].

The pre-labels are only a starting point: REVIEW them (and draw the plates) in a labeling
tool, e.g. CVAT, Label Studio or Roboflow (import/export "YOLO" format). Vary on purpose:
lighting, ball positions, balls touching each other, partly inside plates, held by the
claw, the arm in the image, other white things (paper, plates) as negatives.
~150-300 real images are enough for one class this simple.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2  # noqa: E402

from arm_ai.paths import ROOT  # noqa: E402
from arm_ai.vision import load_task_config, open_camera, read_frame  # noqa: E402
from arm_ai.vision.detectors import ClassicBallDetector  # noqa: E402

CLASSES = ["ball", "plate"]


class Writer:
    def __init__(self, root: Path, val_every: int = 5):
        self.root, self.val_every = root, val_every
        for split in ("train", "val"):
            (root / "images" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        self.n = len(list((root / "images").rglob("*.jpg")))
        (root / "data.yaml").write_text(
            f"path: {root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
            + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))

    def save(self, frame, boxes, prefix="img"):
        """boxes: list of (class_id, u, v, w, h) in pixels."""
        split = "val" if self.n % self.val_every == 0 else "train"
        name = f"{prefix}_{int(time.time() * 1000)}_{self.n:05d}"
        cv2.imwrite(str(self.root / "images" / split / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        H, W = frame.shape[:2]
        lines = [f"{k} {u / W:.6f} {v / H:.6f} {w / W:.6f} {h / H:.6f}" for k, u, v, w, h in boxes]
        (self.root / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        self.n += 1


def from_camera(cfg, out: Writer, auto_s: float):
    c = cfg["camera"]
    cap = open_camera(c["index"], c["width"], c["height"])
    det = ClassicBallDetector(v_min=cfg["detector"].get("v_min", 140), s_max=cfg["detector"].get("s_max", 60))
    auto, last = auto_s > 0, 0.0
    while True:
        frame = read_frame(cap, flush=0)
        dets = det(frame)
        view = frame.copy()
        for d in dets:
            cv2.rectangle(view, (int(d.u - d.w / 2), int(d.v - d.h / 2)), (int(d.u + d.w / 2), int(d.v + d.h / 2)),
                          (0, 0, 255), 2)
        cv2.putText(view, f"saved {out.n}  auto {'ON' if auto else 'off'}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        s = min(1.0, 1400 / view.shape[1])
        cv2.imshow("dataset", cv2.resize(view, None, fx=s, fy=s))
        k = cv2.waitKey(1) & 0xFF
        now = time.time()
        if k == ord(" ") or (auto and auto_s > 0 and now - last > auto_s):
            out.save(frame, [(0, d.u, d.v, d.w, d.h) for d in dets])
            last = now
        elif k == ord("a"):
            auto = not auto
        elif k == ord("q"):
            break


def from_sim(cfg, out: Writer, n: int, seed: int = 0):
    """Synthetic images with exact labels (ball and plate boxes from the 3D model)."""
    import mujoco

    from arm_ai.runtime import Runtime

    rt = Runtime.create(cfg, headless=True, seed=seed)
    rng = np.random.default_rng(seed)
    m, d = rt.sim.model, rt.sim.data
    W, H = 1280, 720
    ren = mujoco.Renderer(m, H, W)
    cam_id = m.camera("task_cam").id
    base_pos, base_mat = m.cam_pos[cam_id].copy(), m.cam_quat[cam_id].copy()
    from arm_ai.vision.perception import mujoco_camera_model

    r = cfg["ball"]["diameter"] / 2
    for i in range(n):
        rt.scatter_balls(n=int(rng.integers(1, len(rt.balls()) + 1)), min_sep=0.052)
        q = rng.uniform(rt.sim.ctrl_low, rt.sim.ctrl_high) * 0.5
        d.qpos[rt.sim.arm_qadr] = q
        m.cam_pos[cam_id] = base_pos + rng.normal(0, 0.03, 3)      # camera jitter
        m.light_diffuse[:] = rng.uniform(0.3, 0.9)                  # lighting
        m.mat_rgba[m.material("mat").id, :3] = rng.uniform(0.05, 0.45, 3)  # table color
        mujoco.mj_forward(m, d)
        ren.update_scene(d, camera="task_cam")
        frame = cv2.cvtColor(ren.render(), cv2.COLOR_RGB2BGR)
        cam = mujoco_camera_model(m, d, "task_cam", W, H, np.zeros(2))
        boxes = []
        for b in rt.balls():
            p = d.body(b).xpos
            if p[0] > 0.5:   # parked
                continue
            uv = cam.project([p])[0]
            dist = np.linalg.norm(p - cam.position())
            s = 2 * r * cam.K[0, 0] / dist
            boxes.append((0, uv[0], uv[1], s, s))
        for name in cfg["plates"]["positions"]:
            c = d.body(f"plate_{name}").xpos
            t = np.linspace(0, 2 * np.pi, 24)
            rim = np.c_[c[0] + 0.061 * np.cos(t), c[1] + 0.061 * np.sin(t), np.full_like(t, 0.016)]
            ring = cam.project(np.r_[rim, rim * [1, 1, 0]])
            lo, hi = ring.min(0), ring.max(0)
            boxes.append((1, *(lo + hi) / 2, *(hi - lo)))
        out.save(frame, boxes, prefix="sim")
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{n}")
    m.cam_pos[cam_id], m.cam_quat[cam_id] = base_pos, base_mat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=str(ROOT / "datasets" / "balls"))
    ap.add_argument("--auto", type=float, default=0.0, help="auto-save period (s), 0 = off")
    ap.add_argument("--from-sim", type=int, default=0, help="generate N synthetic images instead")
    args = ap.parse_args()
    cfg = load_task_config(args.config)
    out = Writer(Path(args.out))
    if args.from_sim:
        from_sim(cfg, out, args.from_sim)
    else:
        from_camera(cfg, out, args.auto)
    print(f"{out.n} images in {args.out}")


if __name__ == "__main__":
    main()
