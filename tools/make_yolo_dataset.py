"""Generate a synthetic YOLO dataset from the overhead camera of the sorting scene.

Each image is a random scene: trays in random spots (sometimes swapped sides, so the
model learns colors and not positions), 0-3 cubes of each color on the floor or inside
the trays, the arm in a random pose (it hides objects, like in real use) and randomized
lighting and colors. Labels come from MuJoCo's segmentation render, so they are exact
and need no manual annotation.

Classes: 0 red_cube, 1 green_cube, 2 red_tray, 3 green_tray.

    python tools/make_yolo_dataset.py                       # -> datasets/cubes/
    python tools/make_yolo_dataset.py --train 1500 --val 300
    python tools/make_yolo_dataset.py --preview 4           # also save 4 images with boxes

Output (Ultralytics format):
    datasets/cubes/data.yaml
    datasets/cubes/images/{train,val}/*.png
    datasets/cubes/labels/{train,val}/*.txt   (class cx cy w h, normalized)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arm_ai import ArmSim  # noqa: E402
from arm_ai.paths import MODELS_DIR, ROOT  # noqa: E402
from arm_ai.vision import CLASSES, OracleDetector, OverheadCamera  # noqa: E402

CUBE_HALF = 0.011
TRAY_FLOOR = 0.004       # top of the tray's bottom plate
TRAY_INNER = 0.036       # max offset from the tray center for a cube inside it
FAR_AWAY = np.array([5.0, 5.0, CUBE_HALF])  # unused cubes go here (out of view)


class SceneRandomizer:
    def __init__(self, sim: ArmSim, rng: np.random.Generator):
        self.sim, self.rng = sim, rng
        m = sim.model
        self.cubes = {c: [m.body(i).name for i in range(m.nbody)
                          if m.body(i).name.startswith(f"cube_{c}_")] for c in ("red", "green")}
        self.base_xy = sim.data.joint("base_yaw").xanchor[:2].copy()
        self.mat_rgba = m.mat_rgba.copy()
        self.light_diffuse = m.light_diffuse.copy()

    def _set_cube(self, name, pos, yaw):
        m, d = self.sim.model, self.sim.data
        adr = m.jnt_qposadr[m.body(name).jntadr[0]]
        d.qpos[adr:adr + 3] = pos
        d.qpos[adr + 3:adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def _free_spot(self, used, trays):
        """Random floor spot in view, away from the base, the trays and other cubes."""
        for _ in range(200):
            xy = np.array([self.rng.uniform(-0.02, 0.33), self.rng.uniform(-0.27, 0.27)])
            if np.linalg.norm(xy - self.base_xy) < 0.07:
                continue
            if any(np.all(np.abs(xy - t) < 0.065) for t in trays):
                continue
            if all(np.linalg.norm(xy - u) > 0.035 for u in used):
                return xy
        return None

    def randomize(self):
        sim, rng = self.sim, self.rng
        m, d = sim.model, sim.data
        sim.reset()

        # arm: straight up or a random pose inside the calibrated limits
        q = np.zeros(sim.n_arm) if rng.random() < 0.25 else rng.uniform(sim.ctrl_low, sim.ctrl_high)
        d.qpos[sim.arm_qadr] = np.clip(q, sim.ctrl_low, sim.ctrl_high)

        # trays: one on each side, sides swapped 30% of the time
        sides = {"red": 1, "green": -1}
        if rng.random() < 0.3:
            sides = {"red": -1, "green": 1}
        trays = {}
        for color, side in sides.items():
            xy = np.array([rng.uniform(-0.03, 0.14), side * rng.uniform(0.13, 0.23)])
            trays[color] = xy
            d.mocap_pos[m.body(f"tray_{color}").mocapid[0]] = np.r_[xy, 0]
            d.mocap_quat[m.body(f"tray_{color}").mocapid[0]] = [1, 0, 0, 0]

        # cubes: some on the floor, some in a tray, the rest out of view
        used = []
        for color, names in self.cubes.items():
            for name in names:
                r = rng.random()
                yaw = rng.uniform(0, np.pi / 2)
                if r < 0.6:
                    xy = self._free_spot(used, list(trays.values()))
                    if xy is not None:
                        used.append(xy)
                        self._set_cube(name, np.r_[xy, CUBE_HALF], yaw)
                        continue
                elif r < 0.85:
                    tray = trays[color if rng.random() < 0.9 else ("green" if color == "red" else "red")]
                    for _ in range(20):
                        xy = tray + rng.uniform(-TRAY_INNER, TRAY_INNER, 2) * 0.6
                        if all(np.linalg.norm(xy - u) > 0.03 for u in used):
                            used.append(xy)
                            self._set_cube(name, np.r_[xy, TRAY_FLOOR + CUBE_HALF], yaw)
                            break
                    else:
                        self._set_cube(name, FAR_AWAY + [0, len(used) * 0.1, 0], 0)
                    continue
                self._set_cube(name, FAR_AWAY + [0, rng.uniform(0, 1), 0], 0)

        # appearance: lighting and small color changes
        m.light_diffuse[:] = self.light_diffuse * rng.uniform(0.7, 1.25)
        m.mat_rgba[:] = self.mat_rgba
        brightness = rng.uniform(0.85, 1.1, (len(m.mat_rgba), 1))  # keeps each material's hue
        jitter = rng.uniform(-0.03, 0.03, m.mat_rgba[:, :3].shape)
        m.mat_rgba[:, :3] = np.clip(self.mat_rgba[:, :3] * brightness + jitter, 0, 1)
        sim.set_target_marker(np.array([0, 0, -1.0]))  # hide the RL target sphere
        mujoco.mj_forward(m, d)


def to_yolo_lines(detections, width, height):
    lines = []
    for det in detections:
        x1, y1, x2, y2 = det.box
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        w, h = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{CLASSES.index(det.label)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "datasets" / "cubes"))
    ap.add_argument("--model", default=str(MODELS_DIR / "pick_place.xml"))
    ap.add_argument("--train", type=int, default=800)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", type=int, default=0, help="also save N images with the boxes drawn")
    args = ap.parse_args()

    from PIL import Image

    out = Path(args.out)
    sim = ArmSim(args.model)
    cam = OverheadCamera(sim.model, sim.data)
    oracle = OracleDetector(cam)
    scenes = SceneRandomizer(sim, np.random.default_rng(args.seed))

    counts = np.zeros(len(CLASSES), int)
    for split, n in (("train", args.train), ("val", args.val)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            scenes.randomize()
            image = cam.render()
            dets = oracle.detect()
            for det in dets:
                counts[CLASSES.index(det.label)] += 1
            Image.fromarray(image).save(out / "images" / split / f"{i:05d}.png")
            (out / "labels" / split / f"{i:05d}.txt").write_text(
                "\n".join(to_yolo_lines(dets, cam.width, cam.height)) + "\n")
            if split == "train" and i < args.preview:
                from arm_ai.vision import draw_detections

                (out / "preview").mkdir(exist_ok=True)
                Image.fromarray(draw_detections(image, dets)[..., ::-1]).save(out / "preview" / f"{i:05d}.png")
        print(f"{split}: {n} images")

    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"# generated by tools/make_yolo_dataset.py\npath: {out.resolve().as_posix()}\n"
        f"train: images/train\nval: images/val\nnames:\n{names}\n")
    print("objects:", ", ".join(f"{c} {k}" for c, k in zip(CLASSES, counts)))
    print(f"dataset: {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
